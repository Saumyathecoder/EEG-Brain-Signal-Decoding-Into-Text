"""Encode short EEG windows, then generate a sentence without reference tokens."""

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    BartTokenizerFast,
    PreTrainedTokenizerFast,
)


def small_bart(texts):
    """Initialize a compact model and a byte-level tokenizer from training text alone."""
    tokens = ["<s>", "<pad>", "</s>", "<unk>"]
    bpe = Tokenizer(models.BPE(unk_token=tokens[3]))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1536,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=tokens,
    )
    bpe.train_from_iterator(texts, trainer)
    bpe.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        bos_token=tokens[0],
        pad_token=tokens[1],
        eos_token=tokens[2],
        unk_token=tokens[3],
    )
    config = BartConfig(
        vocab_size=len(tok),
        d_model=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_position_embeddings=512,
        dropout=0.1,
        forced_eos_token_id=None,
    )
    return tok, BartForConditionalGeneration(config)


def language_model(source, training_texts):
    if source == "tiny":
        return small_bart(training_texts)
    return (
        BartTokenizerFast.from_pretrained(source),
        BartForConditionalGeneration.from_pretrained(source, use_safetensors=True),
    )


class BrainTranslator(nn.Module):
    def __init__(self, channels, bart):
        super().__init__()
        self.bart = bart
        width = bart.config.d_model
        self.spatial_temporal = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.LayerNorm(128),
        )
        self.sequence = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.project = nn.Sequential(nn.Linear(128, width), nn.LayerNorm(width))

    def encode(self, eeg, mask):
        # No time convolution touches a padded word. Packing also protects the backward LSTM.
        valid = self.spatial_temporal(eeg[mask])
        features = valid.new_zeros((*mask.shape, valid.shape[-1]))
        features[mask] = valid
        packed = pack_padded_sequence(
            features, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        states, _ = self.sequence(packed)
        output, _ = pad_packed_sequence(states, batch_first=True, total_length=mask.shape[1])
        return self.project(output).masked_fill(~mask.unsqueeze(-1), 0.0)

    def forward(self, eeg, mask, labels):
        return self.bart(
            inputs_embeds=self.encode(eeg, mask),
            attention_mask=mask.long(),
            labels=labels,
            use_cache=False,
        ).loss

    @torch.inference_mode()
    def generate(self, eeg, mask, max_tokens):
        self.eval()
        return self.bart.generate(
            inputs_embeds=self.encode(eeg, mask),
            attention_mask=mask.long(),
            num_beams=1,
            do_sample=False,
            early_stopping=False,
            max_new_tokens=max_tokens,
            forced_eos_token_id=None,
        )


def restore(folder, device):
    """Reload solely from local state, including for runs initialized from the Hub."""
    payload = torch.load(folder / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = BartConfig.from_dict(payload["bart_config"])
    model = BrainTranslator(payload["layout"][0], BartForConditionalGeneration(cfg))
    model.load_state_dict(payload["state"])
    tokenizer_type = (
        PreTrainedTokenizerFast if payload["config"]["source"] == "tiny" else BartTokenizerFast
    )
    tokenizer = tokenizer_type.from_pretrained(folder / "tokenizer", local_files_only=True)
    if len(tokenizer) != cfg.vocab_size:
        raise ValueError("Checkpoint and tokenizer vocabulary sizes differ")
    return model.to(device).eval(), tokenizer, payload
