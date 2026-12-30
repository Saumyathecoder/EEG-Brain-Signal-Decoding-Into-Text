"""Render the paired error differences in the published pilot from its JSON table."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def chart(result):
    def x(v):
        return 485 + 54 * v

    elements = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="330" viewBox="0 0 1000 330" role="img" aria-labelledby="title desc">
<title id="title">Word error rate of each control minus word error rate with EEG</title>
<desc id="desc">Paired results for the frozen BART pilot. All confidence intervals include zero.</desc>
<rect width="1000" height="330" rx="14" fill="#f5f8fb"/>
<g font-family="system-ui, sans-serif" fill="#192e47">
<text x="34" y="42" font-size="24" font-weight="700">Did the EEG reduce word errors?</text>
<text x="34" y="71" font-size="16" fill="#415972">Frozen BART · 56 trials · 50 sentence groups · paired 95% bootstrap intervals</text>
<g font-size="15" fill="#415972"><text x="34" y="110">Control</text>
<text x="215" y="110">Control better</text><text x="701" text-anchor="end" y="110">EEG better</text>
<text x="761" y="110">Difference in % points</text></g>"""
    ]
    for tick in range(-5, 5):
        color = "#364c63" if tick == 0 else "#d9e2eb"
        elements.append(f'<path d="M{x(tick)} 122 V276" stroke="{color}"/>')
        elements.append(
            f'<text x="{x(tick)}" y="302" text-anchor="middle" font-size="15">{tick}</text>'
        )
    for i, (key, name) in enumerate(
        [("zero", "Zeros"), ("noise", "Gaussian noise"), ("shuffled", "Shuffled order")]
    ):
        row = result["comparisons"][key]
        y = 150 + 50 * i
        low, high = row["ci95_pp"]
        value = row["gain_pp"]
        elements.append(f'''<text x="34" y="{y + 6}" font-size="17" font-weight="600">{name}</text>
<path d="M{x(low):.2f} {y} H{x(high):.2f}" stroke="#027873" stroke-width="4" stroke-linecap="round"/>
<circle cx="{x(value):.2f}" cy="{y}" r="8" fill="#027873" stroke="white" stroke-width="2"/>
<text x="761" y="{y + 6}" font-size="16">{value:+.2f} [{low:.2f}, {high:.2f}]</text>''')
    return "\n".join(elements + ["</g></svg>", ""])


if __name__ == "__main__":
    result = json.loads((ROOT / "results/bart/metrics.json").read_text())
    (ROOT / "docs/controls.svg").write_text(chart(result), encoding="utf8")
