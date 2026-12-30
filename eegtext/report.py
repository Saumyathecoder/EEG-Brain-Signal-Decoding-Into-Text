"""Build a local report. All dataset and decoder strings are escaped as plain text."""

import json
from html import escape

from .records import key

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f6fb;color:#152b42;font:16px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:36px 4%}header{border-top:4px solid #087875;padding-top:1.25rem}
small{font-weight:700;letter-spacing:.1em;color:#086d68}h1{font-size:clamp(26px,5vw,44px);line-height:1.1;margin:12px 0}
h2{font-size:20px;margin-top:28px}article,details{border:1px solid #d7e0eb;background:white;border-radius:10px;overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:14px;text-align:right;border-bottom:1px solid #eef2f7}th:first-child,td:first-child{text-align:left}
thead,summary{font-size:14px;color:#39536d}tbody tr:first-child{font-weight:700;background:#dcf6ef}
p{color:#425970}.note{border-left:4px solid #cb7822;background:#fff2d8;padding:12px;color:#623818}
details{margin-bottom:6px}summary{cursor:pointer;padding:14px}details[open] summary{background:#edf3fa}
dl{display:grid;grid-template-columns:7em 1fr;gap:.6em;padding:0 16px}dt{font-weight:600}dd{margin:0;overflow-wrap:anywhere}
a{color:#087875}@media(max-width:600px){dl{display:block}dd{margin-bottom:.8em}}
"""


def render(folder):
    info = json.loads((folder / "metrics.json").read_text())
    with (folder / "predictions.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    n = len(rows)
    if not n or info["held_out"] != n or len({r["index"] for r in rows}) != n:
        raise ValueError("Missing or duplicated predictions")
    if not all(isinstance(info[k], int) for k in ("reference_words", "epoch")):
        raise ValueError("Invalid report counts")
    names = ["signal", "zero", "noise", "shuffled"]
    table = []
    for name in names:
        m = info["metrics"][name]
        changed = sum(r[name] != r["signal"] for r in rows)
        gains = info["comparisons"].get(name)
        estimate = "—"
        if gains:
            estimate = f"{gains['gain_pp']:+.2f}"
            if gains["ci95_pp"] is not None:
                lo, hi = gains["ci95_pp"]
                estimate += f" [{lo:.2f}, {hi:.2f}]"
        table.append(f"""<tr><th scope="row">{name.title()}</th><td>{m["wer"]:.2%}</td>
        <td>{m["exact"]:.2%}</td><td>{m["bleu"]:.2f}</td><td>{m["chrf"]:.2f}</td>
        <td>{m["distinct_outputs"]}</td><td>{changed if gains else "—"}</td><td>{estimate}</td></tr>""")
    warnings = []
    if info.get("dataset") == "synthetic":
        warnings.append(
            "Synthetic positive control. These signals were generated from word templates."
        )
    if info["metrics"]["signal"]["distinct_outputs"] == 1 and n > 1:
        warnings.append("Output collapse. The decoder produced only one distinct string.")
    if all(r["noise"] == r["signal"] for r in rows):
        warnings.append("Replacing signal with noise left every prediction unchanged.")
    notes = "".join(f'<p class="note">{message}</p>' for message in warnings)
    details = []
    for r in rows:
        state = "Match" if key(r["signal"]) == key(r["reference"]) else "Mismatch"
        lines = "".join(
            f"<dt>{name.title()}</dt><dd>{escape(r[name]) or '∅'}</dd>"
            for name in ["reference", *names]
        )
        details.append(f"""<details><summary>{state} · {escape(str(r["index"]))} · {escape(r["subject"])} ·
        {escape(r["reference"][:65])}</summary><dl>{lines}</dl></details>""")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>EEG decoding report</title><style>{STYLE}</style>
    <main><header><small>EEG TO TEXT &nbsp; / &nbsp; HELD-OUT EVALUATION</small>
    <h1>Does the signal change the text?</h1>
    <p>{n} trials · {info["reference_words"]} reference words · {escape(info["split"])} split ·
    epoch {info["epoch"]} · trained on {escape(info["training_condition"])}</p></header>{notes}
    <h2>Free generation</h2>
    <article><table><thead><tr><th>Input</th><th>WER ↓</th><th>Exact ↑</th><th>BLEU ↑</th>
    <th>chrF ↑</th><th>Distinct</th><th>Changed</th><th>WER gain (pp)</th></tr></thead>
    <tbody>{"".join(table)}</tbody></table></article>
    <p>Changed counts predictions that differ from the signal run. Positive gain means lower word error
    on the signal. Brackets give a paired 95% bootstrap interval when two or more groups are available.</p>
    <h2>Trial review</h2><p>This local report contains reference text and reader identifiers.
    Check data permissions before sharing.</p>{"".join(details)}</main></html>"""
    path = folder / "report.html"
    path.write_text(html, encoding="utf8")
    print(f"Local report: {path}")
