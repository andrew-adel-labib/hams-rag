#!/usr/bin/env python
"""Draw the README results figure from the files in results/ (standard library only, no plotting package).

    python scripts/make_figures.py

Writes docs/figures/results-light.svg and results-dark.svg: eight small multiples comparing the base system,
the fully fine-tuned system and the recommended configuration (fine-tuned retrieval + base generator) on the
same test split. Every number is read from results/; nothing is typed in.
"""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"
PROFILES = [("base", "Base"), ("finetuned", "Fine-tuned (all four models)"),
            ("ft_retrieval", "Fine-tuned retrieval + base generator (recommended)")]
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2",
              "series": ["#257de0", "#f47230", "#00b894"], "ring": "rgba(11,11,11,0.10)"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "base": "#474747",
             "series": ["#338ced", "#e76624", "#00a888"], "ring": "rgba(255,255,255,0.10)"},
}


def load(name: str) -> dict:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def metrics() -> list[dict]:
    gen = {p: load(f"generation_{p}.json").get("smart_ai_search", {}).get("overall", {}) for p, _ in PROFILES}
    ret = {p: load(f"retrieval_{p}.json").get("modes", {}).get("hybrid_rerank", {}).get("overall", {})
           for p, _ in PROFILES}
    lat = load("ablation_metrics.json").get("latency", {}).get("smart_ai_search", {})
    nf = {p: gen[p].get("not_found", {}) for p, _ in PROFILES}
    return [
        {"title": "Retrieval nDCG@10", "vals": [ret[p].get("ndcg@10") for p, _ in PROFILES], "max": 1, "fmt": "{:.3f}"},
        {"title": "Faithfulness", "vals": [gen[p].get("faithfulness") for p, _ in PROFILES], "max": 1, "fmt": "{:.3f}"},
        {"title": "Answer relevance", "vals": [gen[p].get("answer_relevance") for p, _ in PROFILES], "max": 1,
         "fmt": "{:.3f}"},
        {"title": "Citation precision", "vals": [gen[p].get("citation_precision") for p, _ in PROFILES], "max": 1,
         "fmt": "{:.3f}"},
        {"title": "Citation recall", "vals": [gen[p].get("citation_recall") for p, _ in PROFILES], "max": 1,
         "fmt": "{:.3f}"},
        {"title": "Not-found F1", "vals": [nf[p].get("f1") for p, _ in PROFILES], "max": 1, "fmt": "{:.3f}"},
        {"title": "False abstentions", "note": "lower is better",
         "vals": [None if nf[p].get("false_abstain_rate") is None else 100 * nf[p]["false_abstain_rate"]
                  for p, _ in PROFILES], "max": 12, "fmt": "{:.1f}%"},
        {"title": "Smart AI p95 latency", "note": "lower is better; T4",
         "vals": [None if lat.get(p, {}).get("total_p95") is None else lat[p]["total_p95"] / 1000
                  for p, _ in PROFILES], "max": 8, "fmt": "{:.2f} s"},
    ]


def bar(x: float, y0: float, w: float, h: float, fill: str) -> str:
    if h <= 0:
        return ""
    r = min(4.0, h, w / 2)
    top = y0 - h
    return (f'<path d="M{x:.1f},{y0:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y0:.1f} Z" fill="{fill}"/>')


def svg(theme: dict) -> str:
    font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
    W, cols, rows = 1000, 4, 2
    left, top_pad, gap_x, gap_y = 24, 118, 28, 46
    pw = (W - 2 * left - (cols - 1) * gap_x) / cols
    ph = 150
    H = int(top_pad + rows * ph + (rows - 1) * gap_y + 48)
    t = theme
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{font}" role="img" aria-labelledby="title desc">',
           '<title id="title">Hams RAG: base vs fine-tuned vs recommended configuration</title>',
           '<desc id="desc">Eight bar charts comparing three configurations on retrieval and answer quality '
           'metrics and on latency. All values come from the results folder of the repository.</desc>',
           f'<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}" stroke="{t["ring"]}"/>',
           f'<text x="{left}" y="40" font-size="20" font-weight="600" fill="{t["ink"]}">'
           'Before vs after fine-tuning, and the ablation</text>',
           f'<text x="{left}" y="62" font-size="13" fill="{t["ink2"]}">Smart AI Search on 264 held-out test '
           'questions; retrieval on 254 queries (hybrid + rerank). Same hardware, judge and settings.</text>']
    lx = left
    for i, (_, label) in enumerate(PROFILES):
        out.append(f'<rect x="{lx}" y="80" width="12" height="12" rx="3" fill="{t["series"][i]}"/>')
        out.append(f'<text x="{lx + 18}" y="91" font-size="13" fill="{t["ink"]}">{escape(label)}</text>')
        lx += 18 + 6.9 * len(label) + 28
    bw = 24
    for k, m in enumerate(metrics()):
        c, r = k % cols, k // cols
        x0 = left + c * (pw + gap_x)
        y0 = top_pad + r * (ph + gap_y)
        base_y = y0 + ph
        plot_h = ph - 46
        title = escape(m["title"])
        out.append(f'<text x="{x0}" y="{y0 + 4}" font-size="14" font-weight="600" fill="{t["ink"]}">{title}</text>')
        if m.get("note"):
            out.append(f'<text x="{x0}" y="{y0 + 21}" font-size="11.5" fill="{t["ink2"]}">{escape(m["note"])}</text>')
        for frac in (0.5, 1.0):
            gy = base_y - frac * plot_h
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{t["grid"]}" '
                       'stroke-width="1"/>')
        out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{base_y}" y2="{base_y}" stroke="{t["base"]}" '
                   'stroke-width="1"/>')
        band = (pw - 24) / 3
        for i, v in enumerate(m["vals"]):
            bx = x0 + 12 + i * band + (band - bw) / 2
            if v is None:
                out.append(f'<text x="{bx + bw / 2:.1f}" y="{base_y - 6}" font-size="11" text-anchor="middle" '
                           f'fill="{t["ink2"]}">n/a</text>')
                continue
            h = max(0.0, min(1.0, v / m["max"])) * plot_h
            out.append(bar(bx, base_y, bw, h, t["series"][i]))
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{base_y - h - 6:.1f}" font-size="12" text-anchor="middle" '
                       f'fill="{t["ink"]}">{escape(m["fmt"].format(v + 1e-9))}</text>')
    out.append(f'<text x="{left}" y="{H - 18}" font-size="11.5" fill="{t["ink2"]}">Source: results/ '
               '(generation_*.json, retrieval_*.json, ablation_metrics.json); drawn by scripts/make_figures.py. '
               'Latency: answer timings on Kaggle 2× T4.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (OUT / f"results-{name}.svg").write_text(svg(theme), encoding="utf-8")
        print(f"wrote docs/figures/results-{name}.svg")


if __name__ == "__main__":
    main()
