#!/usr/bin/env python
"""Draw the README architecture figure (standard library only).

    python scripts/make_architecture.py

Writes docs/figures/architecture-light.svg and architecture-dark.svg.
"""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
THEMES = {
    "light": {"bg": "#ffffff", "panel": "#f6f7f9", "card": "#ffffff", "line": "#d9dce1", "ink": "#191919",
              "ink2": "#5f6368", "arrow": "#8a9099", "ring": "rgba(11,11,11,0.10)", "chip": "#eef0f3",
              "quick": "#257de0", "inter": "#f47230", "smart": "#00b894", "ft": "#7c5cd6", "ftbg": "#f1edfc",
              "warn": "#b3261e"},
    "dark": {"bg": "#191919", "panel": "#202124", "card": "#26272b", "line": "#3a3c41", "ink": "#efefef",
             "ink2": "#a3a7ad", "arrow": "#7d828a", "ring": "rgba(255,255,255,0.10)", "chip": "#2e3034",
             "quick": "#338ced", "inter": "#e76624", "smart": "#00a888", "ft": "#a58cf0", "ftbg": "#2d2742",
             "warn": "#f2b8b5"},
}


class Svg:
    def __init__(self, t: dict) -> None:
        self.t = t
        self.out: list[str] = []

    def add(self, s: str) -> None:
        self.out.append(s)

    def text(self, x, y, s, size=13, weight=400, fill=None, anchor="start", mono=False) -> None:
        fam = f' font-family="{MONO}"' if mono else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{fill or self.t["ink"]}" text-anchor="{anchor}"{fam}>{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke=None, rx=10, dash=False, sw=1) -> None:
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        da = ' stroke-dasharray="5 4"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{da}/>')

    def arrow(self, pts, label=None, lx=None, ly=None, dash=False) -> None:
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = ' stroke-dasharray="5 4"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{self.t["arrow"]}" stroke-width="1.6"{da} '
                 f'marker-end="url(#head)"/>')
        if label:
            self.text(lx, ly, label, 11, 500, self.t["ink2"], "middle")

    def badge(self, x, y) -> None:
        t = self.t
        self.rect(x, y, 70, 18, t["ftbg"], rx=9)
        self.text(x + 35, y + 12.5, "fine-tuned", 10.5, 600, t["ft"], "middle")

    def card(self, x, y, w, h, title, sub=None, accent=None, ft=False, sub2=None) -> None:
        t = self.t
        self.rect(x, y, w, h, t["card"], t["line"], rx=10)
        if accent:
            self.add(f'<path d="M{x + 1:.1f},{y + 10:.1f} Q{x + 1:.1f},{y + 1:.1f} {x + 10:.1f},{y + 1:.1f} '
                     f'H{x + w - 10:.1f} Q{x + w - 1:.1f},{y + 1:.1f} {x + w - 1:.1f},{y + 10:.1f} V{y + 4:.1f} '
                     f'H{x + 1:.1f} Z" fill="{accent}"/>')
            self.rect(x + 1, y + 1, w - 2, 4, accent, rx=2)
        lines = [title] + ([sub] if sub else []) + ([sub2] if sub2 else [])
        top = y + h / 2 - (len(lines) - 1) * 8.5 + 4.5 - (9 if ft else 0)
        self.text(x + w / 2, top, title, 13, 600, t["ink"], "middle")
        for i, s in enumerate(lines[1:], 1):
            self.text(x + w / 2, top + 17 * i, s, 11.5, 400, t["ink2"], "middle")
        if ft:
            self.badge(x + w / 2 - 35, top + 17 * (len(lines) - 1) + 8)

    def cylinder(self, x, y, w, h, title, sub) -> None:
        t = self.t
        e = 7
        self.add(f'<path d="M{x},{y + e} A{w / 2},{e} 0 0 0 {x + w},{y + e} V{y + h - e} '
                 f'A{w / 2},{e} 0 0 1 {x},{y + h - e} Z" fill="{t["card"]}" stroke="{t["line"]}"/>')
        self.add(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="{t["chip"]}" '
                 f'stroke="{t["line"]}"/>')
        self.text(x + w / 2, y + h / 2 + 4, title, 12.5, 600, t["ink"], "middle")
        self.text(x + w / 2, y + h / 2 + 20, sub, 11, 400, t["ink2"], "middle")

    def diamond(self, cx, cy, w, h, l1, l2) -> None:
        t = self.t
        self.add(f'<path d="M{cx},{cy - h / 2} L{cx + w / 2},{cy} L{cx},{cy + h / 2} L{cx - w / 2},{cy} Z" '
                 f'fill="{t["card"]}" stroke="{t["line"]}" stroke-linejoin="round"/>')
        self.text(cx, cy - 2, l1, 12.5, 600, t["ink"], "middle")
        self.text(cx, cy + 14, l2, 11, 400, t["ink2"], "middle")

    def chip(self, x, y, s, fill=None, ink=None) -> float:
        w = 14 + 6.3 * len(s)
        self.rect(x, y, w, 24, fill or self.t["chip"], rx=12)
        self.text(x + w / 2, y + 16, s, 11.5, 500, ink or self.t["ink2"], "middle")
        return w


def draw(t: dict) -> str:
    W, top, H = 1400, 80, 708
    s = Svg(t)
    s.add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {top} {W} {H}" width="{W}" height="{H}" '
          f'font-family="{FONT}" role="img" aria-labelledby="title desc">')
    s.add('<title id="title">Hams RAG system architecture</title>')
    s.add('<desc id="desc">Clients call one FastAPI endpoint with three modes. Quick Search uses BM25 only. '
          'Interactive adds session memory and a query rewriter. Interactive and Smart AI Search share a '
          'retrieval-augmented generation core: dense and sparse retrieval, reciprocal rank fusion, a reranker, '
          'a calibrated relevance gate, the generator and grounding checks. An ingestion pipeline builds the '
          'chunk store and both indexes.</desc>')
    s.add(f'<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
          f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["arrow"]}"/></marker></defs>')
    s.rect(0.5, top + 0.5, W - 1, H - 1, t["bg"], t["ring"], rx=14)
    mx, mw = 32, 1000
    cx = mx + mw / 2
    s.rect(cx - 150, 104, 300, 40, t["chip"], rx=20)
    s.text(cx, 129, "Web UI  ·  CLI  ·  HTTP clients", 13, 600, t["ink"], "middle")
    s.arrow([(cx, 144), (cx, 170)])

    ay, ah = 172, 100
    s.rect(mx, ay, mw, ah, t["card"], t["line"], rx=12)
    s.text(mx + 20, ay + 30, "FastAPI gateway", 15, 650)
    s.text(mx + 150, ay + 30, "POST /v1/search", 13, 500, t["ink2"], mono=True)
    s.text(mx + 290, ay + 30, "{ mode, query, session_id, stream }", 12.5, 400, t["ink2"], mono=True)
    x = mx + 20
    for c in ["Arabic + English normalization", "Language detection: AR · EN · mixed",
              "Eastern ↔ Western digits", "SSE streaming", "Per-stage timings"]:
        x += s.chip(x, ay + 52, c) + 10

    my, mh, gap = 312, 132, 20
    cw = (mw - 2 * gap) / 3
    cols = [mx + i * (cw + gap) for i in range(3)]
    modes = [
        ("quick", "Quick Search", "quick_search",
         ["Tantivy BM25, no model calls", "Arabic light + English stemming", "Ranked snippets · document · page"]),
        ("inter", "Interactive", "interactive",
         ["Session memory · Valkey", "Rewriter · Qwen3-1.7B + LoRA", "Follow-ups become standalone queries"]),
        ("smart", "Smart AI Search", "smart_ai_search",
         ["Query goes straight to the RAG core", "Grounded answer with citations", "Follow-up suggestions"]),
    ]
    for (key, name, code, lines), x in zip(modes, cols):
        s.arrow([(x + cw / 2, ay + ah), (x + cw / 2, my - 2)])
        s.rect(x, my, cw, mh, t["card"], t["line"], rx=12)
        s.add(f'<rect x="{x:.1f}" y="{my}" width="5" height="{mh}" rx="2.5" fill="{t[key]}"/>')
        s.text(x + 22, my + 30, name, 15, 650)
        s.text(x + cw - 18, my + 30, code, 11.5, 400, t["ink2"], "end", mono=True)
        for i, ln in enumerate(lines):
            s.add(f'<circle cx="{x + 26}" cy="{my + 57 + 22 * i}" r="2.5" fill="{t[key]}"/>')
            s.text(x + 36, my + 61 + 22 * i, ln, 12.5, 400, t["ink"])
        if key == "inter":
            s.badge(x + cw - 84, my + 70)

    ky, kh = 488, 276
    s.rect(mx, ky, mw, kh, t["panel"], t["line"], rx=14, dash=True)
    s.text(mx + 20, ky + 28, "Retrieval-augmented generation core", 14, 650)
    s.text(mx + 290, ky + 28, "shared by Interactive and Smart AI Search", 12.5, 400, t["ink2"])
    for i in (1, 2):
        s.arrow([(cols[i] + cw / 2, my + mh), (cols[i] + cw / 2, ky - 2)])

    rcy = ky + 120
    bx = mx + 20
    dw = 150
    s.card(bx, rcy - 66, dw, 58, "Dense · BGE-M3", "Qdrant HNSW · INT8")
    s.badge(bx + dw - 78, rcy - 76)
    s.card(bx, rcy + 8, dw, 58, "Sparse · BM25", "Tantivy")
    x2 = bx + dw + 30
    rw = 100
    s.arrow([(bx + dw, rcy - 37), (x2 - 14, rcy - 37), (x2 - 14, rcy - 8), (x2 - 2, rcy - 8)])
    s.arrow([(bx + dw, rcy + 37), (x2 - 14, rcy + 37), (x2 - 14, rcy + 8), (x2 - 2, rcy + 8)])
    s.card(x2, rcy - 32, rw, 64, "RRF fusion", "dense + sparse")
    x3 = x2 + rw + 24
    rr = 150
    s.arrow([(x2 + rw, rcy), (x3 - 2, rcy)])
    s.card(x3, rcy - 41, rr, 82, "Reranker", "bge-reranker-v2-m3", ft=True)
    x4 = x3 + rr + 24
    gw = 120
    s.arrow([(x3 + rr, rcy), (x4 - 2, rcy)])
    s.diamond(x4 + gw / 2, rcy, gw, 92, "Relevance gate", "calibrated")
    x5 = x4 + gw + 46
    gn = 150
    s.arrow([(x4 + gw, rcy), (x5 - 2, rcy)], "evidence", x4 + gw + 23, rcy - 8)
    s.card(x5, rcy - 41, gn, 82, "Generator", "Qwen3-4B · vLLM", sub2="streamed over SSE")
    x6 = x5 + gn + 24
    ck = mx + mw - 20 - x6
    s.arrow([(x5 + gn, rcy), (x6 - 2, rcy)])
    s.card(x6, rcy - 41, ck, 82, "Grounding checks", "citations · numbers", sub2="language · valid sources")

    by = ky + kh - 78
    s.arrow([(x4 + gw / 2, rcy + 46), (x4 + gw / 2, by - 2)], "no evidence", x4 + gw / 2 + 42, rcy + 76)
    s.rect(x4 + gw / 2 - 96, by, 192, 52, t["card"], t["line"], rx=10)
    s.text(x4 + gw / 2, by + 22, "Not found in knowledge bank", 12.5, 600, t["ink"], "middle")
    s.text(x4 + gw / 2, by + 39, "abstains instead of guessing", 11, 400, t["ink2"], "middle")
    s.arrow([(x6 + ck / 2, rcy + 41), (x6 + ck / 2, by - 2)])
    aw = x6 + ck - x5 - 10
    s.rect(x6 + ck - aw, by, aw, 52, t["card"], t["smart"], rx=10, sw=1.5)
    s.text(x6 + ck - aw / 2, by + 22, "Answer + citations + follow-ups", 12.5, 600, t["ink"], "middle")
    s.text(x6 + ck - aw / 2, by + 39, "in the language of the question", 11, 400, t["ink2"], "middle")
    s.text(bx, by + 22, "Generator: base model in the recommended", 11.5, 400, t["ink2"])
    s.text(bx, by + 39, "configuration; LoRA in the finetuned profile", 11.5, 400, t["ink2"])

    ix, iw = 1064, 304
    iy, ih = ay, ky + kh - ay
    s.rect(ix, iy, iw, ih, t["panel"], t["line"], rx=14, dash=True)
    s.text(ix + 20, iy + 30, "Ingestion", 15, 650)
    s.text(ix + iw - 18, iy + 30, "upload · CLI", 11.5, 400, t["ink2"], "end", mono=True)
    steps = [("Documents", "PDF · DOCX · HTML · MD · TXT", False),
             ("Loaders", "structure + page numbers", False),
             ("Section-aware chunker", "headings kept with text", False),
             ("Embedder · BGE-M3", "dense vectors", True)]
    y = iy + 52
    bw2 = iw - 40
    for i, (a, b, ft) in enumerate(steps):
        h = 72 if ft else 54
        s.card(ix + 20, y, bw2, h, a, b, ft=ft)
        y += h
        if i < len(steps) - 1:
            s.arrow([(ix + iw / 2, y), (ix + iw / 2, y + 22)])
            y += 24
    s.arrow([(ix + iw / 2, y), (ix + iw / 2, y + 24)])
    y += 26
    s.cylinder(ix + 20, y, bw2, 66, "SQLite chunk store", "source of truth")
    y += 66
    s.arrow([(ix + iw / 2 - 50, y), (ix + 20 + 62, y + 26)])
    s.arrow([(ix + iw / 2 + 50, y), (ix + iw - 20 - 62, y + 26)])
    y += 28
    hw = (bw2 - 14) / 2
    s.cylinder(ix + 20, y, hw, 66, "Tantivy", "BM25 index")
    s.cylinder(ix + 34 + hw, y, hw, 66, "Qdrant", "HNSW · INT8")
    y += 66
    s.text(ix + iw / 2, y + 24, "changed files re-indexed in all stores", 11.5, 400, t["ink2"], "middle")
    s.add("</svg>")
    return "\n".join(s.out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (OUT / f"architecture-{name}.svg").write_text(draw(theme), encoding="utf-8")
    print(f"wrote {OUT / 'architecture-light.svg'} and architecture-dark.svg")


if __name__ == "__main__":
    main()
