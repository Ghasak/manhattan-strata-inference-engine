#!/usr/bin/env python3
"""Builds the landing-page figures of Manhattan Strata (docs/manhattan/figures/*-light.svg, *-dark.svg).

    python3 tools/manhattan/figures/make_figures.py

Plain SVG (no dependencies) so GitHub shows them in README.md through <picture> (light / dark). Numbers come from
docs/manhattan/RELEASES.md (v0.2.0); update DATA below when a release changes them, then re-run.
Chart colors: the validated categorical pair (blue / orange), checked with the dataviz validator for both surfaces.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[3] / "docs" / "manhattan" / "figures"

THEMES = {
    "light": dict(bg="#ffffff", panel="#f6f8fa", ink="#191919", ink2="#666666", line="#c9ced6", grid="#e6e8eb",
                  s1="#257de0", s2="#f47230", s3="#00b894", s4="#d28e05", s5="#e24d8b", s6="#008a17"),
    "dark": dict(bg="#191919", panel="#232629", ink="#efefef", ink2="#9c9c9c", line="#4a4f55", grid="#33373b",
                 s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05", s5="#e24d8b", s6="#0aac23"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"

DATA = {  # v0.2.0, HTTP front end, temperature 1.0 / top_p 0.95, 256 output tokens (docs/manhattan/RELEASES.md)
    "sizes": ["703 tokens", "28,302 tokens", "113,112 tokens"],
    "tgs": {"fork": [107.3, 83.2, 83.5], "prev": [72.6, 59.5, 64.8]},
    "pp": {"fork": [474, 2114, 2315], "prev": [365, 1245, 1605]},
}
CARDS = [  # (card, blocks, expert GiB, note)
    ("P100 12 GB", "blocks 0–4", "3.2", "sm_60 · FP32"),
    ("P100 16 GB", "blocks 5–10", "8.0", "sm_60 · FP32"),
    ("P100 16 GB", "blocks 11–16", "6.4", "sm_60 · FP32"),
    ("P100 16 GB", "blocks 17–22", "8.0", "sm_60 · FP32"),
    ("V100 16 GB", "blocks 23–31", "11.2", "sm_70 · FP16 TC"),
    ("V100 16 GB", "blocks 32–39", "9.6", "+ head + MTP"),
]


class Svg:
    def __init__(self, w: int, h: int, t: dict, title: str):
        self.w, self.h, self.t = w, h, t
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      f'role="img" aria-label="{escape(title)}" font-family="{FONT}">',
                      f"<title>{escape(title)}</title>",
                      '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                      f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["ink2"]}"/></marker></defs>',
                      f'<rect width="{w}" height="{h}" rx="10" fill="{t["bg"]}"/>']

    def rect(self, x, y, w, h, fill=None, stroke=None, rx=8, dash=False, sw=1.5):
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill or self.t["panel"]}" '
                          f'stroke="{stroke or self.t["line"]}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=13, weight=400, color=None, anchor="middle"):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color or self.t["ink"]}" '
                          f'text-anchor="{anchor}">{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color=None, sw=1.5, arrow=False, dash=False, both=False):
        a = ' marker-end="url(#arr)"' if arrow else ""
        a += ' marker-start="url(#arr)"' if both else ""
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color or self.t["ink2"]}" '
                          f'stroke-width="{sw}"{a}{d}/>')

    def path(self, d, color, sw=2.5, dash=False, arrow=False):
        a = ' marker-end="url(#arr)"' if arrow else ""
        ds = ' stroke-dasharray="5 4"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{a}{ds}/>')

    def dot(self, x, y, color, r=7):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{self.t["bg"]}" stroke-width="2"/>')

    def save(self, name: str, theme: str):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}-{theme}.svg").write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def fig_system(theme: str):
    t = THEMES[theme]
    s = Svg(940, 300, t, "Request path: clients, serve front end, strata-nemochonk engine, six GPUs, host-RAM parking")
    boxes = [(20, "Clients", ["OpenAI / Anthropic", "compatible API"]),
             (250, "serve front end", ["terminal/serve (Python)", "chat template · thinking", "restore (E-012)"]),
             (480, "strata-nemochonk", ["nc engine (C++/CUDA)", "--serve line protocol", "E-001 … E-015"]),
             (710, "6 GPUs", ["4 × P100 + 2 × V100", "pipelined stages", "(figure 2)"])]
    for x, title, lines in boxes:
        s.rect(x, 40, 210, 120)
        s.text(x + 105, 72, title, 15, 600)
        for i, ln in enumerate(lines):
            s.text(x + 105, 98 + 20 * i, ln, 13, 400, t["ink2"])
    for x in (230, 460, 690):
        s.line(x, 100, x + 20, 100, arrow=True, sw=2)
    s.rect(480, 210, 440, 70, dash=True)
    s.text(700, 240, "Host RAM: conversation parking (E-001)", 14, 600)
    s.text(700, 262, "100 GiB · 20 chats · from 1,024 tokens · restore in 14–81 ms", 13, 400, t["ink2"])
    s.line(585, 162, 585, 208, both=True, arrow=True)
    s.text(20, 24, "Figure 1 — request path", 13, 600, t["ink2"], "start")
    s.save("fig1-system", theme)


def fig_gpus(theme: str):
    t = THEMES[theme]
    s = Svg(940, 270, t, "Six-card layout: 40 blocks over 4 P100 and 2 V100, pinned host bridge between stages")
    w, gap, x0 = 134, 20, 20
    for i, (card, blocks, exp, note) in enumerate(CARDS):
        x = x0 + i * (w + gap)
        col = t["s1"] if card.startswith("V100") else t["s2"]   # blue = V100, orange = P100
        s.rect(x, 50, w, 150, stroke=col, sw=2)
        s.text(x + w / 2, 78, card, 14, 600)
        s.text(x + w / 2, 104, blocks, 13)
        s.text(x + w / 2, 128, f"experts {exp} GiB", 13, 400, t["ink2"])
        s.text(x + w / 2, 152, note, 13, 400, t["ink2"])
        s.text(x + w / 2, 186, f"stage {i}", 12, 400, t["ink2"])
        if i < len(CARDS) - 1:
            s.line(x + w + 2, 125, x + w + gap - 2, 125, arrow=True, sw=2)
    s.text(470, 232, "Between stages: pinned host bridge (GPU peer-to-peer copies zeros on this host, E-003)", 13, 400, t["ink2"])
    s.text(470, 254, "Prefill: stage i−1 reads chunk k+1 while stage i reads chunk k (E-004, E-006) · all 14,848 experts in VRAM", 13, 400, t["ink2"])
    s.text(20, 26, "Figure 2 — six-card layout (split 5,11,17,23,32)", 13, 600, t["ink2"], "start")
    s.save("fig2-gpus", theme)


def fig_gitflow(theme: str):
    t = THEMES[theme]
    s = Svg(940, 400, t, "git-flow in this fork: master, hotfix, release, develop, feature and upstream-main lanes")
    lanes = [("master", t["s1"], "releases, tagged vX.Y.Z"), ("hotfix/vX.Y.Z", t["s5"], "from master, back to both"),
             ("release/vX.Y.Z", t["s4"], "version + tracker only"), ("develop", t["s2"], "integration, next release"),
             ("feature/<name>", t["s3"], "one change, one PR"), ("upstream-main", t["s6"], "mirror of Niko1221/Strata")]
    ys = {name: 60 + 55 * i for i, (name, _, _) in enumerate(lanes)}
    for name, col, note in lanes:
        y = ys[name]
        s.line(200, y, 920, y, t["grid"], 2)
        s.text(20, y - 2, name, 14, 600, anchor="start")
        s.text(20, y + 15, note, 12, 400, t["ink2"], "start")
    C = {n: c for n, c, _ in lanes}
    M, H, R, D, F, U = (ys[n] for n, _, _ in lanes)
    s.dot(230, U, C["upstream-main"]); s.text(230, U + 26, "v0.2.41", 12, 400, t["ink2"])
    s.path(f"M230,{U} C260,{U} 260,{D} 290,{D}", C["upstream-main"])
    s.dot(290, D, C["develop"]); s.text(290, D - 14, "12 patch commits", 12, 400, t["ink2"])
    s.path(f"M290,{D} C330,{D} 330,{F} 370,{F}", C["feature/<name>"])
    s.path(f"M370,{F} L430,{F}", C["feature/<name>"])
    s.dot(370, F, C["feature/<name>"]); s.dot(430, F, C["feature/<name>"])
    s.path(f"M430,{F} C470,{F} 470,{D} 510,{D}", C["feature/<name>"])
    s.dot(510, D, C["develop"]); s.text(510, D - 14, "PR merged", 12, 400, t["ink2"])
    s.path(f"M510,{D} C550,{D} 550,{R} 590,{R}", C["release/vX.Y.Z"])
    s.dot(590, R, C["release/vX.Y.Z"]); s.text(590, R - 14, "release/v0.0.1", 12, 400, t["ink2"])
    s.path(f"M590,{R} C630,{R} 630,{M} 670,{M}", C["release/vX.Y.Z"])
    s.dot(670, M, C["master"], 9); s.text(670, M - 16, "tag v0.0.1", 13, 600)
    s.path(f"M590,{R} C640,{R} 660,{D} 700,{D}", C["release/vX.Y.Z"])
    s.dot(700, D, C["develop"]); s.text(700, D + 24, "back-merge", 12, 400, t["ink2"])
    s.path(f"M670,{M} C720,{M} 720,{H} 770,{H}", C["hotfix/vX.Y.Z"], dash=True)
    s.dot(770, H, C["hotfix/vX.Y.Z"]); s.text(770, H - 14, "hotfix (when needed)", 12, 400, t["ink2"])
    s.path(f"M770,{H} C820,{H} 820,{M} 870,{M}", C["hotfix/vX.Y.Z"], dash=True)
    s.path(f"M770,{H} C830,{H} 840,{D} 890,{D}", C["hotfix/vX.Y.Z"], dash=True)
    s.dot(870, M, C["master"], 9); s.text(870, M - 16, "v0.0.2", 13, 600)
    s.dot(890, D, C["develop"])
    s.text(20, 26, "Figure 3 — branching model (time runs left to right; dashed = future)", 13, 600, t["ink2"], "start")
    s.save("fig3-gitflow", theme)


def fig_speed(theme: str):
    t = THEMES[theme]
    s = Svg(940, 380, t, "Speed of this fork vs the previous engine: decode and prompt read at three prompt sizes")
    s.text(20, 26, "Figure 4 — v0.2.0 vs the rig's previous engine (HTTP front end, temp 1.0, 256 tokens out)", 13, 600, t["ink2"], "start")
    lx = 20
    for col, label in ((t["s1"], "This fork v0.2.0 — Mistral 5 Nano (NemoChonk-95B-A7B)"),
                       (t["s2"], "Previous engine — Strata v0.2.23, Qwen3.8-Flash-Next")):
        s.parts.append(f'<rect x="{lx}" y="44" width="14" height="14" rx="3" fill="{col}"/>')
        s.text(lx + 22, 56, label, 13, 400, anchor="start")
        lx += 440
    panels = [("Decode speed (tokens/s, higher is better)", DATA["tgs"], 120, "{:.1f}"),
              ("Prompt read speed (tokens/s, higher is better)", DATA["pp"], 2500, "{:,.0f}")]
    for p, (title, vals, vmax, fmt) in enumerate(panels):
        x0, y0, pw, ph = 50 + p * 460, 100, 400, 210
        s.text(x0, y0 - 14, title, 13, 600, anchor="start")
        for k in range(5):
            gy = y0 + ph - ph * k / 4
            s.line(x0, gy, x0 + pw, gy, t["grid"], 1)
            s.text(x0 - 8, gy + 4, fmt.format(vmax * k / 4) if p else f"{vmax * k / 4:.0f}", 12, 400, t["ink2"], "end")
        gw = pw / 3
        for g, size in enumerate(DATA["sizes"]):
            for b, (key, col) in enumerate((("fork", t["s1"]), ("prev", t["s2"]))):
                v = vals[key][g]
                bh = ph * v / vmax
                bx = x0 + g * gw + gw / 2 - 40 + b * 42
                s.parts.append(f'<rect x="{bx:.1f}" y="{y0 + ph - bh:.1f}" width="38" height="{bh:.1f}" rx="2" fill="{col}"/>')
                s.text(bx + 19, y0 + ph - bh - 6, fmt.format(v), 12, 600)
            s.text(x0 + g * gw + gw / 2, y0 + ph + 20, size, 12, 400, t["ink2"])
        s.line(x0, y0 + ph, x0 + pw, y0 + ph, t["ink2"], 1.2)
    s.text(470, 362, "Faster than the previous engine at all three sizes; the 113,112-token row is one run (docs/manhattan/RELEASES.md).", 13, 400, t["ink2"])
    s.save("fig4-speed", theme)


if __name__ == "__main__":
    for th in THEMES:
        fig_system(th); fig_gpus(th); fig_gitflow(th); fig_speed(th)
    print(f"wrote {len(list(OUT.glob('*.svg')))} SVG files to {OUT}")
