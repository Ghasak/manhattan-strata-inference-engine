#!/usr/bin/env python3
"""Builds the landing-page figures of Manhattan Strata (docs/manhattan/figures/*-light.svg, *-dark.svg).

    python3 tools/manhattan/figures/make_figures.py

Plain SVG (no dependencies) so GitHub shows them in README.md through <picture> (light / dark). Figures 1–4 use
DATA / CARDS (v0.2.0, docs/manhattan/RELEASES.md); figures 5–8 use FLASHNEXT (v0.3.0). Update them when a release
changes the numbers, then re-run.
Chart colors: the validated categorical pair (blue / orange), checked with the dataviz validator for both surfaces;
figure 8 adds the third Okabe-Ito-safe hue (teal) and labels every bar, so color is never the only cue.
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


FLASHNEXT = {  # v0.3.0, 4 Tesla P100 + 2 Tesla V100 (figures 5–8)
    "sizes": ["758 tokens", "28.5k tokens", "98k tokens"],
    "pp": {"v030": [456, 2145, 2610], "old": [360, 1266, 1684]},
    "ttft": {"v030": [1.68, 13.36, 37.77], "old": [2.12, 22.60, 58.50]},
    "steps": [
        ("Step 1 — old engine", "v0.2.4 code, old settings", 1684),
        ("Step 2 — P100 FP16 expert tiles", "plus fast dense math and faster selection", 2454),
        ("Step 3 — smaller prompt buffers", "plus the Q6_K kernel", 2610),
    ],
    "kernel": {
        "sizes": ["2,048 tokens", "4,096 tokens", "8,192 tokens"],
        "old": [125.9, 153.4, 223.7],
        "fp32": [44.3, 87.1, 154.2],
        "fp16": [27.7, 53.0, 92.9],
    },
}
COND = ["4 Tesla P100 + 2 Tesla V100 · medians (6 short runs, 2 long runs) · temperature 1.0, 256 output tokens",
        "cards at 60 °C or less before each long read"]


def _legend(s: Svg, y, items, x=20):
    for col, label in items:
        s.parts.append(f'<rect x="{x}" y="{y - 13}" width="14" height="14" rx="3" fill="{col}"/>')
        s.text(x + 22, y, label, 13, 400, anchor="start")
        x += 22 + round(len(label) * 7.0) + 32


def _axis(s: Svg, t: dict, x0, y0, pw, ph, vmax, ticks, tick_fmt):
    base = y0 + ph
    for v in ticks:
        gy = base - ph * v / vmax
        s.line(x0, gy, x0 + pw, gy, t["grid"], 1)
        s.text(x0 - 8, gy + 4, tick_fmt.format(v), 12, 400, t["ink2"], "end")
    s.line(x0, base, x0 + pw, base, t["ink2"], 1.2)
    return base


def _bars(s: Svg, t: dict, x0, y0, pw, ph, vmax, ticks, tick_fmt, val_fmt, groups, cols, bar_w=46, gap=8):
    base = _axis(s, t, x0, y0, pw, ph, vmax, ticks, tick_fmt)
    gw = pw / len(groups)
    total = len(cols) * bar_w + (len(cols) - 1) * gap
    for g, (label, vals, note) in enumerate(groups):
        cx = x0 + gw * (g + 0.5)
        for i, v in enumerate(vals):
            bx = cx - total / 2 + i * (bar_w + gap)
            bh = ph * v / vmax
            s.parts.append(f'<rect x="{bx:.1f}" y="{base - bh:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{cols[i]}"/>')
            s.text(bx + bar_w / 2, base - bh - 6, val_fmt.format(v), 12, 600)
        s.text(cx, base + 20, label, 12, 400, t["ink2"])
        if note:
            s.text(cx, base + 38, note, 13, 600)


def _caption(s: Svg, t: dict, y, lines):
    for i, ln in enumerate(lines):
        s.text(470, y + 18 * i, ln, 12, 400, t["ink2"])


def fig_flashnext_prompt(theme: str):
    t = THEMES[theme]
    s = Svg(940, 404, t, "Prompt reading speed of Qwen3.8-Flash-Next at 758, 28.5k and 98k tokens: old engine vs v0.3.0")
    s.text(20, 26, "Figure 5 — Qwen3.8-Flash-Next prompt reading speed, old vs v0.3.0 (tokens/s, higher is better)",
           13, 600, t["ink2"], "start")
    _legend(s, 56, [(t["s1"], "v0.3.0 — shipped"), (t["s2"], "Old — v0.2.4 code, old settings")])
    old, new = FLASHNEXT["pp"]["old"], FLASHNEXT["pp"]["v030"]
    gains = [round((n / o - 1) * 100) for n, o in zip(new, old)]
    assert gains == [27, 69, 55], gains
    groups = [(size, [new[i], old[i]], f"+{gains[i]} % faster") for i, size in enumerate(FLASHNEXT["sizes"])]
    _bars(s, t, 64, 104, 852, 210, 3000, [0, 1000, 2000, 3000], "{:,.0f}", "{:,.0f}", groups, [t["s1"], t["s2"]])
    _caption(s, t, 374, COND)
    s.save("fig5-flashnext-prompt", theme)


def fig_flashnext_ttft(theme: str):
    t = THEMES[theme]
    s = Svg(940, 404, t, "Time to first token of Qwen3.8-Flash-Next at 758, 28.5k and 98k tokens: old engine vs v0.3.0")
    s.text(20, 26, "Figure 6 — Qwen3.8-Flash-Next time to first token, old vs v0.3.0 (seconds, lower is better)",
           13, 600, t["ink2"], "start")
    _legend(s, 56, [(t["s1"], "v0.3.0 — shipped"), (t["s2"], "Old — v0.2.4 code, old settings")])
    old, new = FLASHNEXT["ttft"]["old"], FLASHNEXT["ttft"]["v030"]
    gains = [round((n - o) / o * 100) for n, o in zip(new, old)]
    assert gains == [-21, -41, -35], gains
    groups = [(size, [new[i], old[i]], f"−{abs(gains[i])} % time") for i, size in enumerate(FLASHNEXT["sizes"])]
    _bars(s, t, 64, 104, 852, 210, 60, [0, 15, 30, 45, 60], "{:g}", "{:.2f}", groups, [t["s1"], t["s2"]])
    _caption(s, t, 374, COND)
    s.save("fig6-flashnext-ttft", theme)


def fig_flashnext_steps(theme: str):
    t = THEMES[theme]
    s = Svg(940, 416, t, "How Qwen3.8-Flash-Next 98k-token prompt read speed grew in steps: 1,684, 2,454, 2,610 tokens per second")
    s.text(20, 26, "Figure 7 — 98k-token prompt read speed: how the steps add up (tokens/s, higher is better)",
           13, 600, t["ink2"], "start")
    x0, y0, pw, ph, vmax = 64, 104, 852, 210, 3000
    base = _axis(s, t, x0, y0, pw, ph, vmax, [0, 1000, 2000, 3000], "{:,.0f}")
    steps = FLASHNEXT["steps"]
    gw = pw / len(steps)
    for i, (name, detail, val) in enumerate(steps):
        cx = x0 + gw * (i + 0.5)
        bh = ph * val / vmax
        col = t["s2"] if i == 0 else t["s1"]
        s.parts.append(f'<rect x="{cx - 60:.1f}" y="{base - bh:.1f}" width="120" height="{bh:.1f}" rx="2" fill="{col}"/>')
        s.text(cx, base - bh - 8, f"{val:,}", 14, 600)
        s.text(cx, base + 22, name, 13, 600)
        s.text(cx, base + 40, detail, 12, 400, t["ink2"])
        if i:
            gain = round((val / steps[i - 1][2] - 1) * 100)
            gx = x0 + gw * i
            s.line(gx - 60, 220, gx + 60, 220, t["ink2"], 2, arrow=True)
            s.text(gx, 212, f"+{gain} %", 13, 600)
    assert [round((steps[i][2] / steps[i - 1][2] - 1) * 100) for i in (1, 2)] == [46, 6]
    _caption(s, t, 386, [COND[0], f"{COND[1]} · each step bundles several changes"])
    s.save("fig7-flashnext-steps", theme)


def fig_p100_kernel(theme: str):
    t = THEMES[theme]
    s = Svg(940, 404, t, "Prompt-expert time of one layer on a P100, IQ3_XXS / Q5_0, at 2,048, 4,096 and 8,192 tokens: old FP16 + cuBLAS path 125.9, 153.4, 223.7 ms; FP32 tiles 44.3, 87.1, 154.2 ms; FP16 tiles 27.7, 53.0, 92.9 ms")
    s.text(20, 26, "Figure 8 — P100 prompt-expert time, one layer, IQ3_XXS / Q5_0 (milliseconds, lower is better)",
           13, 600, t["ink2"], "start")
    _legend(s, 56, [(t["s2"], "Old — FP16 + cuBLAS path"), (t["s3"], "FP32 tiles"), (t["s1"], "FP16 tiles")])
    k = FLASHNEXT["kernel"]
    groups = [(size, [k["old"][i], k["fp32"][i], k["fp16"][i]], None) for i, size in enumerate(k["sizes"])]
    _bars(s, t, 64, 104, 852, 220, 250, [0, 50, 100, 150, 200, 250], "{:g}", "{:.1f}", groups,
          [t["s2"], t["s3"], t["s1"]], bar_w=48)
    _caption(s, t, 378, ["One layer's prompt experts on a P100, IQ3_XXS / Q5_0; lower is better"])
    s.save("fig8-p100-expert-kernel", theme)


if __name__ == "__main__":
    for th in THEMES:
        fig_system(th); fig_gpus(th); fig_gitflow(th); fig_speed(th)
        fig_flashnext_prompt(th); fig_flashnext_ttft(th); fig_flashnext_steps(th); fig_p100_kernel(th)
    print(f"wrote {len(list(OUT.glob('*.svg')))} SVG files to {OUT}")
