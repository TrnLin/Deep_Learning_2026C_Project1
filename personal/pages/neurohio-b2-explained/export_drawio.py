"""Export the page's "architecture at a glance" diagram as an editable draw.io file for the report (figure D3, B2).

Same layout, shapes, wires and weight counts as src/app_arch.js, restyled in the light draw.io palette of the CNN's
report/figures/D3_architecture.drawio (blue = Guesser, orange = Fixer, green = Reader). The slab faces carry the real
pictures of one validation example, taken from the built page with headless Chrome and upscaled without smoothing.

    <main checkout>/.venv/bin/python3 export_drawio.py [out.drawio]     # needs Pillow and google-chrome

Every shape is a normal draw.io cell, so text, colours and positions can be edited in app.diagrams.net.
"""
import base64
import html
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "D3_b2_architecture.drawio"
PAGE = json.loads((HERE / "src_data/page_data.json").read_text())

COL = {"g": ("#dae8fc", "#6c8ebf", "#1f4e8c"), "f": ("#ffe6cc", "#d79b00", "#9a5b00"), "r": ("#d5e8d4", "#82b366", "#3d6b2a")}
TXT, MUTED = "#333333", "#666666"

# ---- the steps and their geometry, as in src/app_arch.js
P = PAGE["parts"]
STEPS = [  # key, stage, name lines, shape label, trainable weights
    ("in", "g", ["Spectrum", "(input)"], "32×32×1", 0), ("phys", "g", ["Physics maps"], "32×32×7", 0),
    ("p1", "g", ["Conv pair 1"], "16×16×10", 1570), ("p2", "g", ["Conv pair 2"], "8×8×20", 5480),
    ("p3", "g", ["Conv pair 3", "+ squeeze"], "4×4×10 = 160", 13930), ("mh", "g", ["Brightness head → M̂"], "1", 4609),
    ("dh", "g", ["Drawing head"], "22×22×1", 25252), ("tu", "g", ["Shape & clean", "→ s0"], "32×32 (s0)", 741),
    ("hio", "f", ["Fixer (HIO + ER)"], "32×32 + e", 0), ("turn", "r", ["Turn 180°"], "2 × 32×32", 0),
    ("enc", "r", ["Picture eye ×2"], "2 × 1,280", P["encoder"]), ("md", "r", ["Mean & abs. difference"], "2,560", 0),
    ("spec", "r", ["Spectrum eye"], "768", P["spec"]), ("gate", "r", ["Gates"], "2", P["gates"]),
    ("head", "r", ["Join → Dense", "9 classes"], "3,330 → 9", P["head"]),
]
assert sum(s[4] for s in STEPS) == P["total"], "weights must add up to the model total"
N = {
    "in": dict(x=70, y=150, H=32, C=1), "phys": dict(x=200, y=150, H=32, C=7), "p1": dict(x=335, y=150, H=16, C=10),
    "p2": dict(x=455, y=150, H=8, C=20), "p3": dict(x=565, y=150, H=4, C=10), "mh": dict(x=790, y=50, V=1),
    "dh": dict(x=790, y=150, H=22, C=1), "tu": dict(x=1020, y=150, H=32, C=1), "hio": dict(x=75, y=450, H=32, C=1),
    "turn": dict(x=250, y=410, H=32, C=1, twin=True), "enc": dict(x=410, y=410, V=1280, two=True),
    "md": dict(x=540, y=410, V=2560), "spec": dict(x=410, y=556, V=768), "gate": dict(x=540, y=626, V=2),
    "head": dict(x=930, y=483, V=3330, out=9),
}
WIRES = [  # svg path, dashed, arrow
    ("M 122 150 H 153", 0, 1), ("M 259 150 H 308", 0, 1), ("M 376 150 H 437", 0, 1), ("M 490 150 H 552", 0, 1),
    ("M 592 150 H 755", 0, 1), ("M 615 150 V 50 H 782", 0, 1), ("M 137 150 V 250 H 685 V 160", 1, 1),
    ("M 830 150 H 973", 0, 1), ("M 283 150 V 266 H 902 V 160", 1, 1), ("M 1072 150 H 1130 V 326 H 10 V 450 H 28", 0, 1),
    ("M 802 50 H 1130 V 150", 0, 1), ("M 127 430 H 165 V 410 H 191", 0, 1), ("M 314 410 H 393", 0, 1),
    ("M 430 410 H 532", 0, 1), ("M 274 556 H 402", 0, 1), ("M 127 472 H 165 V 626 H 532", 0, 1),
    ("M 551 410 H 790 V 475 H 922", 0, 1), ("M 421 556 H 790 V 491 H 922", 0, 1), ("M 551 626 H 680 V 410", 1, 0),
]
side = lambda H: 12 + 2.4 * H
depth = lambda C: 3 + 4.2 * math.log2(C + 1)
vec_h = lambda n: min(12 + 6.4 * math.log2(n + 1), 86)


def page_images():
    """The slab pictures as the built page paints them, keyed by the face's top-left corner."""
    page = HERE / "neurohio_b2_explained.html"
    dom = subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--force-prefers-reduced-motion",
                          "--virtual-time-budget=6000", "--dump-dom", page.as_uri()], capture_output=True, text=True, timeout=120).stdout
    i = dom.find('id="arch-svg"')
    out = {}
    for a in re.findall(r"<image ([^>]*)>", dom[i:dom.find("</svg>", i)]):
        d = dict(re.findall(r'([\w-]+)="([^"]*)"', a))
        raw = base64.b64decode(d["href"].split(",", 1)[1])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im = im.resize((im.width * max(1, 128 // im.width), im.height * max(1, 128 // im.height)), Image.NEAREST)
        buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
        out[(round(float(d["x"])), round(float(d["y"]))) ] = base64.b64encode(buf.getvalue()).decode()
    assert len(out) >= 10, f"expected the slab pictures, found {len(out)}"
    return out


cells, nid = [], [1]


def new_id():
    nid[0] += 1
    return f"c{nid[0]}"


def vertex(x, y, w, h, style, value=""):
    cells.append(f'<mxCell id="{new_id()}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')


def edge(pts, style):
    (sx, sy), (tx, ty), mid = pts[0], pts[-1], pts[1:-1]
    way = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in mid)
    cells.append(f'<mxCell id="{new_id()}" value="" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                 f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
                 + (f'<Array as="points">{way}</Array>' if mid else "") + "</mxGeometry></mxCell>")


def text(x, y, w, h, value, size=10, color=TXT, bold=False, italic=False, align="center", mono=False):
    style = (f"text;html=1;align={align};verticalAlign=middle;whiteSpace=nowrap;fontSize={size};fontColor={color};"
             f"fontStyle={(1 if bold else 0) + (2 if italic else 0)};" + ("fontFamily=Courier New;" if mono else ""))
    vertex(x, y, w, h, style, value)


def slab(x, y, w, h, d, st, img=None):
    """Front face (x, y, w, h) with depth d up and to the right: a draw.io cube plus the picture on its face."""
    fill, stroke, _ = COL[st]
    s = max(2.0, d * 0.7)
    vertex(x, y - s, w + s, h + s, f"shape=cube;whiteSpace=wrap;html=1;size={s:.1f};darkOpacity=0.06;darkOpacity2=0.14;"
                                   f"fillColor={fill};strokeColor={stroke};")
    if img:
        vertex(x, y, w, h, f"shape=image;html=1;aspect=fixed;imageAspect=0;image=data:image/png,{img};"
                           f"imageBorder={stroke};strokeWidth=1;")


def path_points(d):
    tok, pts, x, y = d.split(), [], 0.0, 0.0
    i = 0
    while i < len(tok):
        c = tok[i]
        if c == "M": x, y = float(tok[i + 1]), float(tok[i + 2]); i += 3
        elif c == "H": x = float(tok[i + 1]); i += 2
        elif c == "V": y = float(tok[i + 1]); i += 2
        pts.append((x, y))
    return pts


def main():
    imgs = page_images()
    pic = lambda x, y: imgs.get((round(x), round(y)))
    # wires first, so the slabs sit on top of them
    for d, dash, arrow in WIRES:
        edge(path_points(d), "edgeStyle=none;html=1;rounded=0;strokeWidth=1.2;" +
             ("dashed=1;strokeColor=#999999;" if dash else "strokeColor=#555555;") +
             ("endArrow=block;endFill=1;endSize=5;" if arrow else "endArrow=none;"))
    for x, y, t in ((685, 150, "concat 288"), (615, 100, "concat 190"), (902, 150, "concat 7 ch")):
        w = len(t) * 5.9 + 16
        vertex(x - w / 2, y - 8, w, 16, f"rounded=1;arcSize=50;html=1;fillColor=#ffffff;strokeColor={COL['g'][1]};"
                                        f"fontSize=9;fontColor={COL['g'][2]};fontFamily=Courier New;", t)
    text(300, 237, 260, 14, "128 numbers: coarse upper half of the spectrum", 9, MUTED, italic=True, align="left")
    text(440, 253, 220, 14, "6 physics maps, cropped to 22×22", 9, MUTED, italic=True, align="left")
    text(1000, 242, 126, 28, "s0 + M̂ (+ spectrum)<br>→ Fixer", 9, MUTED, italic=True, align="right")
    text(176, 633, 80, 14, "fit error e", 9, MUTED, italic=True, align="left")
    for x, y in ((680, 410), (680, 556)):
        vertex(x - 7, y - 7, 14, 14, f"ellipse;html=1;fillColor=#ffffff;strokeColor={COL['f'][1]};fontColor={COL['f'][1]};"
                                     "fontSize=11;fontStyle=1;spacing=0;spacingTop=-2;", "×")
    # HIO loop arrow and the "input again" slab of the spectrum eye
    edge([(59, 372), (75, 362), (91, 372)], f"curved=1;html=1;strokeColor={COL['f'][1]};endArrow=block;endFill=1;endSize=4;")
    text(25, 346, 100, 14, "×1,290 iterations", 9, MUTED, italic=True)
    slab(213, 534, 44, 44, depth(7), "g", pic(213, 534))
    text(195, 500, 80, 14, "32×32×7", 10, TXT, bold=True)
    text(165, 584, 140, 28, "the input spectrum again<br>+ its 6 physics maps", 9, MUTED, italic=True)

    for key, st, names, shape, w in STEPS:
        n = N[key]
        if "V" in n:
            h = vec_h(n["V"])
            xs = [n["x"] - 9, n["x"] + 9] if n.get("two") else [n["x"]]
            for cx in xs:
                slab(cx - 4.5, n["y"] - h / 2, 9, h, 6, st)
            top, bottom = n["y"] - h / 2 - 6, n["y"] + h / 2
            if n.get("out"):
                h2 = vec_h(n["out"])
                edge([(n["x"] + 14, n["y"]), (n["x"] + 52, n["y"])], "edgeStyle=none;html=1;strokeColor=#555555;endArrow=block;endFill=1;endSize=5;")
                slab(n["x"] + 56, n["y"] - h2 / 2, 9, h2, 6, st)
                text(n["x"] + 70, n["y"] - 14, 80, 28, "softmax<br>9 probabilities", 9, MUTED, italic=True, align="left")
        else:
            s, d = side(n["H"]), depth(n["C"])
            offs = [(-12, -10), (12, 10)] if n.get("twin") else [(0, 0)]
            for ox, oy in offs:
                fx, fy = n["x"] - s / 2 + ox, n["y"] - s / 2 + oy
                slab(fx, fy, s, s, d, st, pic(fx, fy))
            top = n["y"] - s / 2 - (10 if n.get("twin") else 0) - d * 0.7
            bottom = n["y"] + s / 2 + (10 if n.get("twin") else 0)
        cx = n["x"]
        text(cx - 60, top - 18, 120, 14, shape, 10, TXT, bold=True)
        text(cx - 70, bottom + 3, 140, 13 * len(names), "<br>".join(names), 10.5, TXT)
        text(cx - 60, bottom + 4 + 13 * len(names), 120, 13, f"{w:,} w", 9.5, MUTED, mono=True)

    # stage brackets and the legend line
    for name, st, w, x1, x2, y in (("Guesser", "g", P["init"], 14, 1090, 298), ("Fixer", "f", 0, 8, 140, 684),
                                   ("Reader", "r", P["total"] - P["init"], 170, 1090, 684)):
        _, stroke, dark = COL[st]
        vertex(x1, y - 8, x2 - x1, 8, f"shape=partialRectangle;html=1;top=0;left=1;right=1;bottom=1;fillColor=none;strokeColor={stroke};strokeWidth=1.5;")
        text((x1 + x2) / 2 - 110, y + 3, 220, 15, f"{name} · {w:,} weights", 10.5, dark, bold=True)
    text(8, 712, 1130, 16, "Blue: Guesser (trained first, then frozen) · orange: Fixer, phase retrieval with no weights · green: Reader. "
         f"w = trainable weights; total {P['total']:,}. Pictures: one validation example. Slab size follows the map size; depth grows with the channels.",
         9, MUTED, italic=True, align="left")

    xml = ('<mxfile host="app.diagrams.net"><diagram id="D3-B2" name="D3 B2 architecture">'
           '<mxGraphModel dx="1200" dy="760" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
           'pageScale="1" pageWidth="1160" pageHeight="740" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
           + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
    OUT.write_text(xml)
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
