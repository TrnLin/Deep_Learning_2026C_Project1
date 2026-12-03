"""Report figure D1 for NeuroHIO B2: the training path and the prediction path, as an editable draw.io file.

Same frame as the CNN's report/figures/D1_pipeline.drawio (two swimlanes, the same box styles), redrawn for B2:
offline phase retrieval feeds four training stages (two teachers, Guesser, Reader, Reader fine-tune), and at
prediction the model runs its own Fixer (phase retrieval layer) on each spectrum. Stage colours match D3
(blue Guesser, orange Fixer, green Reader). Counts: Cell 1 of the reduced notebook and the logged seed-19 re-run.

    python3 export_d1_drawio.py [out.drawio]
"""
import html
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "D1_b2_pipeline.drawio"

BOX = "rounded=1;whiteSpace=wrap;html=1;fontSize=12;arcSize=12;"
GREY, YELLOW, PURPLE = "fillColor=#f5f5f5;strokeColor=#666666;", "fillColor=#fff2cc;strokeColor=#d6b656;", "fillColor=#e1d5e7;strokeColor=#9673a6;"
BLUE, ORANGE, GREEN, RED = ("fillColor=#dae8fc;strokeColor=#6c8ebf;", "fillColor=#ffe6cc;strokeColor=#d79b00;",
                            "fillColor=#d5e8d4;strokeColor=#82b366;", "fillColor=#f8cecc;strokeColor=#b85450;")
EDGE = "edgeStyle=orthogonalEdgeStyle;html=1;rounded=0;endArrow=block;endFill=1;strokeColor=#333333;fontSize=11;labelBackgroundColor=#ffffff;"

cells = []


def v(cid, x, y, w, h, value, style, parent="1"):
    cells.append(f'<mxCell id="{cid}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="{parent}">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def e(cid, src, dst, style="", label="", pts=()):
    way = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
    cells.append(f'<mxCell id="{cid}" value="{html.escape(label, quote=True)}" style="{EDGE}{style}" edge="1" parent="1" '
                 f'source="{src}" target="{dst}"><mxGeometry relative="1" as="geometry">'
                 + (f'<Array as="points">{way}</Array>' if pts else "") + "</mxGeometry></mxCell>")


LANE = ("swimlane;horizontal=0;startSize=30;fillColor=#f5f5f5;swimlaneFillColor=#ffffff;strokeColor=#666666;"
        "fontStyle=1;fontSize=13;html=1;")
v("laneTrain", 20, 20, 800, 480, "Training path (Cell 1, about 27 min on one GPU)", LANE)
v("lanePredict", 20, 520, 800, 160, "Prediction path", LANE)

# ---- training: data preparation (as for every model of the project)
v("val", 250, 40, 170, 60, "<b>Validation 4,500</b><br>never filtered; model selection", BOX + YELLOW)
v("hold", 440, 40, 170, 60, "<b>Hold-out test 4,500</b><br>scored once, at the end", BOX + YELLOW)
v("data", 60, 150, 170, 70, "<b>student_dataset.npz</b><br>30,000 labelled images", BOX + GREY)
v("split", 250, 150, 170, 70, "<b>Stratified split</b><br>70 / 15 / 15, seed 19", BOX + GREY)
v("junk", 440, 150, 170, 70, "<b>Junk detector</b><br>fitted on train only<br>2,215 flagged, 18,785 kept", BOX + GREY)
v("phase", 630, 150, 170, 70, "<b>Phase retrieval</b><br>offline, once, no labels<br>one digit per image", BOX + GREY)

# ---- training: the four stages
v("epochGroup", 40, 258, 430, 222,
  "Each epoch, digits are redrawn (rotate, slant, resize, stretch, bend) and turned back into spectra; 20% stay as they are",
  "rounded=1;arcSize=4;dashed=1;fillColor=none;strokeColor=#6c8ebf;verticalAlign=bottom;align=left;spacingLeft=8;"
  "spacingBottom=4;whiteSpace=wrap;html=1;fontSize=10.5;fontStyle=2;fontColor=#4d6e99;")
v("teach", 60, 270, 165, 80, "<b>1 · Two teacher CNNs</b><br>classify the digit itself<br>160 epochs each; not saved", BOX + RED)
v("guess", 60, 362, 165, 80, "<b>2 · Guesser</b><br>spectrum → drawing s0 and M<br>100 epochs, then frozen", BOX + BLUE)
v("read", 295, 305, 160, 102, "<b>3 · Reader</b><br>100 epochs on redrawn<br>digits (75%) and real<br>Fixer rebuilds (25%)", BOX + GREEN)
v("fine", 487, 305, 133, 102, "<b>4 · Fine-tune</b><br>Reader only, 12<br>epochs on real Fixer<br>rebuilds", BOX + GREEN)
v("keras", 635, 305, 170, 102, "<b>s4043097_project1_<br>model.keras</b><br>Guesser + Fixer + Reader<br>159,309 trainable parameters", BOX + PURPLE)

# ---- prediction: one Keras model, three parts
v("pframe", 196, 545, 448, 92, "one Keras model · predict_fn, batch 1,024",
  "rounded=1;arcSize=6;dashed=1;fillColor=none;strokeColor=#9673a6;verticalAlign=bottom;align=center;spacingBottom=2;"
  "html=1;fontSize=10.5;fontStyle=2;fontColor=#7a5a8c;")
v("pimg", 55, 552, 128, 62, "<b>Spectrum</b><br>(N, 32, 32), float32<br>in [0, 1]", BOX + GREY + "fontSize=11.5;")
v("pg", 206, 552, 132, 62, "<b>Guesser</b><br>first drawing s0<br>and brightness M̂", BOX + BLUE + "fontSize=11.5;")
v("pf", 354, 552, 132, 62, "<b>Fixer</b><br>HIO + ER, 1,290 steps<br>0 weights", BOX + ORANGE + "fontSize=11.5;")
v("pr", 502, 552, 132, 62, "<b>Reader</b><br>drawing + spectrum<br>→ 9 probabilities", BOX + GREEN + "fontSize=11.5;")
v("pl", 657, 552, 145, 62, "<b>Letter</b><br>argmax: a, b, c, d,<br>e, f, g, h or k", BOX + GREY + "fontSize=11.5;")
v("pnote", 55, 645, 750, 28,
  "No junk filter and no offline phase retrieval at prediction: the model rebuilds each digit itself, from the spectrum alone.",
  "text;html=1;align=left;verticalAlign=middle;fontStyle=2;fontSize=11.5;fontColor=#555555;whiteSpace=wrap;")

# ---- edges
e("e1", "data", "split")
e("e2", "split", "junk", label="train 21,000")
e("e3", "split", "val", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
e("e4", "split", "hold", "exitX=0.75;exitY=0;entryX=0.5;entryY=1;", pts=[(377.5, 125), (525, 125)])
e("e5", "junk", "phase")
e("e6", "phase", "epochGroup", "exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
  "recovered digits: 20,988 fit their spectrum (Guesser); 18,653 non-junk and not thin (teachers, Reader)",
  pts=[(715, 240), (255, 240)])
e("e7", "teach", "read", "exitX=1;exitY=0.5;entryX=0;entryY=0.3;", "soft labels<br>(45%)")
e("e8", "guess", "read", "exitX=1;exitY=0.5;entryX=0;entryY=0.75;", "+ Fixer")
e("e9", "read", "fine")
e("e10", "fine", "keras")
e("e11", "keras", "pframe", "exitX=0.5;exitY=1;entryX=0.85;entryY=0;dashed=1;strokeColor=#9673a6;fontColor=#7a5a8c;",
  "loaded in Cell 2", pts=[(720, 510), (577, 510)])
e("e12", "pimg", "pg")
e("e13", "pg", "pf")
e("e14", "pf", "pr")
e("e15", "pr", "pl")

xml = ('<mxfile host="app.diagrams.net"><diagram id="D1-B2" name="D1 B2 pipeline">'
       '<mxGraphModel dx="1000" dy="720" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
       'pageScale="1" pageWidth="840" pageHeight="700" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
OUT.write_text(xml)
print(f"wrote {OUT} ({len(cells)} cells)")
