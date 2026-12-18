"""Draw numbered callouts onto the README screenshots.

    uv run python scripts/annotate_readme.py

Reads assets/readme/*-clean.png and writes the annotated figures the README uses.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "readme"
FONT = Path(r"C:\Windows\Fonts\segoeui.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\segoeuib.ttf")
FONT_SERIF = Path(r"C:\Windows\Fonts\georgia.ttf")

BG = (12, 12, 12)
PANEL = (18, 18, 18)
INK = (242, 242, 242)
MUTED = (168, 168, 168)
GOLD = (224, 184, 110)
LINE = (90, 74, 42)
PIN = (224, 184, 110)
PIN_INK = (20, 16, 10)

# Screenshot coordinates are CSS pixels on the 1440x900 capture.
FIGURES = {
    "opening": {
        "title": "Before any experiment",
        "pins": [
            (1, (318, 492), (318, 492)),
            (2, (430, 348), (486, 368)),
            (3, (700, 200), (760, 360)),
            (4, (1288, 166), (1220, 166)),
            (5, (1300, 340), (1088, 318)),
        ],
        "notes": [
            ("1", "The graph is what the agent believes. At the start it has no arrows, because no experiment has spoken yet."),
            ("2", "Gold marks g0 and g1. They push against each other, so the cell sits in one of two stable states."),
            ("3", "The circle is the real cell. Particles follow the hidden links. The agent never sees this picture."),
            ("4", "The budget is 20 credits. A measurement costs 1, a knockout or overexpression costs 2, and the final treatment costs 3."),
            ("5", "Disease means g0 is high and g1 is low. The healthy state is the reverse, and it has to survive after the treatment is released."),
        ],
    },
    "knockout": {
        "title": "A knockout that does not cure",
        "pins": [
            (1, (154, 640), (184, 664)),
            (2, (318, 492), (500, 490)),
            (3, (700, 200), (760, 360)),
            (4, (1288, 166), (1220, 166)),
            (5, (1300, 470), (1240, 430)),
        ],
        "notes": [
            ("1", "The pale ring is a knockout: g8 is forced to 0 for this one experiment. The next experiment starts again from the disease state."),
            ("2", "g8 was high, so the agent asked whether silencing it would pull g0 down. The switch did not move."),
            ("3", "The real cell stays red. A failed probe still teaches the agent which links are unlikely."),
            ("4", "This clamp cost 2 credits. 17 remain."),
            ("5", "The card quotes the agent's reason before the result came back. It is a guess, written down so the step can be checked."),
        ],
    },
    "overexpress": {
        "title": "g2 flips the switch",
        "pins": [
            (1, (348, 214), (404, 282)),
            (2, (250, 520), (210, 430)),
            (3, (700, 200), (760, 360)),
            (4, (1300, 340), (1088, 318)),
            (5, (1288, 166), (1220, 166)),
        ],
        "notes": [
            ("1", "The ring on g2 is overexpression: g2 is forced high, near 4, for this experiment only."),
            ("2", "Blue arrows are links the agent currently thinks activate. Orange arrows are links it thinks repress. Fainter lines are less certain."),
            ("3", "While g2 is held high, the real cell turns green. g0 falls and g1 rises."),
            ("4", "The bars are the measured levels: g0 0.17, g1 3.77. That is the healthy order, still only while the clamp is on."),
            ("5", "The agent called g2 a top untested candidate. It did not know the flip in advance. The measurement is what confirmed it."),
        ],
    },
    "held": {
        "title": "Released, and still healthy",
        "pins": [
            (1, (348, 214), (404, 282)),
            (2, (930, 710), (850, 676)),
            (3, (700, 200), (760, 360)),
            (4, (1300, 340), (1088, 318)),
            (5, (1300, 620), (1240, 420)),
        ],
        "notes": [
            ("1", "The treatment is the same lever: overexpress g2. Applying it costs 3 credits."),
            ("2", "The label under the cell says released. The clamp is gone, and the cell is on its own again."),
            ("3", "The cell stays green. A cure that only works while the gene is forced does not count."),
            ("4", "After release the measured levels are g0 0.40 and g1 3.30. The healthy state held."),
            ("5", "The agent applied only after the earlier clamp had already flipped the readout. The simulation on its beliefs was unsure; the real cell decided."),
        ],
    },
    "reveal": {
        "title": "The hidden network, graded",
        "pins": [
            (1, (250, 180), (300, 250)),
            (2, (348, 214), (404, 282)),
            (3, (700, 200), (760, 360)),
            (4, (1320, 230), (1120, 292)),
            (5, (1300, 530), (1200, 490)),
        ],
        "notes": [
            ("1", "Only now does the graph show the hidden network. Green arrows were right, red had the wrong sign, and dashed arrows were missed."),
            ("2", "In this network, g2 represses g0. That is the lever. The agent needed that lever more than a perfect map of every arrow."),
            ("3", "The cell is still in the healthy state after release."),
            ("4", "HELD means the treatment flipped the switch and the cell stayed flipped after the clamp was removed."),
            ("5", "The closing numbers are the released state: g0 0.40, g1 3.30. The budget is spent."),
        ],
    },
}


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def wrap(draw: ImageDraw.ImageDraw, text: str, face: ImageFont.FreeTypeFont, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else current + " " + word
        if draw.textlength(trial, font=face) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_leader(draw: ImageDraw.ImageDraw, pin: tuple[int, int], target: tuple[int, int]) -> None:
    if pin == target:
        return
    draw.line((pin, target), fill=GOLD, width=2)


def draw_pin(draw: ImageDraw.ImageDraw, number: int, xy: tuple[int, int], face: ImageFont.FreeTypeFont) -> None:
    x, y = xy
    r = 14
    draw.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), fill=(12, 12, 12))
    draw.ellipse((x - r, y - r, x + r, y + r), fill=PIN)
    label = str(number)
    box = draw.textbbox((0, 0), label, font=face)
    tw, th = box[2] - box[0], box[3] - box[1]
    draw.text((x - tw / 2, y - th / 2 - 1), label, font=face, fill=PIN_INK)


def annotate(name: str, spec: dict) -> Path:
    shot = Image.open(SRC / f"{name}-clean.png").convert("RGB")
    if shot.size != (1440, 900):
        raise SystemExit(f"{name}-clean.png is {shot.size}, expected 1440x900")

    panel_w = 430
    canvas = Image.new("RGB", (shot.width + panel_w, shot.height), BG)
    canvas.paste(shot, (0, 0))
    draw = ImageDraw.Draw(canvas)

    title_face = font(FONT_SERIF, 26)
    body_face = font(FONT, 16)
    small_face = font(FONT, 13)
    pin_face = font(FONT_BOLD, 15)
    num_face = font(FONT_BOLD, 14)

    x0 = shot.width
    draw.rectangle((x0, 0, canvas.width, canvas.height), fill=PANEL)
    draw.line((x0, 0, x0, canvas.height), fill=(42, 42, 42), width=1)
    draw.text((x0 + 28, 28), "How to read this", font=small_face, fill=GOLD)
    title_lines = wrap(draw, spec["title"], title_face, panel_w - 56)
    title_y = 50
    for line in title_lines:
        draw.text((x0 + 28, title_y), line, font=title_face, fill=INK)
        title_y += 32

    y = title_y + 18
    text_w = panel_w - 78
    for number, text in spec["notes"]:
        draw.ellipse((x0 + 28, y, x0 + 52, y + 24), fill=PIN)
        nb = draw.textbbox((0, 0), number, font=num_face)
        nw, nh = nb[2] - nb[0], nb[3] - nb[1]
        draw.text((x0 + 40 - nw / 2, y + 12 - nh / 2 - 1), number, font=num_face, fill=PIN_INK)
        lines = wrap(draw, text, body_face, text_w)
        ty = y - 1
        for line in lines:
            draw.text((x0 + 62, ty), line, font=body_face, fill=INK)
            ty += 21
        y = ty + 16

    draw.text((x0 + 28, canvas.height - 36), "Numbers match the marks on the screen.", font=small_face, fill=MUTED)

    for number, pin, target in spec["pins"]:
        draw_leader(draw, pin, target)
    for number, pin, _target in spec["pins"]:
        draw_pin(draw, number, pin, pin_face)

    out = SRC / f"{name}.png"
    canvas.save(out, optimize=True)
    return out


def main() -> None:
    for name, spec in FIGURES.items():
        path = annotate(name, spec)
        print(path.name, Image.open(path).size)


if __name__ == "__main__":
    main()
