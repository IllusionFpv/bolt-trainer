# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""Draws the icon of bolt-gui, a knob with a lightning: python make_icon.py [PREVIEW.png] -> bolt.ico (needs Pillow)"""

import io
import math
import struct
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
BLUE, ORANGE = (86, 160, 240, 255), (245, 165, 60, 255)
BACK, TRACK, DIAL, EDGE = (22, 24, 31, 255), (62, 69, 87, 255), (40, 45, 58, 255), (54, 61, 78, 255)
LIGHTNING = [(0.58, 0.08), (0.24, 0.56), (0.47, 0.56), (0.40, 0.92), (0.77, 0.40), (0.53, 0.40)]


def draw(small: bool) -> Image.Image:
    """small: up to 32 pixels, with a thicker arc, a larger lightning and no dial."""
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    margin = 0 if small else 32
    pen.rounded_rectangle((margin, margin, SIZE - margin, SIZE - margin), 200 if small else 215, fill=BACK)
    radius, width = (440, 130) if small else (408, 78)
    middle = radius - width / 2

    def arc(start: float, end: float, color: tuple) -> None:
        box = (512 - radius, 512 - radius, 512 + radius, 512 + radius)
        pen.arc(box, start, end, fill=color, width=width)
        for angle in (start, end):    # round ends
            x, y = 512 + middle * math.cos(math.radians(angle)), 512 + middle * math.sin(math.radians(angle))
            pen.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=color)

    arc(135, 405, TRACK)
    arc(135, 335, BLUE)
    if not small:
        pen.ellipse((226, 226, 798, 798), fill=EDGE)
        pen.ellipse((240, 240, 784, 784), fill=DIAL)
    scale = 700 if small else 575
    pen.polygon([(512 + (x - 0.505) * scale, 512 + (y - 0.5) * scale) for x, y in LIGHTNING], fill=ORANGE)
    return image


def main() -> None:
    drawings = {size: draw(size <= 32).resize((size, size), Image.Resampling.LANCZOS) for size in (16, 20, 24, 32, 40, 48, 64, 128, 256)}
    pictures = []
    for image in drawings.values():
        out = io.BytesIO()
        image.save(out, "PNG")
        pictures.append(out.getvalue())
    at = 6 + 16 * len(pictures)
    table = struct.pack("<HHH", 0, 1, len(pictures))
    for size, data in zip(drawings, pictures):
        table += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), at)
        at += len(data)
    (Path(__file__).resolve().parent / "bolt.ico").write_bytes(table + b"".join(pictures))

    if len(sys.argv) > 1:
        sheet = Image.new("RGB", (760, 300), (245, 245, 247))
        sheet.paste((30, 32, 38), (380, 0, 760, 300))
        for left in (0, 380):
            x = left + 12
            for size in (256, 48, 32, 16):
                sheet.paste(drawings[size], (x, 22) if size == 256 else (left + 300, {48: 30, 32: 110, 16: 170}[size]), drawings[size])
        sheet.save(sys.argv[1])


if __name__ == "__main__":
    main()
