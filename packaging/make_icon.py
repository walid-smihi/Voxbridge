"""Dessine l'icône : une onde sonore en arche, du cyan de l'anglais à l'ambre du français.

Nécessite Pillow.
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
ENGLISH, FRENCH = (124, 207, 230), (255, 194, 102)
assets = Path(__file__).parent.parent / "voxbridge" / "assets"

image = Image.new("RGBA", (SIZE, SIZE))
draw = ImageDraw.Draw(image)
draw.rounded_rectangle((0, 0, SIZE - 1, SIZE - 1), 230, fill="#1A2140")
bars = 7
for i in range(bars):
    t = i / (bars - 1)
    color = tuple(round(a + (b - a) * t) for a, b in zip(ENGLISH, FRENCH, strict=True))
    x = 182 + i * 110
    top = 760 - 470 * (0.25 + 0.75 * math.sin(math.pi * (i + 0.5) / bars))
    draw.rounded_rectangle((x - 34, top, x + 34, 760), 34, fill=color)

assets.mkdir(exist_ok=True)
image.resize((256, 256), Image.Resampling.LANCZOS).save(assets / "icon.png")
image.save(assets / "icon.ico", sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
