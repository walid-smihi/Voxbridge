"""Dessine l'icône : des barres de son qui forment l'arche d'un pont. Nécessite Pillow."""

import math
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
assets = Path(__file__).parent.parent / "voxbridge" / "assets"

image = Image.new("RGBA", (SIZE, SIZE))
draw = ImageDraw.Draw(image)
draw.rounded_rectangle((0, 0, SIZE - 1, SIZE - 1), 220, fill="#18313B")
for i in range(7):
    x = 152 + i * 120
    top = 700 - 400 * math.sin(math.pi * (i + 0.6) / 7.2)
    color = "#F5B65B" if i % 2 == 0 else "#F4EFE4"
    draw.rounded_rectangle((x - 32, top, x + 32, 700), 32, fill=color)
draw.rounded_rectangle((120, 752, SIZE - 120, 808), 28, fill="#F4EFE4")

assets.mkdir(exist_ok=True)
image.resize((256, 256), Image.Resampling.LANCZOS).save(assets / "icon.png")
image.save(assets / "icon.ico", sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
