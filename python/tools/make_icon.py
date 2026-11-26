"""Generate the GammaRay Studio application icon (PNG + multi-size Windows ICO).

Motif: a ternary-coloured (K = red, eTh = green, eU = blue) radiometric map with survey lines and a gamma-ray
spectrum peak.

    .venv\\Scripts\\python.exe python\\tools\\make_icon.py
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gui", "resources")
S = 1024


def field(size, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    chans = []
    for c in range(3):
        f = np.zeros((size, size))
        for _ in range(5):
            cx, cy = rng.random(2)
            sx, sy = 0.12 + 0.25 * rng.random(2)
            f += rng.random() * np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
        f = (f - f.min()) / (f.max() - f.min())
        chans.append(f)
    rgb = np.stack(chans, -1)
    rgb = 0.15 + 0.85 * rgb ** 0.8
    return (rgb * 255).astype(np.uint8)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    img = Image.fromarray(field(S), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    for i in range(1, 10):                                     # survey lines
        x = i * S / 10
        d.line([(x - 40, 0), (x + 40, S)], fill=(255, 255, 255, 90), width=6)
    # gamma spectrum (white curve with peaks)
    xs = np.linspace(0.08, 0.92, 400)
    ys = 0.78 - 0.25 * np.exp(-((xs - 0.30) / 0.02) ** 2) - 0.45 * np.exp(-((xs - 0.55) / 0.018) ** 2) \
        - 0.32 * np.exp(-((xs - 0.78) / 0.02) ** 2) - 0.10 * np.exp(-xs * 3)
    pts = [(float(a * S), float(b * S)) for a, b in zip(xs, ys)]
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).line(pts, fill=(0, 0, 0, 200), width=46)
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(10)))
    ImageDraw.Draw(img).line(pts, fill=(255, 255, 255, 255), width=26)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=190, fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    out.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT_DIR, "app.png"))
    out.save(os.path.join(OUT_DIR, "app.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128),
                                                     (256, 256)])
    print("icon written to", OUT_DIR)


if __name__ == "__main__":
    main()
