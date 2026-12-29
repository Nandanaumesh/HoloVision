import hashlib
from PIL import ImageDraw, ImageFont

PALETTE = ["#d4b483", "#5fd1c4", "#ff7a90", "#8ab4ff", "#c79bff", "#ffd36e", "#7ee787", "#ff9f6e", "#6ee7f9", "#f0a6ca"]


def class_color(name: str) -> str:
    """Stable colour per class name."""
    return PALETTE[int(hashlib.md5(name.encode()).hexdigest(), 16) % len(PALETTE)]


def _font(size):
    for f in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(image, results):
    """Editorial-style boxes: hairline outline, corner brackets, label pill."""
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image, "RGBA")
    s = max(image.size)
    lw = max(2, s // 450)
    font = _font(max(12, s // 55))

    for r in results:
        x1, y1, x2, y2 = r["bbox"]
        col = class_color(r["class"])
        draw.rectangle([x1, y1, x2, y2], outline=col + "70", width=1)
        c = max(8, min(x2 - x1, y2 - y1) // 4)
        for px, py, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            draw.line([(px, py), (px + dx * c, py)], fill=col, width=lw + 1)
            draw.line([(px, py), (px, py + dy * c)], fill=col, width=lw + 1)

        label = f"{r['class']}  {r['confidence']:.0%}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ly = max(0, y1 - th - 12)
        draw.rounded_rectangle([x1, ly, x1 + tw + 14, ly + th + 10], radius=6, fill=(7, 9, 13, 215), outline=col)
        draw.text((x1 + 7, ly + 3), label, fill=col, font=font)
    return image
