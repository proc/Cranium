"""Cranium app icon: a bold 'C' ring around a glowing core, on Apple's icon grid."""
import math, sys
from PIL import Image, ImageDraw, ImageFilter, ImageChops
sys.path.insert(0, ".")
from shapes import squircle_mask

S = 1024
SS = 4                      # supersampling
B = S * SS
INSET = 100                 # Apple grid: 824px body on a 1024 canvas
BODY = S - 2 * INSET

def lerp(a, b, t): return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))

def background():
    # Diagonal indigo → violet, with a soft light from the top-left.
    top, bot = (124, 108, 255), (58, 36, 196)
    bg = Image.new("RGB", (B, B))
    px = bg.load()
    for y in range(0, B, 4):
        for x in range(0, B, 4):
            t = min(1.0, max(0.0, (x * 0.35 + y * 0.65) / B))
            c = lerp(top, bot, t)
            for dy in range(4):
                for dx in range(4):
                    px[x + dx, y + dy] = c
    glow = Image.new("L", (B, B), 0)
    ImageDraw.Draw(glow).ellipse([-B * 0.25, -B * 0.45, B * 0.85, B * 0.45], fill=90)
    glow = glow.filter(ImageFilter.GaussianBlur(B * 0.12))
    bg = Image.composite(Image.new("RGB", (B, B), (190, 180, 255)), bg, glow)
    return bg.convert("RGBA")

def ring_layer(cx, cy, r, width, gap_deg):
    """The 'C': a thick arc open toward the right, with round caps."""
    m = Image.new("L", (B, B), 0)
    d = ImageDraw.Draw(m)
    start, end = gap_deg / 2, 360 - gap_deg / 2
    d.arc([cx - r, cy - r, cx + r, cy + r], start=start, end=end, fill=255, width=width)
    rm = r - width / 2
    for a in (start, end):
        ax, ay = cx + rm * math.cos(math.radians(a)), cy + rm * math.sin(math.radians(a))
        d.ellipse([ax - width / 2, ay - width / 2, ax + width / 2, ay + width / 2], fill=255)
    return m

def glyph():
    cx, cy = B / 2, B / 2
    r = BODY * SS * 0.33
    width = int(BODY * SS * 0.115)
    ring = ring_layer(cx, cy, r, width, gap_deg=78)
    core_r = BODY * SS * 0.085
    core = Image.new("L", (B, B), 0)
    ImageDraw.Draw(core).ellipse([cx - core_r, cy - core_r, cx + core_r, cy + core_r], fill=255)
    # Two fine "synapse" strokes from the core to the C's tips.
    syn = Image.new("L", (B, B), 0)
    sd = ImageDraw.Draw(syn)
    rm = r - width / 2
    for a in (39, -39):
        tx, ty = cx + rm * math.cos(math.radians(a)), cy + rm * math.sin(math.radians(a))
        sd.line([cx, cy, tx, ty], fill=255, width=int(width * 0.24))
    return ring, core, syn

def main(out):
    img = background()
    ring, core, syn = glyph()
    shape = ImageChops.lighter(ImageChops.lighter(ring, core), syn)
    # Soft shadow under the glyph for depth.
    shadow = shape.filter(ImageFilter.GaussianBlur(SS * 14))
    shadow = ImageChops.offset(shadow, 0, SS * 14)
    img = Image.composite(Image.new("RGBA", (B, B), (25, 10, 90, 255)), img, shadow.point(lambda v: v * 0.45))
    # Core glow.
    glow = core.filter(ImageFilter.GaussianBlur(SS * 40))
    img = Image.composite(Image.new("RGBA", (B, B), (255, 255, 255, 255)), img, glow.point(lambda v: v * 0.55))
    # Glyph fill: white fading to a faint lavender at the bottom.
    fill = Image.new("RGBA", (B, B))
    fd = ImageDraw.Draw(fill)
    for y in range(0, B, 8):
        fd.rectangle([0, y, B, y + 8], fill=lerp((255, 255, 255), (226, 220, 255), y / B) + (255,))
    img = Image.composite(fill, img, shape)
    # Clip to the squircle.
    out_img = Image.new("RGBA", (B, B), (0, 0, 0, 0))
    out_img.paste(img, (0, 0), squircle_mask(S, INSET).resize((B, B), Image.LANCZOS))
    out_img.resize((S, S), Image.LANCZOS).save(out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "icon-new.png")
