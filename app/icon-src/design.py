"""Cranium app icon: cranium-logo.svg on a light squircle, on Apple's icon grid."""
import subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, ".")
from shapes import squircle_mask

S = 1024
SS = 4                      # supersampling
B = S * SS
INSET = 100                 # Apple grid: 824px body on a 1024 canvas
BODY = S - 2 * INSET
LOGO = "../../cranium-logo.svg"
LOGO_W = 1.04               # logo width as a fraction of the body

def lerp(a, b, t): return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))

def background():
    # Near-white with a faint lavender toward the bottom-right.
    top, bot = (255, 255, 255), (230, 228, 248)
    bg = Image.new("RGB", (B, B))
    d = ImageDraw.Draw(bg)
    for y in range(0, B, 8):
        d.rectangle([0, y, B, y + 8], fill=lerp(top, bot, y / B))
    return bg.convert("RGBA")

def logo(width):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        subprocess.run(["rsvg-convert", "-w", str(width), LOGO, "-o", f.name], check=True)
        return Image.open(f.name).convert("RGBA")

def main(out):
    img = background()
    mark = logo(int(BODY * SS * LOGO_W))
    x, y = (B - mark.width) // 2, (B - mark.height) // 2
    # Soft drop shadow under the brain.
    shadow = Image.new("L", (B, B), 0)
    shadow.paste(mark.getchannel("A"), (x, y + SS * 10))
    shadow = shadow.filter(ImageFilter.GaussianBlur(SS * 16)).point(lambda v: v * 0.25)
    img = Image.composite(Image.new("RGBA", (B, B), (30, 25, 90, 255)), img, shadow)
    img.alpha_composite(mark, (x, y))
    out_img = Image.new("RGBA", (B, B), (0, 0, 0, 0))
    out_img.paste(img, (0, 0), squircle_mask(S, INSET).resize((B, B), Image.LANCZOS))
    out_img.resize((S, S), Image.LANCZOS).save(out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "icon-new.png")
