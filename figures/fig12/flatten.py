import sys
from PIL import Image
for f in sys.argv[1:]:
    im = Image.open(f).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    bg.convert("RGB").save(f.replace(".png", "_flat.png"))
