# Moderator web spot-check set (moderator-spot-check.md): the golden's three images (synthetic pattern at each golden size, the SFW beach fixture,
# the public-domain painting) and 14 variants of the two photos (sizes, crops, flips, rotations), as raw RGB.
import sys, numpy as np
from PIL import Image, ImageOps
beach, courbet, out = sys.argv[1:4]
items = []
def syn(w, h):
    y, x = np.mgrid[0:h, 0:w]
    return Image.fromarray(np.stack([((x*7+y*13)^(x*y))&255, (x*3+y*5)&255, ((x^y)*11)&255], -1).astype(np.uint8))
for w, h in [(64,48),(200,150),(300,640),(384,384),(517,389),(1203,901)]: items.append((f"syn{w}x{h}", syn(w, h)))
b = Image.open(beach).convert("RGB"); c = ImageOps.exif_transpose(Image.open(courbet)).convert("RGB")
items += [("beach", b), ("courbet", c)]
for name, im in [("beach", b), ("courbet", c)]:
    W_, H_ = im.size
    items += [(f"{name}-half", im.resize((W_//2, H_//2), Image.BILINEAR)),
              (f"{name}-x2", im.resize((W_*2, H_*2), Image.BILINEAR)),
              (f"{name}-flip", ImageOps.mirror(im)),
              (f"{name}-rot90", im.rotate(90, expand=True)),
              (f"{name}-cropL", im.crop((0, 0, W_*2//3, H_))),
              (f"{name}-cropC", im.crop((W_//4, H_//4, W_*3//4, H_*3//4))),
              (f"{name}-tall", im.resize((W_//2, H_*3//2), Image.BILINEAR))]
for n, im in items:
    open(f"{out}/{n}.rgb", "wb").write(np.asarray(im, dtype=np.uint8).tobytes())
    print(n, im.size[0], im.size[1])
