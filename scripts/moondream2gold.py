"""moondream2's own processor on a picture of its own aspect: the global crop.

vikhyatk/moondream2's image_crops.py (revision 2025-04-14, the GGUF's)
resizes the whole picture to the tower's 378x378 with pyvips, its aspect not
kept, and prepare_crops reads the 8-bit result as (v / 255 - 0.5) / 0.5. The
GGUF's projector takes the global crop alone (its mm.0 reads one tower's
width), so the global crop is the picture the engine prepares.

The engine resamples with Pillow's LANCZOS, not libvips' resize (a lanczos3
reduce down, an affine interpolation up, each at libvips' own sample
centres), so the golden carries Pillow's resize of the same picture too: the
engine is held to Pillow's, and Pillow's distance from the reference's is
the divergence .notes/divergences.md records.

Usage: python moondream2gold.py  (needs pyvips >= 8.18, Pillow and numpy)
  -> testdata/golden/moondream2/global.json: the picture's RGB and size, the
     reference's 378x378 RGB bytes and Pillow's, [y][x][channel].
"""
import base64, json, os, sys

import numpy as np
import pyvips
import PIL
from PIL import Image

SIDE = 378
H, W = 301, 517  # a picture of an aspect of its own, both sides off the square's


def picture():
    y, x = np.mgrid[0:H, 0:W]
    r = (x * 255 // (W - 1)).astype(np.uint8)
    g = (y * 255 // (H - 1)).astype(np.uint8)
    b = np.where(((x // 23) + (y // 17)) % 2 == 0, 230, 25).astype(np.uint8)
    disc = (x - W * 0.6) ** 2 + (y - H * 0.45) ** 2 < (H * 0.3) ** 2
    r[disc], g[disc], b[disc] = 250, 40, 120
    return np.stack([r, g, b], axis=-1)


def main():
    img = picture()
    v = pyvips.Image.new_from_array(img)
    out = v.resize(SIDE / v.width, vscale=SIDE / v.height).numpy()
    assert out.shape == (SIDE, SIDE, 3) and out.dtype == np.uint8, (out.shape, out.dtype)
    pil = np.asarray(Image.fromarray(img).resize((SIDE, SIDE), resample=Image.Resampling.LANCZOS))
    dst = os.path.join(os.path.dirname(__file__), "..", "testdata", "golden", "moondream2", "global.json")
    json.dump({"vips": "%d.%d" % (pyvips.version(0), pyvips.version(1)), "pillow": PIL.__version__,
               "w": W, "h": H, "side": SIDE,
               "rgb": base64.b64encode(img.tobytes()).decode(),
               "global": base64.b64encode(np.ascontiguousarray(out).tobytes()).decode(),
               "pil": base64.b64encode(np.ascontiguousarray(pil).tobytes()).decode()},
              open(dst, "w"))
    print("wrote", dst, file=sys.stderr)


if __name__ == "__main__":
    main()
