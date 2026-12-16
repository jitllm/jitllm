#!/usr/bin/env python3
"""Record the sizes PaddleOCR-VL's processor gives pictures over the geometry sweep.

    $JITLLM_HF_PY scripts/paddleocrgeomgold.py

    POVL_SRC  a PaddleOCR-VL checkpoint directory: its code and processor
              config (no weights are read); default
              $JITLLM_MODELS/paddleocrvl/hf/PaddleOCR-VL-1.8

-> testdata/golden/qwenvl/paddleocrvl.geom.json

THE ORACLE FOR engine.TestPaddleOCRVLGeometryMatchesThePublisher and for the
sum testdata/picturegeom.sums records. The publisher's own
image_processing_paddleocr_vl.py (trust_remote_code) is asked, for every width
and height of the sweep engine.sweepSum walks, the grid its processor returns
for a black picture of that size -- or null where it raises -- at
the checkpoint's own bounds ("real") and at the fixture's
(scripts/paddleocrvlgold.py's FIX_MIN and FIX_MAX), as the size in pixels.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refenv  # noqa: E402

OUT = os.path.join(HERE, "..", "testdata", "golden", "qwenvl", "paddleocrvl.geom.json")
SIDES = [1, 2, 3, 13, 14, 15, 27, 28, 29, 31, 32, 33, 55, 56, 64, 100, 223, 224, 225, 300, 333, 336, 447,
         448, 449, 500, 512, 640, 896, 1000, 1023, 1024, 1025, 1280, 1500, 2000, 2048, 3000, 4096]
FIX_MIN, FIX_MAX = 28 * 28 * 4, 28 * 28 * 64


def main():
    from transformers import AutoImageProcessor
    src = refenv.under("POVL_SRC", "paddleocrvl", "hf", "PaddleOCR-VL-1.8")
    pc = json.load(open(os.path.join(src, "preprocessor_config.json")))
    out = {"sides": SIDES}
    for name, lo, hi in (("real", pc["min_pixels"], pc["max_pixels"]), ("fixture", FIX_MIN, FIX_MAX)):
        proc = AutoImageProcessor.from_pretrained(src, trust_remote_code=True, min_pixels=lo, max_pixels=hi)
        rows, refused = [], 0
        for w in SIDES:
            for h in SIDES:
                try:
                    enc = proc(images=[Image.fromarray(np.zeros((h, w, 3), np.uint8))], return_tensors="pt")
                except (ValueError, ZeroDivisionError):
                    rows.append(None)
                    refused += 1
                    continue
                t, gh, gw = [int(v) for v in enc["image_grid_thw"][0]]
                assert t == 1
                rows.append([gw * pc["patch_size"], gh * pc["patch_size"]])
        out[name] = {"min": lo, "max": hi, "sizes": rows}
        print(name, len(rows), "pictures,", refused, "refused")
    json.dump(out, open(OUT, "w"))


if __name__ == "__main__":
    main()
