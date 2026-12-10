#!/usr/bin/env python3
"""Record the publisher's answer for the real PaddleOCR-VL on a real picture.

    $PADDLE_PY scripts/paddleocrvlreal.py [hf dir] [image]

-> testdata/golden/qwenvl/real-PaddleOCR-VL-1.8.json

PADDLE_PY is a venv with torch and transformers 4.55.4 (scripts/
paddleocrvlgold.py says why). The hf dir defaults to $POVL_SRC, else
$JITLLM_MODELS/paddleocrvl/hf/PaddleOCR-VL-1.8 (PaddlePaddle/PaddleOCR-VL-1.8),
run through its own code (trust_remote_code) on the CPU in float32; the GGUF
pair the engine is compared on is the publisher's own
(PaddlePaddle/PaddleOCR-VL-1.8-GGUF), BF16 weights over the same tensors.

The prompt is the checkpoint's chat template around engine/testdata/
ocr-invoice.png and the "OCR:" task, the pixels the publisher's processor's;
the continuation is the model's own greedy answer, which the engine is then
teacher-forced through. The golden carries the tokens around the picture's
rows, the projector's rows for it, every row's (t, h, w) position, the logits
at the prompt's last row and after each continuation token, and preps: three
pieces of the picture the processor resizes under bounds that take each
branch of its smart_resize -- down past the ceiling, up past the floor, and
rounded half to even inside both -- with the samples it hands the tower.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwenvlgold as q  # noqa: E402  (b64)
import refenv  # noqa: E402  (where things are: environment variables only)

OUT = os.path.join(HERE, "..", "testdata", "golden", "qwenvl")
NAME = "PaddleOCR-VL-1.8"
NLOGIT = 512
NCONT = 48
# (crop box, min_pixels, max_pixels): down, up, and rounded (70/28 = 2.5 to 2).
PREPS = [((0, 0, 360, 196), 28 * 28 * 4, 28 * 28 * 8),
         ((10, 40, 130, 110), 28 * 28 * 12, 28 * 28 * 16),
         ((10, 40, 130, 110), 28 * 28 * 4, 28 * 28 * 16)]


def unpatch(pv, gh, gw, patch):
    return pv.reshape(gh, gw, 3, patch, patch).permute(0, 3, 1, 4, 2).reshape(gh * patch, gw * patch, 3)


def main(hfdir, image):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoProcessor
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    m = AutoModelForCausalLM.from_pretrained(hfdir, trust_remote_code=True, torch_dtype=torch.float32,
                                             attn_implementation="eager").eval()
    proc = AutoProcessor.from_pretrained(hfdir, trust_remote_code=True)
    pic = Image.open(image).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
    text = proc.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inp = proc(text=[text], images=[pic], return_tensors="pt")
    prompt = inp["input_ids"][0].tolist()
    pv, thw = inp["pixel_values"], inp["image_grid_thw"]
    _, gh, gw = [int(v) for v in thw[0]]
    img_id = m.config.image_token_id
    first = prompt.index(img_id)
    last = len(prompt) - 1 - prompt[::-1].index(img_id)
    pre, post = prompt[:first], prompt[last + 1:]
    got = []
    hook = m.mlp_AR.register_forward_hook(lambda mod, i, out: got.append(torch.cat(list(out), 0)))
    eos = m.generation_config.eos_token_id
    ids, cont = list(prompt), []
    with torch.no_grad():
        # The greedy continuation, one token at a time over the whole sequence:
        # no cache, so every position is the model from scratch.
        for _ in range(NCONT):
            out = m(input_ids=torch.tensor([ids]), pixel_values=pv, image_grid_thw=thw, use_cache=False)
            nxt = int(out.logits[0, -1].argmax())
            cont.append(nxt)
            ids.append(nxt)
            if nxt == eos:
                break
        pos, _ = m.get_rope_index(torch.tensor([ids]), image_grid_thw=thw)
    hook.remove()
    feats = got[0]
    if feats.shape[0] != last - first + 1:
        sys.exit(f"the projector emits {feats.shape[0]} rows and the prompt holds {last - first + 1}")
    lg = out.logits[0]
    rows = [{"argmax": int(r.argmax()), "max": float(r.max()),
             "head": [round(float(x), 6) for x in r[:NLOGIT]]} for r in lg[len(prompt) - 1:]]
    rgb = np.asarray(pic)
    g = {
        "dtype": "float32",
        "pre": pre, "post": post, "cont": cont,
        "reply": proc.tokenizer.decode(cont),
        "image": {"h": rgb.shape[0], "w": rgb.shape[1], "rgb": q.b64(rgb), "grid": [1, gh // 2, gw // 2],
                  "embd": [round(float(x), 6) for x in feats.reshape(-1)]},
        "pos": pos[:, 0, :].T.tolist(),
        "logits": rows[:len(cont)],
        "preps": [],
    }
    for box, lo, hi in PREPS:
        piece = np.asarray(pic.crop(box))
        ip = AutoImageProcessor.from_pretrained(hfdir, trust_remote_code=True, min_pixels=lo, max_pixels=hi)
        enc = ip(images=[Image.fromarray(piece)], return_tensors="pt")
        _, ph, pw = [int(v) for v in enc["image_grid_thw"][0]]
        g["preps"].append({"h": piece.shape[0], "w": piece.shape[1], "min": lo, "max": hi, "rgb": q.b64(piece),
                           "out_h": ph * 14, "out_w": pw * 14,
                           "px": [round(float(x), 5) for x in unpatch(enc["pixel_values"], ph, pw, 14).reshape(-1)]})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "real-" + NAME + ".json"), "w") as f:
        json.dump(g, f)
    print(f"{NAME}: prompt {len(prompt)} rows, image {gh // 2}x{gw // 2} merged: {g['reply']!r}; preps " +
          ", ".join(f"{p['w']}x{p['h']}->{p['out_w']}x{p['out_h']}" for p in g["preps"]))


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else refenv.under("POVL_SRC", "paddleocrvl", "hf", "PaddleOCR-VL-1.8")
    img = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "engine", "testdata", "ocr-invoice.png")
    main(src, img)
