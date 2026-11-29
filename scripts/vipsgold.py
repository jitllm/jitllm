#!/usr/bin/env python3
# vipsgold.py OUT: pyvips' resize(ow / w, vscale = oh / h) (libvips' defaults,
# lanczos3, gap 2) of oracle.PILPattern pictures over a sweep of sizes, each
# output's size and sha256 -- the golden oracle.VipsResize is held to. Where
# libvips' sink cuts its regions other than the engine's rule steps a
# reduce's sample position (composer.VipsRowBand), a row takes a neighbouring
# phase: for those cases the rule's own sha256 (this file's model of it,
# which oracle.VipsResize is) and its distance from libvips' bytes.
import hashlib, json, math, sys

import numpy as np
import pyvips

TS, IS = 64, 4096


def pattern(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    return np.stack([(7 * x + 13 * y) % 256, (3 * x * y + 5) % 256, (11 * (x + 2 * y)) % 256], -1).astype(np.uint8)


def lanczos3(x):
    if x == 0:
        return 1.0
    if -3 <= x <= 3:
        px = x * math.pi
        p3 = (x / 3) * math.pi
        return (math.sin(px) / px) * (math.sin(p3) / p3)
    return 0.0


def mask(n, shrink, t):
    half = t + n / 2.0 - 1
    c = [lanczos3((i - half) / shrink) for i in range(n)]
    s = 0.0
    for v in c:
        s += v
    return [int(v / s * IS) for v in c]


def box(a, n):
    H, W, C = a.shape
    ow = -(-W // n)
    pad = np.pad(a.astype(np.int64), ((0, 0), (0, ow * n - W), (0, 0)), mode="edge")
    m = (1 << 32) // (256 * n)
    return (((pad.reshape(H, ow, n, C).sum(axis=2) + n // 2) * m) >> 24).astype(np.uint8)


def reduce(a, shrink, band):
    H, W, C = a.shape
    width = int(W / shrink + 0.5)
    extra = width * shrink - W
    ish = max(1, int(math.floor(W / width / 2.0)))
    if ish > 1:
        a = box(a, ish)
        shrink /= ish
        extra /= ish
        H, W, C = a.shape
    if shrink == 1.0:
        return a
    n = 2 * int(np.rint(3 * shrink)) + 1
    hoff = (1 + extra) / 2.0 - 1
    tabs = [mask(n, shrink, t / TS) for t in range(TS + 1)]
    pad = math.ceil(n / 2.0) - 1
    src = a.astype(np.int64)
    out = np.zeros((H, width, C), np.int64)
    band = band or width
    X = 0.0
    for x in range(width):
        X = (x + 0.5) * shrink - 0.5 - hoff if x % band == 0 else X + shrink
        ix, tx = int(X), ((int(X * TS * 2) & (TS * 2 - 1)) + 1) >> 1
        acc = np.zeros((H, C), np.int64)
        for i, k in enumerate(tabs[tx]):
            acc += k * src[:, min(max(ix + i - pad, 0), W - 1), :]
        out[:, x, :] = np.clip((acc + 2048) >> 12, 0, 255)
    return out.astype(np.uint8)


def catmull(x):
    cr1 = 1. - x
    cr2 = -.5 * x
    cr3 = cr1 * cr2
    cone, cfou = cr1 * cr3, x * cr3
    cr4 = cfou - cone
    return [int(v * IS) for v in (cone, cr1 - cone + cr4, x - cfou - cr4, cfou)]


def affine(a, hs, vs):
    H, W, C = a.shape
    oh, ow = int(vs * H + 0.5), int(hs * W + 0.5)
    src = a.astype(np.int64)
    cat = [catmull(t / TS) for t in range(TS + 1)]

    def taps(o, s, n):
        e = o / s - 0.5 + 8
        return [min(max(int(e) - 9 + j, 0), n - 1) for j in range(4)], cat[((int(e * TS * 2) & (TS * 2 - 1)) + 1) >> 1]

    hsum = np.zeros((H, ow, C), np.int64)
    for x in range(ow):
        rx, wx = taps(x, hs, W)
        hsum[:, x, :] = (sum(wx[i] * src[:, rx[i], :] for i in range(4)) + 2048) >> 12
    out = np.zeros((oh, ow, C), np.int64)
    for y in range(oh):
        ry, wy = taps(y, vs, H)
        out[y] = np.clip((sum(wy[j] * hsum[ry[j]] for j in range(4)) + 2048) >> 12, 0, 255)
    return out.astype(np.uint8)


def model(img, ow, oh):
    H, W = img.shape[:2]
    hs, vs = max(ow / W, 1 / W), max(oh / H, 1 / H)
    if vs < 1:
        img = reduce(img.transpose(1, 0, 2).copy(), 1 / vs, 128).transpose(1, 0, 2)
    if hs < 1:
        img = reduce(img, 1 / hs, 0)
    if hs > 1 or vs > 1:
        img = affine(img, max(hs, 1.0), max(vs, 1.0))
    return np.ascontiguousarray(img)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest()


sources = [(517, 301), (600, 500), (250, 700), (300, 200), (378, 378), (700, 260), (1600, 2000), (1513, 3100),
           (4000, 900), (1511, 1512), (2300, 300), (50, 60), (377, 379), (9, 4000), (1, 1), (2, 3), (3000, 3000), (64, 48)]
sources += [(517, h) for h in range(300, 820, 7)] + [(w, 290) for w in range(100, 1700, 37)] + [(6, h) for h in range(500, 4000, 53)]
targets = [(378, 378), (224, 224), (97, 61)]
cases, parted = [], 0
for w, h in sources:
    img = pattern(w, h)
    for ow, oh in targets:
        out = pyvips.Image.new_from_array(img).resize(ow / w, vscale=oh / h).numpy()
        out = out.reshape(out.shape[0], out.shape[1], -1)
        c = {"w": w, "h": h, "ow": ow, "oh": oh, "out_w": int(out.shape[1]), "out_h": int(out.shape[0]), "sha256": sha(out)}
        got = model(img, ow, oh)
        if got.shape != out.shape:
            raise SystemExit(f"{w}x{h} to {ow}x{oh}: the model writes {got.shape}, libvips {out.shape}")
        if sha(got) != c["sha256"]:
            d = np.abs(got.astype(int) - out.astype(int))
            c.update({"rule_sha256": sha(got), "rule_worst": int(d.max()), "rule_rows": int((d.max(axis=(1, 2)) > 0).sum())})
            parted += 1
        cases.append(c)
json.dump({"libvips": pyvips.version(0) * 10000 + pyvips.version(1) * 100 + pyvips.version(2), "cases": cases},
          open(sys.argv[1], "w"), indent=0)
print(len(cases), "cases,", parted, "where libvips' regions move a row's phase")
