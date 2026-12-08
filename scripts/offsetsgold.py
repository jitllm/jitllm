#!/usr/bin/env python3
"""Golden token offsets from the tokenizers library, for tok's EncodeOffsets gate.

Usage: offsetsgold.py <dir holding tokenizer.json> <out.json>

Each text is encoded with the template's specials, and every token's offsets
are recorded as the library returns them (characters) and as UTF-8 bytes.
"""
import json
import sys

from tokenizers import Tokenizer

PII = "My name is José García and I live at 42 Rue de l'Église, Paris. "

TEXTS = [
    PII.strip(),
    "Call me at +1 (415) 555-0132 or email jane.doe+pii@example.co.uk tomorrow.",
    "Visit https://www.example.com/path?q=1&x=Ünïcödé#frag now.",
    "北京市朝阳区 王小明 的电话是 13800138000。",
    "I love pizza 🍕🍕 and 👩‍👩‍👧 emojis!",
    "José García lives in Montréal.",
    "multiple    spaces\tand\ttabs\n\nnewlines   end  ",
    "  leading spaces",
    "Ångström Ω K degrees",
    "İstanbul ǅ ß straße ﬁne",
    "SSN 123-45-6789, card 4111 1111 1111 1111, IBAN DE89370400440532013000.",
    "control\u0000char zero​width soft­hyphen",
    "e-mail: a_b.c@d-e.org; phone: (555)555-5555; url: http://x.y/z_~%20",
    "Ça coûte 12,50 € — naïve café résumé.",
    "Hello world　wide",
    "a" * 120 + " end",
    "snow ☃ bolt ⚡ rare \U0002b820 \U0002b920",
    PII * 12,
]


def main():
    src, out = sys.argv[1], sys.argv[2]
    tk = Tokenizer.from_file(src + "/tokenizer.json")
    tk.no_padding()
    tk.no_truncation()
    rows = []
    for text in TEXTS:
        enc = tk.encode(text, add_special_tokens=True)
        pre = [0]
        for ch in text:
            pre.append(pre[-1] + len(ch.encode("utf-8")))
        rows.append({
            "text": text,
            "ids": enc.ids,
            "special": enc.special_tokens_mask,
            "offsets_char": [list(o) for o in enc.offsets],
            "offsets": [[pre[s], pre[e]] for s, e in enc.offsets],
        })
    with open(out, "w") as f:
        json.dump({"dir": src.rstrip("/").split("/")[-1], "texts": rows}, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
