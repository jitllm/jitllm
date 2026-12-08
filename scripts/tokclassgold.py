#!/usr/bin/env python3
"""Token-classification fixtures and goldens, from transformers' own classes.
-> $JITLLM_MODELS/synth-{bert,modernbert}-tokclass/ and
   testdata/golden/tokclass/<name>.json

  $JITLLM_HF_PY scripts/tokclassgold.py fixtures
  $JITLLM_HF_PY scripts/tokclassgold.py gold [name ...]

fixtures: BertForTokenClassification and ModernBertForTokenClassification at a
few megabytes, every parameter drawn at random (norm weights around 1, biases
signed, the classifier wide enough that the argmax moves between rows), saved
in the Hugging Face layout with nine CoNLL labels and the tokenizer of the
matching real checkpoint ($JITLLM_MODELS/tokclass/<repo>), which must be
there first. The scales are what keeps post-norm BERT's rows apart: biases of
0.5 or matrices at unit gain make every row's hidden state the same vector by
the third block, and a fixture whose argmax is one label gates nothing.
Every buffer is named below and none is randomised: each is an input the
config derives (rotary frequencies, position and token-type ids).
An unknown buffer stops the script, since a buffer left at its initial value
is often the identity. The ModernBERT fixture has full and sliding layers,
a local window of 8 (|i-j| <= 4) that every text crosses, and rotary bases
other than the defaults, written as transformers 5 writes them (layer_types,
rope_parameters); the real checkpoint states the older keys.

gold: per text, the tokenizer's ids, special mask and offsets (characters and
UTF-8 bytes), every row's logits, the argmax label and its softmax score, the
pipeline's entities under aggregation "simple" and "none", and the text with
each "simple" entity replaced by "[label]". The pipeline drives the fast
tokenizer AutoTokenizer builds; the tokenizer.json artefact is run beside it
(its fixed padding off) and any difference is recorded under "artefact"
rather than hidden. "bytes" is model.safetensors' size, so a golden names the
weights it was recorded from.

It lives outside golden/hf/ on purpose: that directory is causal goldens.
"""
import json, os, shutil, sys

import torch
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer, pipeline

import refenv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "testdata", "golden", "tokclass")
TOKFILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")

# The real checkpoints, each downloaded into $JITLLM_MODELS/tokclass/<name>.
REAL = ("bert-small-pii-detection", "pii_classifier_modernbert-base_presidio_token_model")
LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]

SYNTH = {
    "synth-bert-tokclass": ("bert-small-pii-detection", dict(
        hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=96, hidden_act="gelu")),
    "synth-modernbert-tokclass": ("pii_classifier_modernbert-base_presidio_token_model", dict(
        hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
        layer_types=["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        local_attention=8, max_position_embeddings=512, attention_bias=True, classifier_bias=True,
        norm_bias=True, mlp_bias=False, hidden_activation="gelu", classifier_activation="gelu",
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 40000.0},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 2000.0}})),
}
# Keys the older hub configs carry and transformers 5 reads into the ones above.
DROP = ("global_attn_every_n_layers", "global_rope_theta", "local_rope_theta", "rope_scaling")

BUFFERS = {
    "bert.embeddings.position_ids", "bert.embeddings.token_type_ids",
    "model.rotary_emb.full_attention_inv_freq", "model.rotary_emb.full_attention_original_inv_freq",
    "model.rotary_emb.sliding_attention_inv_freq", "model.rotary_emb.sliding_attention_original_inv_freq",
}

LONG = " ".join(
    f"Record {i}: {who} lives at {i * 17} {street} Street, {city}, and can be reached at "
    f"{who.split()[0].lower()}{i}@example.org or +44 20 7946 {i:04d}."
    for i, (who, street, city) in enumerate([
        ("Alice Martin", "Baker", "London"), ("Bruno Costa", "Augusta", "Lisbon"),
        ("Chen Wei", "Nanjing", "Shanghai"), ("Dagny Larsen", "Karl Johans", "Oslo"),
        ("Emeka Obi", "Broad", "Lagos"), ("Fatima Zahra", "Hassan", "Rabat"),
        ("Gustavo Ruiz", "Mayor", "Madrid"), ("Hana Sato", "Omotesando", "Tokyo"),
        ("Ivan Petrov", "Nevsky", "Saint Petersburg"), ("Julia Novak", "Wenceslas", "Prague"),
        ("Kofi Mensah", "Oxford", "Accra"), ("Lena Fischer", "Unter den Linden", "Berlin")]))

TEXTS = [
    "My name is José García and I live at 42 Rue de Rivoli, 75001 Paris.",
    "Contact Sarah O'Connor at sarah.oconnor@example.com or call +1 (415) 555-0132.",
    "Wire €2,500 to IBAN DE89 3704 0044 0532 0130 00 before 14 March 2025, says Dr. Wei Zhang of Acme Corp.",
    "Phone: 555-867-5309, email: j.doe+test@mail.co.uk, SSN 123-45-6789, IP 203.0.113.10, card 4111 1111 1111 1111.",
    "東京都渋谷区の田中太郎さんに連絡してください。北京的王小明也在。",
    "Meet Ana Souza at the café ☕🙂 tomorrow at 9am, born 03/07/1988.",
    "René Descartes wrote to Amélie at 7 Café Lane, Montréal.",
    "  Leading spaces,\ttabs and\nnewlines: Mr. John  Smith, 1600 Pennsylvania Ave NW, Washington DC 20500.",
    LONG,
]


def randomise(m):
    torch.manual_seed(7331)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.startswith("classifier."):
                p.copy_(torch.randn_like(p) * (0.5 if p.dim() == 2 else 0.3))
            elif p.dim() == 1 and n.endswith("weight"):
                p.copy_(torch.randn_like(p) * 0.5 + 1)
            elif p.dim() == 1:
                p.copy_(torch.randn_like(p) * 0.1)
            elif "embeddings" in n:
                p.copy_(torch.randn_like(p))
            elif "intermediate.dense" in n or "mlp.Wi" in n:
                # Feed-forward inputs of a few units, where erf GELU and its
                # tanh form part by more than the gates' bound.
                p.copy_(torch.randn_like(p) * 2.0 / p.shape[1] ** 0.5)
            else:
                p.copy_(torch.randn_like(p) * 0.3 / p.shape[1] ** 0.5)
    unknown = sorted(n for n, _ in m.named_buffers() if n not in BUFFERS)
    if unknown:
        sys.exit(f"tokclassgold: unknown buffers {unknown}: state how each is drawn")


def fixture(name):
    real, over = SYNTH[name]
    src = os.path.join(refenv.models(), "tokclass", real)
    dst = os.path.join(refenv.models(), name)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    for k in DROP + ("id2label", "label2id", "transformers_version", "torch_dtype", "dtype"):
        cfg.pop(k, None)
    cfg.update(over)
    cfg["id2label"] = {str(i): l for i, l in enumerate(LABELS)}
    cfg["label2id"] = {l: i for i, l in enumerate(LABELS)}
    mt = cfg.pop("model_type")
    config = AutoConfig.for_model(mt, **cfg)
    m = AutoModelForTokenClassification.from_config(config, dtype=torch.float32)
    randomise(m)
    shutil.rmtree(dst, ignore_errors=True)
    m.save_pretrained(dst)
    from safetensors import safe_open
    with safe_open(os.path.join(dst, "model.safetensors"), "pt") as f:
        saved = set(f.keys())
    missing = sorted(n for n, _ in m.named_parameters() if n not in saved)
    if missing:
        sys.exit(f"tokclassgold: {name} saved without {missing}")
    for t in TOKFILES:
        if os.path.exists(os.path.join(src, t)):
            shutil.copy(os.path.join(src, t), dst)
    print("made", dst)


def byte_offsets(text, offs):
    pre = [0]
    for ch in text:
        pre.append(pre[-1] + len(ch.encode("utf-8")))
    return [[pre[s], pre[e]] for s, e in offs]


def entity(text, e, key):
    s, e2 = int(e["start"]), int(e["end"])
    b = byte_offsets(text, [(s, e2)])[0]
    out = {key: e[key], "score": round(float(e["score"]), 7), "start": s, "end": e2,
           "start_byte": b[0], "end_byte": b[1]}
    if "index" in e:
        out["index"] = int(e["index"])
    return out


def redact(text, ents):
    # A span keeps its white space: a byte-level token holds the space before
    # its word.
    out, at = [], 0
    for e in sorted(ents, key=lambda e: e["start"]):
        s, end = e["start"], e["end"]
        while s < end and text[s].isspace():
            s += 1
        while end > s and text[end - 1].isspace():
            end -= 1
        if s == end:
            continue
        out.append(text[at:max(s, at)])
        out.append("[%s]" % e["entity_group"])
        at = max(at, end)
    out.append(text[at:])
    return "".join(out)


def gold(name):
    rel = name if name in SYNTH else os.path.join("tokclass", name)
    d = os.path.join(refenv.models(), rel)
    tok = AutoTokenizer.from_pretrained(d)
    art = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    art.no_padding()
    art.no_truncation()
    m = AutoModelForTokenClassification.from_pretrained(d, dtype=torch.float32).eval()
    labels = [m.config.id2label[i] for i in range(m.config.num_labels)]
    simple = pipeline("token-classification", model=m, tokenizer=tok, aggregation_strategy="simple", device="cpu")
    none = pipeline("token-classification", model=m, tokenizer=tok, aggregation_strategy="none", device="cpu")
    g = {"dir": rel, "class": m.config.architectures[0], "labels": labels,
         "bytes": os.path.getsize(os.path.join(d, "model.safetensors")), "texts": []}
    seen = set()
    for text in TEXTS:
        enc = tok(text, return_offsets_mapping=True, return_special_tokens_mask=True, return_tensors="pt")
        offs = [[int(a), int(b)] for a, b in enc["offset_mapping"][0].tolist()]
        ids = [int(x) for x in enc["input_ids"][0]]
        with torch.no_grad():
            logits = m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[0]
        probs = logits.softmax(-1)
        score, label = probs.max(-1)
        ents = [entity(text, e, "entity_group") for e in simple(text)]
        t = {"text": text, "ids": ids, "special": [int(x) for x in enc["special_tokens_mask"][0]],
             "offsets_char": offs, "offsets": byte_offsets(text, offs),
             "logits": [[round(float(v), 7) for v in row] for row in logits],
             "label": [int(x) for x in label], "score": [round(float(x), 7) for x in score],
             "entities": ents, "entities_none": [entity(text, e, "entity") for e in none(text)],
             "redacted": redact(text, ents)}
        a = art.encode(text)
        if a.ids != ids or [list(o) for o in a.offsets] != offs:
            t["artefact"] = {"ids": a.ids, "offsets_char": [list(o) for o in a.offsets]}
            print(name, "artefact differs from AutoTokenizer on", repr(text[:40]))
        seen.update(t["label"])
        g["texts"].append(t)
        print(name, len(ids), "tokens", len(ents), "entities")
    if name in SYNTH and len(seen) < 4:
        sys.exit(f"tokclassgold: {name} labels only {sorted(seen)}: widen the classifier")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(g, f, ensure_ascii=False)
    print("wrote", name, "labels seen", sorted(seen))


if __name__ == "__main__":
    mode, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if mode == "fixtures":
        for n in names or SYNTH:
            fixture(n)
    elif mode == "gold":
        for n in names or list(SYNTH) + list(REAL):
            gold(n)
    else:
        sys.exit(__doc__)
