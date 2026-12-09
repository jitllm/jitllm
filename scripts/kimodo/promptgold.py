# usage: promptgold.py <the publisher's kimodo checkout> <models/kimodo> <out.json>
#
# The motion prompt's golden: each text as the publisher's Kimodo reads it,
# through kimodo.sanitize.sanitize_texts, and the ids its LLM2Vec encoder
# tokenizes that text to (the instruction wrap of
# LLM2Vec.prepare_for_tokenization, the llm2vec-mntp tokenizer). Most of the
# texts are ones the sanitizer changes.
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from transformers import AutoTokenizer
from kimodo.sanitize import sanitize_texts
from kimodo.model.llm2vec.llm2vec import LLM2Vec

K = sys.argv[2]
out = sys.argv[3]
texts = [
    "A person walks forward.",
    "Someone stumbles backwards, catches their balance and waves with the left hand!",
    "dance",
    "a person jumps up and down twice, then turns around and sits on the floor",
    " A person is    walking.",
    "someone go forward",
    "jumping!",
    "jumping)",
    "-go",
    "blocasdji  -----",
    "---",
    "",
    "   ",
    "a person walks. then he RUNS!and stops?   finally sits",
    "...wave the left hand,",
    "The person waves 3.5 times",
    "\"walk in a circle\"",
    "'crouch' and (crawl)",
    "a\tperson\nwalks\r\nslowly",
    "\x1cleap\x1f over\x1dthe log",
    " 　kick high",
    "éclair juggling",
    "ǆemal walks with NASA SHIRT",
    "walk?! now..",
    "Turn LEFT.  then Right.",
]
tok = AutoTokenizer.from_pretrained(K + "/llm2vec-mntp")
stub = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_name_or_path="meta-llama/Meta-Llama-3-8B-Instruct")),
                       pooling_mode="mean")
rows = []
for t, s in zip(texts, sanitize_texts(texts)):
    wrapped = LLM2Vec.prepare_for_tokenization(stub, s)
    rows.append({"text": t, "sanitized": s, "ids": tok(wrapped)["input_ids"]})
    print(repr(t), "->", repr(s), len(rows[-1]["ids"]))
json.dump({"prompts": rows}, open(out, "w"), ensure_ascii=False)
print("DONE")
