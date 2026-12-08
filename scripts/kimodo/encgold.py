# usage: encgold.py <the publisher's kimodo checkout> <models/kimodo> <out.json>
#
# The LLM2Vec encoder's golden: the base merged with both adapters in f32,
# rounded once to bf16, run in f32 through the publisher's LLM2Vec (the
# instruction wrap, bidirectional attention, mean over the text's rows);
# beside it the publisher's own default run (bf16, the mntp adapter merged,
# the supervised one applied) for the deviation the merge makes.
import json, sys, os, torch
sys.path.insert(0, sys.argv[1])
from safetensors.torch import load_file
from transformers import AutoTokenizer
from kimodo.model.llm2vec.llm2vec import LLM2Vec

K = sys.argv[2]
BASE, MNTP, SUP = K + "/Meta-Llama-3-8B-Instruct", K + "/llm2vec-mntp", K + "/llm2vec-supervised"
out = sys.argv[3]
texts = ["A person walks forward.", "a person jumps up and down twice, then turns around and sits on the floor",
         "dance", "Someone stumbles backwards, catches their balance and waves with the left hand!"]
torch.set_num_threads(int(os.environ.get("THREADS", "12")))

def merged(dtype_run):
    cls = LLM2Vec._get_model_class("LlamaConfig", enable_bidirectional=True)
    m = cls.from_pretrained(BASE, torch_dtype=torch.float32)
    mods = dict(m.named_modules())
    acc = {}
    for d in (MNTP, SUP):
        cfg = json.load(open(d + "/adapter_config.json"))
        s = cfg["lora_alpha"] / cfg["r"]
        sd = load_file(d + "/adapter_model.safetensors")
        for k, a in sd.items():
            if not k.endswith(".lora_A.weight"):
                continue
            name = k[len("base_model.model."):-len(".lora_A.weight")]
            b = sd[k.replace("lora_A", "lora_B")]
            acc.setdefault(name, []).append(s * (b.float() @ a.float()))
    for name, ds in acc.items():
        w = mods[name].weight
        with torch.no_grad():
            v = w.float()
            for dl in ds:
                v = v + dl
            w.copy_(v.to(torch.bfloat16).to(dtype_run))
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    m.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    tok = AutoTokenizer.from_pretrained(MNTP)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return LLM2Vec(model=m, tokenizer=tok)

l2v = merged(torch.float32)
l2v.eval()
rows = []
for t in texts:
    wrapped = l2v.prepare_for_tokenization(t)
    ids = l2v.tokenizer(wrapped)["input_ids"]
    with torch.no_grad():
        v = l2v.encode([t], batch_size=1, show_progress_bar=False, device="cpu")
    rows.append({"text": t, "ids": ids, "pooled": torch.as_tensor(v)[0].float().tolist()})
    print(t[:30], len(ids), float(torch.as_tensor(v).norm()), flush=True)
del l2v

# The publisher's default: bf16 throughout, the mntp adapter merged, the
# supervised one applied unmerged.
from peft import PeftModel
cls = LLM2Vec._get_model_class("LlamaConfig", enable_bidirectional=True)
m = cls.from_pretrained(BASE, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, MNTP).merge_and_unload()
m = PeftModel.from_pretrained(m, SUP)
m.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
tok = AutoTokenizer.from_pretrained(MNTP)
tok.pad_token = tok.eos_token
tok.padding_side = "left"
pub = LLM2Vec(model=m, tokenizer=tok)
pub.eval()
for r in rows:
    with torch.no_grad():
        v = torch.as_tensor(pub.encode([r["text"]], batch_size=1, show_progress_bar=False, device="cpu"))[0].float()
    g = torch.tensor(r["pooled"])
    r["publisher_bf16"] = v.tolist()
    r["deviation_nmse"] = float(((v - g) ** 2).sum() / (g ** 2).sum())
    r["deviation_cos"] = float(torch.nn.functional.cosine_similarity(v, g, dim=0))
    print(r["text"][:30], "nmse", r["deviation_nmse"], "cos", r["deviation_cos"], flush=True)
json.dump({"texts": rows, "pool_from": 5}, open(out, "w"))
print("DONE")
