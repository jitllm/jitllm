# usage: motiongold.py <the publisher's kimodo checkout> <models/kimodo> <out.json>
#
# The motion denoiser's golden: Kimodo-SOMA-RP-v1 run in f32 on the CPU
# through the publisher's own sampling loop (Kimodo.denoising_step: the
# spaced schedule, the separated guidance over its three branches, the DDIM
# step) from a fixed noise, its text feature the encoder golden's pooled
# feature (enc.json), then decoded by the publisher's KimodoMotionRep.inverse
# (30 joints, no output skeleton conversion). For each case: the noise, the
# schedule's timesteps, the x after every step, and at the first step the
# timestep embedding, each branch's root prediction, local root and body
# prediction and the guided prediction; the decoded arrays of the last x.
import json, sys, os, torch
sys.path.insert(0, sys.argv[1])
from omegaconf import OmegaConf
from kimodo.model.loading import instantiate_from_dict

K = sys.argv[2]
CK = K + "/Kimodo-SOMA-RP-v1"
out = sys.argv[3]
torch.set_num_threads(int(os.environ.get("THREADS", "12")))

enc = {c["text"]: c["pooled"] for c in json.load(open(K + "/goldens/enc.json"))["texts"]}
conf = OmegaConf.load(CK + "/config.yaml")
cfg = OmegaConf.to_container(OmegaConf.merge(conf, OmegaConf.create({"checkpoint_dir": CK})), resolve=True)
cfg.pop("checkpoint_dir", None)
cfg["text_encoder"] = None
model = instantiate_from_dict(cfg, overrides={"device": "cpu"}).eval()
den = model.denoiser.model
rep = model.motion_rep

cases = [
    {"name": "walk", "text": "A person walks forward.", "frames": 45, "steps": 10, "heading": 0.3, "cfg": [2.0, 2.0], "seed": 7, "every": True},
    {"name": "two", "text": "dance", "frames": 2, "steps": 4, "heading": -1.2, "cfg": [2.5, 1.0], "seed": 11, "every": True},
    {"name": "empty", "text": "", "frames": 20, "steps": 3, "heading": 0.0, "cfg": [2.0, 2.0], "seed": 3, "every": True},
    {"name": "long", "text": "a person jumps up and down twice, then turns around and sits on the floor", "frames": 300,
     "steps": 100, "heading": 1.0, "cfg": [2.0, 2.0], "seed": 5, "every": False},
]

first = {}
def keep(name):
    def hook(mod, args, res):
        if name not in first:
            first[name] = res.detach().clone()
    return hook
den.root_model.register_forward_hook(keep("root_pred"))
den.body_model.register_forward_hook(keep("body_pred"))
den.root_model.embed_timestep.register_forward_hook(keep("time"))
g2l = rep.global_root_to_local_root
def local(*a, **k):
    r = g2l(*a, **k)
    if "root_local" not in first:
        first["root_local"] = r.detach().clone()
    return r
rep.global_root_to_local_root = local

def flat(t):
    return t.detach().float().reshape(-1).tolist()

res = []
for c in cases:
    first.clear()
    T, n = c["frames"], c["steps"]
    feat = torch.zeros(1, 1, 4096)
    if c["text"].strip():
        feat[0, 0] = torch.tensor(enc[c["text"]])
    text_pad = torch.ones(1, 1, dtype=torch.bool) if c["text"].strip() else torch.zeros(1, 1, dtype=torch.bool)
    gen = torch.Generator().manual_seed(c["seed"])
    noise = torch.randn((1, T, rep.motion_rep_dim), generator=gen)
    pad = torch.ones(1, T, dtype=torch.bool)
    heading = torch.tensor([c["heading"]])
    nsteps = torch.tensor([n])
    use = model.diffusion.space_timesteps(n)[0][:n]
    model.diffusion.calc_diffusion_vars(model.diffusion.space_timesteps(n)[0])
    x = noise
    xs, preds = [], []
    for i in reversed(range(n)):
        t = torch.tensor([i])
        with torch.inference_mode():
            x = model.denoising_step(x, pad, feat, text_pad, t, heading, None, None, nsteps, c["cfg"])
        if c["every"]:
            xs.append(flat(x[0]))
    with torch.inference_mode():
        o = rep.inverse(x, is_normalized=True)
    r = {k: c[k] for k in ("name", "text", "frames", "steps", "heading", "cfg")}
    r["feat"] = flat(feat[0, 0])
    r["noise"] = flat(noise[0])
    r["timesteps"] = use.tolist()
    r["x"] = flat(x[0])
    if c["every"]:
        r["xs"] = xs
        for k in ("time", "root_pred", "root_local", "body_pred"):
            r[k] = flat(first[k])
    r["out"] = {k: flat(o[k][0]) for k in ("smooth_root_pos", "global_root_heading", "foot_contacts", "global_rot_mats",
                                          "local_rot_mats", "posed_joints", "root_positions")}
    res.append(r)
    print(c["name"], "done", flush=True)
json.dump({"cases": res}, open(out, "w"))
print("DONE")
