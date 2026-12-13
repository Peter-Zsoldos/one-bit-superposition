"""Reproduce the main result on one model in a few minutes.

For every MLP neuron, values below the neuron's own 90th percentile of |activation| are "quiet".
We replace all quiet values (all layers at once) with
  zero  - delete the quiet range,
  mean  - the neuron's mean quiet value (one constant per neuron, the usual ablation),
  bit   - the neuron's mean quiet positive value if the value is positive, else its mean quiet
          negative value (keeps only the sign),
and report the KL divergence from the intact model and the share of the zero-fill damage each
replacement repairs (1 = as good as intact, 0 = as bad as deleting, < 0 = worse).

    python quickstart.py                                  # GPT-2, runs on CPU
    python quickstart.py --model Qwen/Qwen2.5-1.5B-Instruct
    python quickstart.py --model google/gemma-2-2b --seqs 64
"""
import argparse, json
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2")
ap.add_argument("--seqs", type=int, default=48, help="sequences for calibration and for evaluation (each)")
ap.add_argument("--len", type=int, default=128, help="tokens per sequence")
ap.add_argument("--pct", type=float, default=0.90, help="quiet cut-off: per-neuron percentile of |h|")
args = ap.parse_args()
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(args.model); tok.model_max_length = 10**9
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev).eval()

# WikiText-103 text, split into fixed-length token windows; disjoint halves for calibration and evaluation.
path = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", repo_type="dataset")
text = " ".join(t for t in pd.read_parquet(path)["text"].tolist()[:20000] if len(t) > 200)
ids = tok(text[:3_000_000], return_tensors="pt").input_ids[0]
n = 2 * args.seqs
seqs = ids[: n * args.len].view(n, args.len)
CAL, EVAL = seqs[: args.seqs], seqs[args.seqs:]

# The module whose input is the MLP hidden activation h (after GELU / after the gate).
NAMES = ("c_proj", "down_proj", "dense_4h_to_h", "fc2", "w2")
outs = [m for name, m in model.named_modules()
        if name.split(".")[-1] in NAMES and (".mlp." in name or name.split(".")[-1] == "fc2")
        and isinstance(getattr(m, "weight", None), torch.Tensor)]
assert outs, "no dense MLP layers found; mixture-of-experts models are not supported here (see experiments/moe1.py)"
print(f"{args.model}: {len(outs)} MLP layers on {dev}")

# Calibration: per-neuron |h| percentile and quiet means (overall, positive side, negative side).
store = [[] for _ in outs]
def grab(i):
    def hook(mod, inp):
        h = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        store[i].append(h[torch.randperm(h.shape[0], device=h.device)[:256]].cpu())
    return hook
hs = [m.register_forward_pre_hook(grab(i)) for i, m in enumerate(outs)]
with torch.no_grad():
    for b in CAL.split(8):
        model(b.to(dev))
for h in hs: h.remove()
stats = []
for S in store:
    H = torch.cat(S)
    thr = H.abs().kthvalue(max(1, int(args.pct * H.shape[0])), dim=0).values
    q = H.abs() < thr
    def cmean(mask):
        c = mask.sum(0).clamp(min=1)
        return (H * mask).sum(0) / c
    stats.append(dict(thr=thr, mean=cmean(q), pos=cmean(q & (H > 0)), neg=cmean(q & (H <= 0))))

# Evaluation.
fill = {"mode": None}
def patch(i):
    s = {k: v.to(dev) for k, v in stats[i].items()}
    def hook(mod, inp):
        if fill["mode"] is None: return None
        h = inp[0]
        q = h.float().abs() < s["thr"]
        if fill["mode"] == "zero": r = torch.zeros_like(h)
        elif fill["mode"] == "mean": r = s["mean"].to(h.dtype).expand_as(h)
        else: r = torch.where(h > 0, s["pos"], s["neg"]).to(h.dtype)
        return (torch.where(q, r, h),) + tuple(inp[1:])
    return hook
hs = [m.register_forward_pre_hook(patch(i)) for i, m in enumerate(outs)]

def logprobs(b):
    return F.log_softmax(model(b.to(dev)).logits.float(), -1)

kl = {k: 0.0 for k in ("zero", "mean", "bit")}
with torch.no_grad():
    for b in EVAL.split(8):
        fill["mode"] = None; p = logprobs(b)
        for k in kl:
            fill["mode"] = k; q = logprobs(b)
            kl[k] += (p.exp() * (p - q)).sum(-1).mean().item() / len(EVAL.split(8))
for h in hs: h.remove()

rep = {k: 1 - kl[k] / kl["zero"] for k in ("mean", "bit")}
print(f"\nKL from intact model   zero {kl['zero']:.3f}   mean {kl['mean']:.3f}   bit {kl['bit']:.3f}")
print(f"share of damage repaired   mean {rep['mean']:.0%}   bit {rep['bit']:.0%}")
json.dump({"model": args.model, "KL": kl, "repair": rep, "seqs": args.seqs, "len": args.len, "pct": args.pct},
          open("quickstart_result.json", "w"), indent=1)
