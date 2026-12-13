import os, sys, json, glob, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(6); torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval(); torch.set_grad_enabled(False)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = torch.tensor(tok(RAW)['input_ids'][:100 * 128]).view(100, 128)
bl = m.transformer.h if hasattr(m, 'transformer') else (m.gpt_neox.layers if hasattr(m, 'gpt_neox') else m.model.layers)
downs = [b.mlp.c_proj if hasattr(b.mlp, 'c_proj') else (b.mlp.dense_4h_to_h if hasattr(b.mlp, 'dense_4h_to_h') else b.mlp.down_proj) for b in bl]
ST = [None] * len(downs); MODE = {'m': None}
def mk(i):
    def hook(mod, a):
        h = a[0]
        if MODE['m'] == 'calib':
            q = h.abs() < h.abs().reshape(-1, h.shape[-1]).quantile(.9, 0) if h.numel() < 16_000_000 else None
            hf = h.reshape(-1, h.shape[-1]); thr = hf.abs()[::4].quantile(.9, 0); q = hf.abs() < thr
            ST[i] = dict(mp=(hf * (q & (hf >= 0))).sum(0) / (q & (hf >= 0)).sum(0).clamp_min(1), mn=(hf * (q & (hf < 0))).sum(0) / (q & (hf < 0)).sum(0).clamp_min(1)); return None
        if MODE['m'] is None: return None
        kind, lv = MODE['m']; s = h.abs().amax(-1, keepdim=True) / lv; z = torch.round(h / s).clamp(-lv, lv); out = z * s; zero = z == 0
        if kind == 'sign': out = torch.where(zero, torch.sign(h) * .5 * s, out)
        if kind == 'stat': out = torch.where(zero, torch.where(h >= 0, ST[i]['mp'], ST[i]['mn']), out)
        return (out,) + tuple(a[1:])
    return hook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
MODE['m'] = 'calib'; m(ids[:20]); MODE['m'] = None
EV = ids[40:100]; LP0 = [torch.log_softmax(m(EV[b:b + 10]).logits[:, 8:-1], -1) for b in range(0, 60, 10)]
res = {}
for lv, nm in ((7, 'int4'), (3, 'int3')):
    for kind in ('rtn', 'sign', 'stat'):
        MODE['m'] = (kind, lv); kl = 0.
        for k, b in enumerate(range(0, 60, 10)):
            lp = torch.log_softmax(m(EV[b:b + 10]).logits[:, 8:-1], -1); kl += float((LP0[k].exp() * (LP0[k] - lp)).sum(-1).mean())
        res[f'{nm}_{kind}'] = kl / 6; MODE['m'] = None; print(TAG, nm, kind, round(res[f'{nm}_{kind}'], 5), flush=True)
    res[f'{nm}_sign_cut'] = 1 - res[f'{nm}_sign'] / res[f'{nm}_rtn']
json.dump(res, open(os.path.join(H, f'qz1_{TAG}.json'), 'w'), indent=1); print(json.dumps(res), flush=True)
