import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:20000] if t.strip())[:600000]; seqs = torch.tensor(tok(RAW)['input_ids'][:80 * 128]).view(80, 128)
blocks = m.transformer.h; S = {}
m.transformer.drop.register_forward_hook(lambda mod, a, o: S.__setitem__('emb', o))
for i, b in enumerate(blocks):
    b.attn.register_forward_hook(lambda mod, a, o, i=i: S.__setitem__(('attn', i), o[0]))
    b.mlp.c_proj.register_forward_pre_hook(lambda mod, a, i=i: S.__setitem__(('h', i), a[0]))
    b.ln_2.register_forward_pre_hook(lambda mod, a, i=i: S.__setitem__(('rmid', i), a[0]))
    b.mlp.c_fc.register_forward_hook(lambda mod, a, o, i=i: S.__setitem__(('z', i), o))
acc = {}
for b0 in range(0, 80, 10):
    m(seqs[b0:b0 + 10])
    for k, v in S.items(): acc.setdefault(k, []).append(v[:, 8:].reshape(-1, v.shape[-1]).clone())
A = {k: torch.cat(v) for k, v in acc.items()}
p90 = [torch.quantile(A[('h', i)][torch.randperm(A[('h', i)].shape[0])[:20000]].abs(), .9, 0) for i in range(12)]
res = {}
for L in (6, 10):
    ln = blocks[L].ln_2; r = A[('rmid', L)]; sd = torch.sqrt(r.var(-1, unbiased=False, keepdim=True) + ln.eps)
    Wf = blocks[L].mlp.c_fc.weight * ln.weight[:, None]                       # 768 x 3072
    nid = torch.randperm(3072)[:400]; Wn = Wf[:, nid]
    def contrib(c): return ((c - c.mean(-1, keepdim=True)) / sd) @ Wn
    parts = {'embedding': contrib(A['emb'])}
    for i in range(L + 1): parts[f'attn{i}'] = contrib(A[('attn', i)])
    for i in range(L):
        Wo = blocks[i].mlp.c_proj.weight; h = A[('h', i)]; q = h.abs() < p90[i]
        parts[f'mlpL{i}'] = contrib((h * ~q) @ Wo + blocks[i].mlp.c_proj.bias); parts[f'mlpW{i}'] = contrib((h * q) @ Wo)
    z = A[('z', L)][:, nid]; total = sum(parts.values())
    recon = float((total - total.mean(0) - (z - z.mean(0))).norm() / (z - z.mean(0)).norm())
    hq = A[('h', L)][:, nid].abs() < p90[L][nid]
    sh = {}
    for k, c in parts.items():
        s_ = []
        for j in range(400):
            qq = hq[:, j]; zz = z[qq, j] - z[qq, j].mean(); cc = c[qq, j] - c[qq, j].mean(); s_.append(float((cc * zz).sum() / (zz * zz).sum()))
        sh[k] = np.array(s_)
    cat = {'embedding': sh['embedding'], 'attention': sum(sh[f'attn{i}'] for i in range(L + 1)), 'mlp_loud': sum(sh[f'mlpL{i}'] for i in range(L)), 'mlp_weak': sum(sh[f'mlpW{i}'] for i in range(L))}
    out = {k: float(np.median(v)) for k, v in cat.items()}; out['recon_relerr'] = recon
    out['top_single_sources'] = sorted(((k, round(float(np.median(v)), 3)) for k, v in sh.items()), key=lambda t: -t[1])[:6]
    res[f'L{L}'] = out; print('L', L, json.dumps(out), flush=True)
json.dump(res, open(os.path.join(H, 'z3_gpt2.json'), 'w'), indent=1)
