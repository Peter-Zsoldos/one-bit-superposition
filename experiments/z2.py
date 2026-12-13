import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 11][:40]
seqs = torch.tensor([tok(d)['input_ids'][j * 128:(j + 1) * 128] for d in docs for j in range(4)])
tr_s = torch.tensor([j % 4 != 3 for j in range(160)]); T0 = 8
E = m.transformer.wte.weight.double()
bound = torch.tensor([[any(c in tok.decode([int(v)]) for c in '.!?\n') for v in row] for row in seqs])
res = {}
for L in (2, 6, 10):
    blk = m.transformer.h[L]; S = {}
    h1 = blk.mlp.c_fc.register_forward_hook(lambda mod, a, o: S.__setitem__('z', o)); h2 = blk.mlp.c_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0])); h3 = blk.mlp.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
    Z, Hh, X = [], [], []
    for b in range(0, 160, 20): m(seqs[b:b + 20]); Z.append(S['z']); Hh.append(S['h']); X.append(S['x'])
    h1.remove(); h2.remove(); h3.remove(); Z, Hh, X = torch.cat(Z).double(), torch.cat(Hh), torch.cat(X).double()
    p90 = torch.quantile(Hh[:, T0:].reshape(-1, 3072)[torch.randperm(160 * 120)[:20000]].abs(), .9, 0); Q = Hh.abs() < p90
    nid = torch.randperm(3072)[:300]; r = {}
    trt = tr_s[:, None].expand(160, 128)[:, T0:].reshape(-1); z = Z[:, T0:][..., nid].reshape(-1, 300); q = Q[:, T0:][..., nid].reshape(-1, 300)
    def ridge_r2(F, lam):
        F = torch.cat([F, torch.ones(F.shape[0], 1, dtype=F.dtype)], 1); out = []
        for j in range(300):
            a_, b_ = trt & q[:, j], (~trt) & q[:, j]
            if b_.sum() < 50: continue
            Fa = F[a_]; w = torch.linalg.solve(Fa.T @ Fa + lam * torch.eye(F.shape[1], dtype=F.dtype), Fa.T @ z[a_, j]); p = F[b_] @ w
            out.append(float(1 - (p - z[b_, j]).pow(2).sum() / (z[b_, j] - z[b_, j].mean()).pow(2).sum()))
        return float(np.median(out))
    emb = E[seqs]                                                          # 160 x 128 x 768
    cs = torch.cumsum(emb, 1)
    for w in (1, 4, 16, 64):
        idx = torch.arange(T0, 128); lo = (idx - w).clamp(min=-1)
        win = cs[:, idx] - torch.where(lo[None, :, None] >= 0, cs[:, lo.clamp(min=0)], torch.zeros_like(cs[:, idx]))
        F = (win / torch.minimum(idx + 1, torch.tensor(w))[None, :, None]).reshape(-1, 768)
        r[f'Z2a_R2_bag_last{w}'] = ridge_r2(F, 10.)
    # Z2c PCs in float64 on standardised x
    Xf = X[:, T0:].reshape(-1, 768); mu, sd = Xf[trt].mean(0), Xf[trt].std(0) + 1e-6; Xs = (Xf - mu) / sd
    U = torch.linalg.eigh(torch.cov(Xs[trt].T))[1].flip(1)
    for k in (8, 64, 768): r[f'Z2c_R2_top{k}_PCs'] = ridge_r2(Xs @ U[:, :k], 1e-3)
    # Z2b sentence boundary
    B = torch.sign(Hh.float()); within, across, base = {}, {}, {}
    bc = torch.cumsum(bound.int(), 1)
    for k in (2, 4, 8):
        both = Q[:, T0:-k] & Q[:, T0 + k:]; same = (B[:, T0:-k] == B[:, T0 + k:])
        crosses = (bc[:, T0 + k - 1:128 - 1] - bc[:, T0 - 1:128 - k - 1]) > 0       # boundary token in (t, t+k]
        perm = torch.roll(torch.arange(160), 4); both0 = Q[:, T0 + k:] & Q[perm][:, T0 + k:]; same0 = (B[:, T0 + k:] == B[perm][:, T0 + k:])
        b0 = float((same0 & both0).float().sum() / both0.float().sum())
        mw = both & ~crosses[..., None]; ma = both & crosses[..., None]
        within[k] = float((same & mw).float().sum() / mw.float().sum()) - b0; across[k] = float((same & ma).float().sum() / ma.float().sum()) - b0
    r['Z2b_excess_within_sentence'] = within; r['Z2b_excess_across_boundary'] = across
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'z2_gpt2.json'), 'w'), indent=1)
