import os, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); torch.set_num_threads(8)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
txt = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:40000] if t.strip()); CH = [txt[i * 1500:(i + 1) * 1500] for i in range(300)]
def run(name, getmod):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval(); S = {}
    mod = getmod(m); mod.register_forward_hook(lambda mo, a, o: S.__setitem__('h', o[0]))
    res_mod = m.transformer.h[6] if hasattr(m, 'transformer') else m.gpt_neox.layers[6]; res_mod.register_forward_pre_hook(lambda mo, a: S.__setitem__('r', a[0][0]))
    out = []
    for c in CH:
        enc = tok(c, return_offsets_mapping=True, truncation=True, max_length=512); ids = torch.tensor([enc['input_ids']]); m(ids)
        out.append(dict(ends=[e for _, e in enc['offset_mapping']], ids=enc['input_ids'], h=S['h'].numpy(), r=S['r'].numpy()))
    return out
CACHE = os.path.join(H, 'l1_cache.npz')
if os.path.exists(CACHE):
    z = np.load(CACHE, allow_pickle=True); A, B = list(z['A']), list(z['B'])
else:
    A = run('gpt2', lambda m: m.transformer.h[6].mlp.act); B = run('EleutherAI/pythia-160m', lambda m: m.gpt_neox.layers[6].mlp.act); np.savez(CACHE, A=np.array(A, dtype=object), B=np.array(B, dtype=object))
print('ran', flush=True)
rows = []
for k, (a, b) in enumerate(zip(A, B)):
    ia = {e: i for i, e in enumerate(a['ends']) if i >= 16}; prev = None
    for j, e in enumerate(b['ends']):
        if j >= 16 and e in ia:
            i = ia[e]; rows.append((k, i, j, a['ids'][i], a['ids'][i - 1]))
print('aligned positions', len(rows), flush=True)
K = np.array([r[0] for r in rows]); XA = np.stack([A[r[0]]['h'][r[1]] for r in rows]); RA = np.stack([A[r[0]]['r'][r[1]] for r in rows]); YB = np.stack([B[r[0]]['h'][r[2]] for r in rows])
pA = np.quantile(np.abs(XA), .9, 0); pB = np.quantile(np.abs(YB), .9, 0)
bitsA = np.where(np.abs(XA) < pA, np.sign(XA), 0).astype(np.float32)          # GPT-2 quiet sign bits (0 where loud)
assert np.isfinite(YB).all() and np.isfinite(XA).all(); qB = np.abs(YB) < pB; tgt = np.argsort(-qB.sum(0))[:500]
HD = 4096; T = np.zeros((len(rows), HD), np.float32)
for n, r in enumerate(rows): T[n, hash(('c', r[3])) % HD] = 1; T[n, hash(('p', r[4])) % HD] = 1
Rp = np.random.RandomState(1).randn(RA.shape[1], 3072).astype(np.float32); hyp = np.sign((RA - RA.mean(0)) @ Rp).astype(np.float32)
rng = np.random.RandomState(0); uk = np.unique(K); test_k = set(rng.choice(uk, len(uk) // 4, replace=False)); te = np.array([k in test_k for k in K]); tr = ~te
perm_chunks = {k: rng.choice(uk) for k in uk}
shuf = np.zeros_like(bitsA)
for n in range(len(rows)):
    k2 = perm_chunks[K[n]]; idx = np.where(K == k2)[0]; shuf[n] = bitsA[idx[n % len(idx)]]
Y = np.sign(YB[:, tgt]).astype(np.float32)
def fit_eval(X, lam=30.):
    X = torch.tensor(X); Xt, Xe = X[tr], X[te]; mu = Xt.mean(0); Xt = Xt - mu; Xe = Xe - mu; Yt = torch.tensor(Y[tr]); ym = Yt.mean(0)
    W = torch.linalg.solve(Xt.T @ Xt + lam * torch.eye(X.shape[1]), Xt.T @ (Yt - ym)); P = (Xe @ W + ym).numpy(); aucs = []
    for c, n in enumerate(tgt):
        msk = qB[te, n]; yy = Y[te, c][msk]
        if 0 < (yy > 0).mean() < 1 and msk.sum() > 50: aucs.append(roc_auc_score(yy > 0, P[msk, c]))
    print('  n neurons scored', len(aucs), 'nan in P', bool(np.isnan(P).any()), flush=True)
    return float(np.mean(aucs))
res = {}
for nm, X in (('T', T), ('T+gpt2_quiet_bits', np.hstack([T, bitsA])), ('T+gpt2_hyperplane_bits', np.hstack([T, hyp])), ('T+gpt2_resid', np.hstack([T, RA / np.abs(RA).max()])), ('T+shuffled_gpt2_bits', np.hstack([T, shuf]))):
    res[nm] = fit_eval(X); print(nm, round(res[nm], 4), flush=True)
res['n_pos'] = len(rows); json.dump(res, open(os.path.join(H, 'l1_gpt2_pythia.json'), 'w'), indent=1)
