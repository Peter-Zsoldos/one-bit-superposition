import os, re, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 10][:40]
seqs = torch.tensor([tok(d)['input_ids'][j * 128:(j + 1) * 128] for d in docs for j in range(4)]); did = torch.arange(40).repeat_interleave(4)
res = {}
for L in (2, 6, 10):
    blk = m.transformer.h[L]; S = {}
    h1 = blk.mlp.c_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0])); h2 = blk.mlp.register_forward_pre_hook(lambda mod, a: S.__setitem__('x', a[0]))
    Hs, Xs = [], []
    for b in range(0, 160, 20): m(seqs[b:b + 20]); Hs.append(S['h']); Xs.append(S['x'])
    h1.remove(); h2.remove(); Hh, X = torch.cat(Hs)[:, 8:], torch.cat(Xs)[:, 8:]          # 160 x 120 x d
    p90 = torch.quantile(Hh.reshape(-1, 3072)[torch.randperm(160 * 120)[:20000]].abs(), .9, 0); q = Hh.abs() < p90
    Xc = X - X.mean(-1, keepdim=True); P = torch.randn(768, 3072)
    C = {'murmur': torch.sign(Hh) * q, 'loud_only': Hh * ~q, 'full_h': Hh, 'residual': X, 'simhash': torch.sign(Xc @ P), 'all_signs': torch.sign(Hh)}
    r = {}
    # BC1
    tr = torch.tensor([j % 4 != 3 for j in range(160)])
    for k, c in C.items():
        c = c.float(); c = c - c[tr].reshape(-1, c.shape[-1]).mean(0)
        cent = torch.stack([c[(did == d) & tr].reshape(-1, c.shape[-1]).mean(0) for d in range(40)]); cent = cent / cent.norm(dim=1, keepdim=True)
        te = c[~tr]; acc = {}
        for w in (1, 8, 32):
            pooled = te.unfold(1, w, w).mean(-1) if w > 1 else te                # 40 x n_win x d
            pr = (pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-9)) @ cent.T
            acc[w] = float((pr.argmax(-1) == torch.arange(40)[:, None]).float().mean())
        r[f'BC1_{k}'] = acc
    # BC2 time scale (murmur bits, both quiet)
    B = torch.sign(Hh); Q = q
    ex = {}
    for kk in (1, 2, 4, 8, 16, 32, 64):
        both = Q[:, :-kk] & Q[:, kk:]; agree = ((B[:, :-kk] == B[:, kk:]) & both).float().sum() / both.float().sum()
        perm = torch.roll(torch.arange(160), 4)                                  # other article, same positions
        both2 = Q[:, kk:] & Q[perm][:, kk:]; agree0 = ((B[:, kk:] == B[perm][:, kk:]) & both2).float().sum() / both2.float().sum()
        ex[kk] = float(agree - agree0)
    r['BC2_excess_agreement'] = ex
    # BC3 dimensionality
    for k in ('murmur', 'simhash'):
        Z = C[k].reshape(-1, 3072).float(); Z = Z - Z.mean(0); ev = torch.linalg.eigvalsh(Z.T @ Z / Z.shape[0]).flip(0).clamp(min=0)
        r[f'BC3_{k}_participation_ratio'] = float(ev.sum() ** 2 / (ev ** 2).sum()); r[f'BC3_{k}_pcs90'] = int((torch.cumsum(ev, 0) / ev.sum() < .9).sum() + 1)
    # BC4 sketch law
    Bf, Qf, Xf = B.reshape(-1, 3072), Q.reshape(-1, 3072), Xc.reshape(-1, 768)
    i, j = torch.randint(0, Bf.shape[0], (20000,)), torch.randint(0, Bf.shape[0], (20000,))
    both = Qf[i] & Qf[j]; ham = ((Bf[i] != Bf[j]) & both).float().sum(1) / both.float().sum(1).clamp(min=1)
    ang = torch.arccos((torch.nn.functional.normalize(Xf[i], dim=1) * torch.nn.functional.normalize(Xf[j], dim=1)).sum(1).clamp(-1, 1))
    Sb = torch.sign(Xf @ P); hs = (Sb[i] != Sb[j]).float().mean(1)
    r['BC4_spearman_murmur_vs_angle'] = float(spearmanr(ham.numpy(), ang.numpy()).correlation); r['BC4_spearman_simhash_vs_angle'] = float(spearmanr(hs.numpy(), ang.numpy()).correlation)
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'bc_gpt2.json'), 'w'), indent=1)
