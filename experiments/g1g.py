import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'google/gemma-2-2b']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('# calibrate per-neuron')].replace('.cuda()', '')
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); L = 12; NS = 200; EV = seqs[0:NS]; D = m.config.hidden_size
sae = SAE.from_pretrained('gemma-scope-2b-pt-res-canonical', f'layer_{L - 1}/width_16k/canonical', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
S = {}; hk = blocks[L].register_forward_pre_hook(lambda mod, a, kw: S.__setitem__('r', (a[0] if a else kw['hidden_states'])[:, 8:-1].float()), with_kwargs=True)
R = []
for b in range(0, NS, 5): m(EV[b:b + 5]); R.append(S['r']); print('batch', b, flush=True) if b % 50 == 0 else None
hk.remove(); R = torch.cat(R); ns, T = R.shape[0], R.shape[1]
NZ = []
for i0 in range(0, ns * T, 2048):
    nz = (sae.encode(R.reshape(-1, D)[i0:i0 + 2048]) > 0).nonzero(); nz[:, 0] += i0; NZ.append(nz)
NZ = torch.cat(NZ); del R
cur = EV[:, 8:-1].reshape(-1); nxt = EV[:, 9:].reshape(-1); doc = torch.arange(ns).repeat_interleave(T)
fa = torch.bincount(NZ[:, 1], minlength=sae.W_dec.shape[0]); keep = torch.where(fa >= 25)[0]; F = len(keep)
fmap = torch.full((sae.W_dec.shape[0],), -1, dtype=torch.long); fmap[keep] = torch.arange(F); NZ = NZ[fmap[NZ[:, 1]] >= 0]; ROW, COL = NZ[:, 0], fmap[NZ[:, 1]]; print('features', F, 'nnz', len(ROW), flush=True)
def cls(t):
    p = tok.convert_ids_to_tokens(int(t)); s = (' ' + p[1:]) if p.startswith('\u2581') else p.replace('<0x0A>', '\n')
    if s == '\n' or s.strip() == '' : return 2
    st = s.strip()
    if st and all(not c.isalnum() for c in st): return 7 if any(c in '"\'()[]' for c in st) else 0
    if st.isdigit(): return 1
    if not s.startswith(' '): return 5
    if st.lower() in {'the','a','an','of','to','in','and','or','for','on','with','is','was','by','as','at','that','from','it','he','she','they','his','her','their','be','are','were'}: return 6
    if st[0].isupper(): return 3
    return 4
V = len(tok); uniq = torch.unique(torch.cat([cur, nxt])); cmap = {int(u): cls(u) for u in uniq}
role = torch.tensor([cmap[int(t)] for t in nxt])
def prof(keys, n):
    P = torch.zeros(F * n); P.index_add_(0, COL * n + keys[ROW], torch.ones(len(ROW))); return torch.nn.functional.normalize(P.view(F, n), dim=1)
# compress vocab to tokens seen
remap = {int(u): i for i, u in enumerate(uniq)}; curc = torch.tensor([remap[int(t)] for t in cur]); nxtc = torch.tensor([remap[int(t)] for t in nxt])
Pt, Pn, Pd, Pr = prof(curc, len(uniq)), prof(nxtc, len(uniq)), prof(doc, ns), prof(role, 8 if False else 8)
Dd = torch.nn.functional.normalize(sae.W_dec.float()[keep], dim=1)
g = torch.Generator().manual_seed(0); i = torch.randint(0, F, (400000,), generator=g); j = torch.randint(0, F, (400000,), generator=g); ok = i != j; i, j = i[ok], j[ok]
cosd = (Dd[i] * Dd[j]).sum(1); st_ = (Pt[i] * Pt[j]).sum(1); sd = (Pd[i] * Pd[j]).sum(1); sn = (Pn[i] * Pn[j]).sum(1); sr = (Pr[i] * Pr[j]).sum(1)
un = (st_ < .05) & (sd < .2); print('unrelated pairs', int(un.sum()), 'cos sd', float(cosd.std()), 'random-vector sd', 1 / D ** .5, flush=True)
import scipy.stats as ss
def partial(x, y, zs):
    rk = lambda v: torch.tensor(ss.rankdata(v.numpy()), dtype=torch.float64)
    X = torch.stack([rk(z) for z in zs] + [torch.ones(len(x), dtype=torch.float64)], 1)
    res_ = lambda v: v - X @ torch.linalg.lstsq(X, v[:, None]).solution[:, 0]
    a, b = res_(rk(x)), res_(rk(y)); return float((a * b).sum() / (a.norm() * b.norm()))
c, n_, r_, t_, d_ = cosd[un], sn[un], sr[un], st_[un], sd[un]
res = dict(n_features=F, n_unrelated_pairs=int(un.sum()), cos_sd=float(cosd.std()),
           partial_next=partial(c, n_, [t_, d_]), partial_role=partial(c, r_, [t_, d_]),
           partial_next_all_pairs=partial(cosd, sn, [st_, sd]))
q99, q01 = torch.quantile(c, .99), torch.quantile(c, .01)
for nm, s_ in (('next', n_), ('role', r_)):
    base = float(s_.mean()); res[f'{nm}_sim_random_unrelated'] = base
    res[f'{nm}_sim_top1pct_pos'] = float(s_[c >= q99].mean()); res[f'{nm}_sim_top1pct_neg'] = float(s_[c <= q01].mean())
    res[f'{nm}_ratio_pos'] = res[f'{nm}_sim_top1pct_pos'] / base; res[f'{nm}_ratio_neg'] = res[f'{nm}_sim_top1pct_neg'] / base
# examples: top positive-cos unrelated pairs, show top tokens of each
top = torch.argsort(c, descending=True)[:12]; ii, jj = i[un][top], j[un][top]
def toks(f): idx = ROW[COL == f]; vals, cnt = torch.unique(cur[idx], return_counts=True); o = cnt.argsort(descending=True)[:5]; return [tok.decode([int(v)]) for v in vals[o]]
def nt(f): idx = ROW[COL == f]; vals, cnt = torch.unique(nxt[idx], return_counts=True); o = cnt.argsort(descending=True)[:5]; return [tok.decode([int(v)]) for v in vals[o]]
res['examples'] = [dict(cos=round(float(c[k]), 3), A_fires_on=toks(int(a)), B_fires_on=toks(int(b)), A_next=nt(int(a)), B_next=nt(int(b))) for k, a, b in zip(top, ii, jj)]
print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open(os.path.join(H, 'g1_gemma-2-2b_L12.json'), 'w'), indent=1, ensure_ascii=False)
