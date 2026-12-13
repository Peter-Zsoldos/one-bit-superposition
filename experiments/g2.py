import os, sys, json, numpy as np, torch, scipy.stats as ss
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); MODE = sys.argv[1]; L = int(sys.argv[2]); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('# calibrate per-neuron')].replace('.cuda()', ''))
torch.set_grad_enabled(False); torch.manual_seed(0); EV = seqs[0:300]; ns = 300
S = {}
hk = [blocks[L].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0][:, 8:-1].float())), downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][:, 8:-1].float()))]
NZ, Hq = [], []
if MODE.startswith('sae'):
    rel = 'gpt2-small-resid-mid-v5-128k' if MODE == 'sae128' else 'gpt2-small-resid-mid-v5-32k'
    sae = SAE.from_pretrained(rel, f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval(); NF = sae.W_dec.shape[0]; DIR = sae.W_dec.float()
else:
    NF = 3072; DIR = (blocks[L].ln_2.weight[:, None] * blocks[L].mlp.c_fc.weight).T.float()
    Hs = []
T = None
for b in range(0, ns, 10):
    m(EV[b:b + 10]); T = S['r'].shape[1]; i0 = b * T
    if MODE.startswith('sae'):
        nz = (sae.encode(S['r'].reshape(-1, 768)) > 0).nonzero(); nz[:, 0] += i0; NZ.append(nz)
    else: Hs.append(S['h'].reshape(-1, 3072))
[h_.remove() for h_ in hk]
if not MODE.startswith('sae'):
    Hh = torch.cat(Hs); p90 = torch.quantile(Hh[torch.randperm(Hh.shape[0])[:20000]].abs(), .9, 0); nz = (Hh >= p90).nonzero(); NZ = [nz]; del Hh, Hs
NZ = torch.cat(NZ); cur = EV[:, 8:-1].reshape(-1); nxt = EV[:, 9:].reshape(-1); doc = torch.arange(ns).repeat_interleave(T)
fa = torch.bincount(NZ[:, 1], minlength=NF); keep = torch.where(fa >= 25)[0]; F = len(keep)
fmap = torch.full((NF,), -1, dtype=torch.long); fmap[keep] = torch.arange(F); NZ = NZ[fmap[NZ[:, 1]] >= 0]; ROW, COL = NZ[:, 0], fmap[NZ[:, 1]]
uniq = torch.unique(torch.cat([cur, nxt])); lut = torch.full((int(uniq.max()) + 1,), -1, dtype=torch.long); lut[uniq] = torch.arange(len(uniq))
def prof(keys, n):
    P = torch.zeros(F * n); P.index_add_(0, COL * n + keys[ROW], torch.ones(len(ROW))); return torch.nn.functional.normalize(P.view(F, n), dim=1)
Pt, Pn, Pd = prof(lut[cur], len(uniq)), prof(lut[nxt], len(uniq)), prof(doc, ns)
# top-10 firing tokens per unit -> spelling and meaning
cnt = torch.zeros(F * len(uniq)); cnt.index_add_(0, COL * len(uniq) + lut[cur][ROW], torch.ones(len(ROW))); cnt = cnt.view(F, len(uniq))
topk = cnt.topk(10, dim=1).indices; words = [[tok.decode([int(uniq[t])]).strip().lower() for t in row] for row in topk.tolist()]
def grams(ws): g = set(); [g.update(w[i:i + 3] for i in range(max(1, len(w) - 2))) for w in ws if w]; return g
G = [grams(w) for w in words]
from sentence_transformers import SentenceTransformer
emb = torch.tensor(SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu').encode([' '.join(w) for w in words], batch_size=256, normalize_embeddings=True))
Dd = torch.nn.functional.normalize(DIR[keep], dim=1)
g = torch.Generator().manual_seed(0); i = torch.randint(0, F, (300000,), generator=g); j = torch.randint(0, F, (300000,), generator=g); ok = i != j; i, j = i[ok], j[ok]
cosd = (Dd[i] * Dd[j]).sum(1); st_ = (Pt[i] * Pt[j]).sum(1); sd = (Pd[i] * Pd[j]).sum(1); sn = (Pn[i] * Pn[j]).sum(1)
un = (st_ < .05) & (sd < .2); c = cosd[un]; ii, jj = i[un], j[un]
def partial(x, y, zs):
    rk = lambda v: torch.tensor(ss.rankdata(v.numpy()), dtype=torch.float64)
    X = torch.stack([rk(z) for z in zs] + [torch.ones(len(x), dtype=torch.float64)], 1)
    res_ = lambda v: v - X @ torch.linalg.lstsq(X, v[:, None]).solution[:, 0]
    a, b = res_(rk(x)), res_(rk(y)); return float((a * b).sum() / (a.norm() * b.norm()))
q99 = torch.quantile(c, .99); top = c >= q99; rnd = torch.randperm(len(c))[:20000]
def spell(a, b): A_, B_ = G[a], G[b]; return len(A_ & B_) / max(1, len(A_ | B_))
sp_top = np.mean([spell(int(a), int(b)) for a, b in zip(ii[top], jj[top])]); sp_rnd = np.mean([spell(int(a), int(b)) for a, b in zip(ii[rnd], jj[rnd])])
me = (emb[ii] * emb[jj]).sum(1)
res = dict(mode=MODE, layer=L, n_units=F, n_unrelated=int(un.sum()), partial_next=partial(c, sn[un], [st_[un], sd[un]]),
           next_ratio_top=float(sn[un][top].mean() / sn[un].mean()), spelling_ratio_top=float(sp_top / max(sp_rnd, 1e-9)),
           meaning_ratio_top=float(me[top].mean() / me.mean()), meaning_top=float(me[top].mean()), meaning_random=float(me.mean()),
           partial_meaning=partial(c, me, [st_[un], sd[un]]))
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, f'g2_{MODE}_L{L}.json'), 'w'), indent=1)
