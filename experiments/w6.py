import os, json, glob, numpy as np, torch, warnings, pandas as pd
warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); R = np.random.default_rng(0)
NSEQ, T, NNEU, NNULL, L = 3000, 128, 100, 40, 6
tok = GPT2TokenizerFast.from_pretrained('gpt2'); m = GPT2LMHeadModel.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:200000] if t.strip())[:9_000_000])['input_ids']; seqs = torch.tensor(ids[:NSEQ * T]).view(NSEQ, T)
blk = m.transformer.h[L]; gamma, beta = blk.ln_2.weight.detach(), blk.ln_2.bias.detach(); Win, bfc = blk.mlp.c_fc.weight.detach(), blk.mlp.c_fc.bias.detach()
NI = sorted(int(n) for n in R.choice(Win.shape[1], NNEU, replace=False))
Wr = torch.randn(768, NNULL, device='cuda'); Wr = Wr / Wr.norm(dim=0, keepdim=True) * Win[:, NI].norm(dim=0).mean()
WALL = torch.cat([Win[:, NI], Wr], 1); K = WALL.shape[1]
# random directions get a bias matched to neurons' bias distribution (so they sit at a comparable GELU operating point)
BALL = torch.cat([bfc[NI], bfc[NI][torch.randint(NNEU, (NNULL,), device='cuda')]])
D = sae.W_dec.detach().float(); Gm = D @ (gamma[:, None] * WALL)    # latent contribution per unit activation
cap = {}; hk = blk.ln_2.register_forward_pre_hook(lambda mod, a: cap.__setitem__('x', a[0].detach()))
PRE, Z = [], []
with torch.no_grad():
    for b in range(0, NSEQ, 8):
        m(seqs[b:b + 8].cuda()); x = cap['x'][:, 8:].reshape(-1, 768)
        ln = blk.ln_2(x); PRE.append((ln @ WALL + BALL).cpu())

hk.remove(); PRE = torch.cat(PRE); Z = torch.cat([z.to_dense() for z in Z]) if False else None
print('collected', PRE.shape, flush=True)
# recompute contributions per unit in chunks (dense z on GPU per batch)
N = PRE.shape[0]; half = N // 2
own_acc = torch.zeros(Gm.shape[0], K, device='cuda'); thr = torch.quantile(PRE[:half][torch.randperm(half)[:200000]], .999, dim=0).cuda()
S = torch.zeros(N, K)   # own contribution, filled in second pass
def batches():
    i = 0
    with torch.no_grad():
        for b in range(0, NSEQ, 8):
            m(seqs[b:b + 8].cuda()); x = cap['x'][:, 8:].reshape(-1, 768); z = sae.encode(x); n = z.shape[0]; yield i, z; i += n
hk = blk.ln_2.register_forward_pre_hook(lambda mod, a: cap.__setitem__('x', a[0].detach()))
for i, z in batches():
    if i >= half: break
    pre = PRE[i:i + z.shape[0]].cuda(); topm = (pre >= thr).float()      # TOP positions per unit
    own_acc += (z.T @ topm) * Gm                                          # summed contribution of each latent at TOP positions
own = torch.zeros_like(own_acc, dtype=torch.bool)
for k in range(K):
    v = own_acc[:, k].clamp_min(0); o = v.argsort(descending=True); c = v[o].cumsum(0) / v.sum().clamp_min(1e-9)
    sel = o[: max(1, int((c <= .8).sum()) + 1)][:50]; own[sel, k] = True
for i, z in batches():
    if i < half: continue
    S[i:i + z.shape[0]] = (z @ (Gm * own)).cpu()
hk.remove()
gelu = lambda x: torch.nn.functional.gelu(x, approximate='tanh')
P, Sx = PRE[half:], S[half:]; C = P - Sx      # crosstalk + bias
def r2(a, b): a = a - a.mean(0); b = b - b.mean(0); return ((a * b).sum(0) ** 2 / ((a * a).sum(0) * (b * b).sum(0) + 1e-12))
R2pre = r2(P, Sx); R2post = r2(gelu(P), gelu(Sx + C.mean(0))); F = R2post / R2pre.clamp_min(1e-6)
res = {}
for nm, sl in (('neurons', slice(0, NNEU)), ('random', slice(NNEU, K))):
    res[nm] = dict(R2pre=float(R2pre[sl].median()), R2post=float(R2post[sl].median()), F=float(F[sl].median()),
                   F_q=[float(x) for x in torch.quantile(F[sl], torch.tensor([.25, .75]))], frac_active=float((P[:, sl] > 0).float().mean()))
res['verdict'] = 'FILTER' if res['neurons']['F'] > 1.5 and res['neurons']['F'] > res['random']['F'] + .2 else 'KILL'
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 'w6_gpt2.json'), 'w'), indent=1)
