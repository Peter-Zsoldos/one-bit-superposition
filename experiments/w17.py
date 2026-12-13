import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
sae = SAE.from_pretrained('gpt2-small-mlp-out-v5-32k', f'blocks.{L}.hook_mlp_out'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000])['input_ids']; seqs = torch.tensor(ids[:400 * 128]).view(400, 128)
mlp = m.transformer.h[L].mlp; Wout = mlp.c_proj.weight.detach().float(); bout = mlp.c_proj.bias.detach().float(); cap = {}
h1 = mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); h2 = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach()))
A, X = [], []
with torch.no_grad():
    for b in range(0, 350, 10): m(seqs[b:b + 10].cuda()); A.append(cap['a'][:, 8:].reshape(-1, 3072).half().cpu()); X.append(cap['x'][:, 8:].reshape(-1, 768).half().cpu())
A = torch.cat(A).float(); X = torch.cat(X).float(); N = A.shape[0]; print('tokens', N, flush=True)
p90 = torch.quantile(A[:20000].abs(), .9, 0); strong = A.abs() >= p90
pos = (A >= 0) & ~strong; neg = (A < 0) & ~strong
mpos = (A * pos).sum(0) / pos.sum(0).clamp_min(1); mneg = (A * neg).sum(0) / neg.sum(0).clamp_min(1)
RP = torch.randn(768, 3072, generator=torch.Generator().manual_seed(3)) / 768 ** .5
def feats(name, A_, X_, S_):
    if name == 'R': return torch.cat([A_ * S_, S_.float()], 1)
    return torch.relu(X_ @ RP)
perm = torch.randperm(N); tr = perm[:50000]; W = {}
for nm in ('R', 'P'):
    F = feats(nm, A[tr], X[tr], strong[tr]).cuda(); mu, sd = F.mean(0), F.std(0) + 1e-6; F = (F - mu) / sd
    Y = (A[tr] * ~strong[tr]).cuda(); ym = Y.mean(0)
    Wt = torch.linalg.solve(F.T @ F + 1e3 * torch.eye(F.shape[1], device='cuda'), F.T @ (Y - ym)); W[nm] = (Wt, mu, sd, ym); del F, Y; torch.cuda.empty_cache(); print('fit', nm, flush=True)
# held-out evaluation tokens come from rows 350-399
ev = seqs[350:400]; Ae, Xe = [], []
with torch.no_grad():
    for b in range(0, 50, 10): m(ev[b:b + 10].cuda()); Ae.append(cap['a'][:, 8:].reshape(-1, 3072).float()); Xe.append(cap['x'][:, 8:].reshape(-1, 768).float())
h1.remove(); h2.remove()
def replace(mode, a, x):
    s = a.abs() >= p90.cuda(); w = ~s
    if mode == 'T': return a
    if mode == 'Z': return a * s
    if mode == 'S': return torch.where(s, a, torch.where(a >= 0, mpos.cuda(), mneg.cuda()))
    Wt, mu, sd, ym = W[mode]; F = feats(mode, a, x, s) if mode == 'R' else torch.relu(x @ RP.cuda()); pred = ((F - mu) / sd) @ Wt + ym
    return torch.where(s, a, pred)
Ae = torch.cat(Ae); Xe = torch.cat(Xe); res = {}
with torch.no_grad():
    o = Ae @ Wout + bout; oc = o - o.mean(-1, keepdim=True); zt = sae.encode(oc); rate = (zt > 0).float().mean(0); lat = torch.argsort(rate, descending=True)[:3000]
    for mode in ('T', 'R', 'P', 'S', 'Z'):
        a2 = replace(mode, Ae, Xe); o2 = a2 @ Wout + bout; z2 = sae.encode(o2 - o2.mean(-1, keepdim=True))
        zt_, z2_ = zt[:, lat], z2[:, lat]; zc, z2c = zt_ - zt_.mean(0), z2_ - z2_.mean(0)
        r = (zc * z2c).sum(0) / (zc.norm(dim=0) * z2c.norm(dim=0) + 1e-9)
        ft, f2 = zt_ > 0, z2_ > 0; tp = (ft & f2).sum(0).float(); f1 = 2 * tp / (ft.sum(0) + f2.sum(0)).clamp_min(1)
        res[mode] = dict(latent_r=float(r.median()), firing_f1=float(f1.median()), weak_R2=float(1 - ((a2 - Ae) * (Ae.abs() < p90.cuda())).pow(2).sum() / ((Ae * (Ae.abs() < p90.cuda())) - (Ae * (Ae.abs() < p90.cuda())).mean(0)).pow(2).sum()))
        print(mode, res[mode], flush=True)
# causal dCE of each replacement on the held-out rows
def run(mode):
    def hk(mod, a):
        x = a[0]; v = x[:, 8:]; sh = v.shape; vv = v.reshape(-1, 3072).float(); xx = cap['x'][:, 8:].reshape(-1, 768).float()
        x = x.clone(); x[:, 8:] = replace(mode, vv, xx).reshape(sh).to(x.dtype); return (x,) + tuple(a[1:])
    hx = m.transformer.h[L].ln_2.register_forward_hook(lambda mod, a, o: cap.__setitem__('x', o.detach())); hh = mlp.c_proj.register_forward_pre_hook(hk) if mode != 'T' else None; Ls = []
    with torch.no_grad():
        for b in range(0, 50, 10):
            x = ev[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    hx.remove(); hh and hh.remove(); return float(np.mean(Ls))
ce = {k: run(k) for k in ('T', 'R', 'P', 'S', 'Z')}; d = {k: ce[k] - ce['T'] for k in ce}
out = dict(latents=res, ce=ce, dCE=d, T4=bool(res['R']['latent_r'] >= .9 and d['R'] <= .5 * d['S']), T4_rejected=bool(abs(res['R']['latent_r'] - res['S']['latent_r']) < .03))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(H, f'w17_gpt2_L{L}.json'), 'w'), indent=1)
