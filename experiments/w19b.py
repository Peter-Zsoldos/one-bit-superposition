import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000])['input_ids']; seqs = torch.tensor(ids[:400 * 128]).view(400, 128)
mlp = m.transformer.h[L].mlp; cap = {}
def hk(mod, a):
    x = a[0].detach().clone().requires_grad_(True); cap['a'] = x; return (x,) + tuple(a[1:])
h = mlp.c_proj.register_forward_pre_hook(hk); A, G = [], []
for b in range(0, 300, 5):
    x = seqs[b:b + 5].cuda(); lg = m(x).logits.float()[:, 8:-1]
    loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='sum'); g, = torch.autograd.grad(loss, cap['a'])
    A.append(cap['a'][:, 8:].reshape(-1, 3072).detach().float().cpu()); G.append(g[:, 8:].reshape(-1, 3072).float().cpu())
h.remove(); A = torch.cat(A); G = torch.cat(G); N = A.shape[0]; print('tokens', N, flush=True)
p90 = torch.quantile(A[:20000].abs(), .9, 0); weak = A.abs() < p90
pos = (A >= 0) & weak; neg = (A < 0) & weak
mpos = (A * pos).sum(0) / pos.sum(0).clamp_min(1); mneg = (A * neg).sum(0) / neg.sum(0).clamp_min(1)
R = (A - torch.where(A >= 0, mpos, mneg)) * weak; Gw = G * weak
with torch.no_grad():
    C = (R.T @ R).cuda() / N; ev, Vv = torch.linalg.eigh(C); Vv = Vv[:, ev.argsort(descending=True)]
    F = (Gw.T @ Gw).cuda() / N; ef, Vf = torch.linalg.eigh(F); Vf = Vf[:, ef.argsort(descending=True)]
    Vr = torch.linalg.qr(torch.randn(3072, 1024, device='cuda'))[0]
    evc, Uc = torch.linalg.eigh(C); Cs = Uc @ torch.diag(evc.clamp_min(0).sqrt()) @ Uc.T
    Mm = Cs @ F @ Cs; em, Um = torch.linalg.eigh(Mm); Um = Um[:, em.argsort(descending=True)]
    Vfc = torch.linalg.qr(Cs @ Um[:, :1024])[0]
del A, G, R, Gw
mp, mn, P90 = mpos.cuda(), mneg.cuda(), p90.cuda()
def run(B):
    def hk2(mod, a):
        x = a[0]; v = x[:, 8:]; sh = v.shape; vv = v.reshape(-1, 3072).float(); w = vv.abs() < P90
        sm = torch.where(vv >= 0, mp, mn); r = (vv - sm) * w; back = (r @ B) @ B.T if B is not None else 0
        nv = torch.where(w, sm + back, vv) if B is not None else torch.where(w, sm, vv)
        x = x.clone(); x[:, 8:] = nv.reshape(sh).to(x.dtype); return (x,) + tuple(a[1:])
    hh = mlp.c_proj.register_forward_pre_hook(hk2) if B is not False else None; Ls = []
    with torch.no_grad():
        for b in range(300, 400, 10):
            x = seqs[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    hh and hh.remove(); return float(np.mean(Ls))
base = run(False); dS = run(None) - base; res = dict(base=base, dCE_S=dS)
for nm, V in (('FC', Vfc), ('F', Vf), ('V', Vv)):
    res[nm] = {}
    for k in (4, 16, 64, 256, 1024):
        d = run(V[:, :k]) - base; res[nm][k] = dict(dCE=d, recovery=(dS - d) / dS); print(nm, k, round(d, 4), round((dS - d) / dS, 3), flush=True)
def kneed(nm, thr=.8):
    for k in (4, 16, 64, 256, 1024):
        if res[nm][k]['recovery'] >= thr: return k
    return 4096
res['k80'] = {nm: kneed(nm) for nm in ('FC', 'F', 'V')}
res['two_channel_weak'] = bool(res['k80']['FC'] <= 64); res['rejected'] = bool(res['k80']['FC'] >= 256)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w19b_gpt2_L{L}.json'), 'w'), indent=1)
