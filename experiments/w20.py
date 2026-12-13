import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000])['input_ids']; seqs = torch.tensor(ids[:400 * 128]).view(400, 128)
mlp = m.transformer.h[L].mlp; cap = {}
def hk(mod, a):
    x = a[0].detach().clone().requires_grad_(True); cap['a'] = x; return (x,) + tuple(a[1:])
h = mlp.c_proj.register_forward_pre_hook(hk); A, G, ENT, LOSS = [], [], [], []
for b in range(0, 300, 5):
    x = seqs[b:b + 5].cuda(); lg = m(x).logits.float()[:, 8:-1]
    loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='sum'); g, = torch.autograd.grad(loss, cap['a'])
    A.append(cap['a'][:, 8:-1].reshape(-1, 3072).detach().float().cpu()); G.append(g[:, 8:-1].reshape(-1, 3072).float().cpu())
    with torch.no_grad():
        lp = torch.log_softmax(lg.detach(), -1); ENT.append(-(lp.exp() * lp).sum(-1).reshape(-1).cpu()); LOSS.append(torch.nn.functional.nll_loss(lp.reshape(-1, lp.shape[-1]), x[:, 9:].reshape(-1), reduction='none').cpu())
h.remove(); A = torch.cat(A); G = torch.cat(G); N = A.shape[0]; print('tokens', N, flush=True)
p90 = torch.quantile(A[:20000].abs(), .9, 0); weak = A.abs() < p90
pos = (A >= 0) & weak; neg = (A < 0) & weak
mpos = (A * pos).sum(0) / pos.sum(0).clamp_min(1); mneg = (A * neg).sum(0) / neg.sum(0).clamp_min(1)
R = (A - torch.where(A >= 0, mpos, mneg)) * weak; Gw = G * weak
with torch.no_grad():
    C = (R.T @ R).cuda() / N; ev, Vv = torch.linalg.eigh(C); Vv = Vv[:, ev.argsort(descending=True)]
    F = (Gw.T @ Gw).cuda() / N; ef, Vf = torch.linalg.eigh(F); Vf = Vf[:, ef.argsort(descending=True)]
    Vr = torch.linalg.qr(torch.randn(3072, 1024, device='cuda'))[0]

from scipy.stats import spearmanr
ENT = torch.cat(ENT).numpy(); LOSS = torch.cat(LOSS).numpy()
ids_ = seqs[:300, 8:127].reshape(-1); pos = torch.arange(8, 127).repeat(300).numpy()
freq = torch.bincount(torch.tensor(ids), minlength=50257).float(); lf = torch.log1p(freq[ids_]).numpy()
toks = [tok.decode([int(t)]) for t in ids_[:N]]
punct = np.array([1.0 if (t.strip() == '' or not any(c.isalnum() for c in t)) else 0.0 for t in toks]); tlen = np.array([len(t.strip()) for t in toks], float)
nstrong = (~weak).sum(1).float().numpy()
props = dict(position=pos[:N], log_freq=lf[:N], punct=punct, tok_len=tlen, n_strong=nstrong, next_entropy=ENT[:N], loss=LOSS[:N])
out = {}
for i in range(8):
    v = Vf[:, i].cpu(); pr = float(v.pow(2).sum() ** 2 / v.pow(4).sum()); proj = (R @ v).numpy()
    rho = {k: float(spearmanr(proj, val)[0]) for k, val in props.items()}
    top = np.argsort(-np.abs(proj))[:15]; ctx = [repr(tok.decode(ids_[max(0, j - 4):j + 1].tolist()))[-40:] for j in top]
    out[f'dir{i}'] = dict(eig=float(ef[ef.argsort(descending=True)][i]), participation_neurons=pr, rho=rho, top_contexts=ctx)
    print(i, round(pr), {k: round(v_, 2) for k, v_ in rho.items()}, ctx[:5], flush=True)
json.dump(out, open(os.path.join(H, f'w20_gpt2_L{L}.json'), 'w'), indent=1)
