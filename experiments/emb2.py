import os, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_num_threads(6)
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); S = {}
for L in (6, 10): m.transformer.h[L].ln_2.register_forward_pre_hook(lambda mod, a, L=L: S.__setitem__(L, a[0].detach()))
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:300 * 128]).view(300, 128)
E = m.transformer.wte.weight.detach(); P = m.transformer.wpe.weight.detach(); T0 = 16
def ordered(s):
    e = E[s]; return torch.cat([e[T0 - k:128 - k] for k in range(16)] + [P[T0:128]], 1)
def bag(s):
    e = E[s]; feats = [e[T0:], e[T0 - 1:-1], e[T0 - 2:-2], e[T0 - 3:-3], P[T0:128]]
    cs = e.cumsum(0) / torch.arange(1, 129)[:, None]; feats.append(cs[T0:])
    for lam in (.5, .9, .98):
        d = torch.zeros_like(e); acc = torch.zeros(768)
        for t in range(128): acc = lam * acc + e[t]; d[t] = acc * (1 - lam)
        feats.append(d[T0:])
    return torch.cat(feats, 1)
X, XO, R = [], [], {L: [] for L in (6, 10)}
with torch.no_grad():
    for b in range(0, 300, 20):
        m(seqs[b:b + 20])
        for L in (6, 10): R[L].append(S[L][:, T0:].reshape(-1, 768))
        X += [bag(s) for s in seqs[b:b + 20]]; XO += [ordered(s) for s in seqs[b:b + 20]]
X = torch.cat(X); seq_id = torch.arange(X.shape[0]) // (128 - T0); te = seq_id >= 240; tr = ~te; print('X', X.shape, flush=True)
mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6); Xn = (X - mu) / sd
XO = torch.cat(XO); mo, so = XO[tr].mean(0), XO[tr].std(0).clamp_min(1e-6); XOn = (XO - mo) / so; XB = torch.cat([XOn, Xn], 1)
def ridge_scores(Xin, Y, lam=100.):
    Xt = Xin[tr]; m_ = Xt.mean(0); Xt = Xt - m_; W = torch.linalg.solve(Xt.T @ Xt + lam * torch.eye(Xt.shape[1]), Xt.T @ (Y[tr] - Y[tr].mean(0))); return (Xin[te] - m_) @ W
def mlp_scores(Xin, Y, depth=1):
    torch.manual_seed(0); lay = [torch.nn.Linear(Xin.shape[1], 1024), torch.nn.GELU()] + [torch.nn.Linear(1024, 1024), torch.nn.GELU()] * (depth - 1) + [torch.nn.Linear(1024, Y.shape[1])]; net = torch.nn.Sequential(*lay); opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt, Yt = Xin[tr], Y[tr]
    for ep in range(6):
        perm = torch.randperm(Xt.shape[0])
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]; loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]), Yt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return net(Xin[te])
def aucs(Sc, Y):
    out = []
    for j in range(Y.shape[1]):
        y = Y[te, j].numpy()
        if 0 < y.mean() < 1: out.append(roc_auc_score(y, Sc[:, j].detach().numpy()))
    return np.array(out)
res = {}
for L in (10, 6):
    sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{L}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
    Rl = torch.cat(R[L])
    with torch.no_grad(): Z = torch.cat([(sae.encode(Rl[i:i + 4096]) > 0).float() for i in range(0, Rl.shape[0], 4096)])
    fr = Z[tr].mean(0); cand = ((fr > .005) & (fr < .2)).nonzero()[:, 0]; sel = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(L))[:500]]; Y = Z[:, sel]
    a1 = aucs(mlp_scores(Xn, Y), Y); a_ord = aucs(mlp_scores(XOn, Y), Y); a_deep = aucs(mlp_scores(Xn, Y, 2), Y); a_both = aucs(mlp_scores(XB, Y, 2), Y)
    res[L] = {nm: dict(median=float(np.median(a)), frac_ge_90=float((a >= .9).mean()), n=len(a)) for nm, a in (('mlp_bag_rerun', a1), ('ordered16_mlp', a_ord), ('bag_mlp2', a_deep), ('ordered16_plus_bag_mlp2', a_both))}
    print('L', L, json.dumps(res[L]), flush=True)
json.dump(res, open(os.path.join(H, 'emb2_gpt2.json'), 'w'), indent=1)
