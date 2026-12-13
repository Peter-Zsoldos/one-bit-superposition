import os, sys, json, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')].replace('.cuda()', ''))
torch.set_grad_enabled(False); torch.manual_seed(0); V = m.config.vocab_size; res = {}
FIT, TE = seqs[100:220], seqs[220:300]
def collect(L, X):
    S = []; hk = downs[L].register_forward_pre_hook(lambda mod, a: S.append(a[0].float()))
    for b in range(0, X.shape[0], 20): m(X[b:b + 20])
    hk.remove(); return torch.cat(S)                                     # n x 128 x 3072
def feats(Hh, X, nidx, ctrl, tab, base):
    q = Hh.abs() < st_p90; loud = (~q).float()[..., nidx]; bit = (torch.sign(Hh) * q)[..., nidx]; bitc = (torch.sign(Hh) * q)[..., ctrl]
    T = torch.arange(12, 127)
    tp = tab[X[:, T + 1]]                                                # n x len(T) x k : P(loud | next token)
    lg = torch.log(tp.clamp(1e-4, 1 - 1e-4) / (1 - tp.clamp(1e-4, 1 - 1e-4)))
    prev = torch.stack([loud[:, T - d] for d in range(4)], -1)          # own loud t..t-3
    ob = torch.stack([bit[:, T - d] for d in range(4)], -1).mean(-1, keepdim=True); cb = torch.stack([bitc[:, T - d] for d in range(4)], -1).mean(-1, keepdim=True)
    y = loud[:, T + 1]
    f = lambda *a: torch.cat([x.reshape(-1, len(nidx), x.shape[-1] if x.dim() == 4 else 1) for x in a], -1)
    base_ = f(lg[..., None], prev); return base_, f(lg[..., None], prev, ob), f(lg[..., None], prev, cb), y.reshape(-1, len(nidx))
def fitpred(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], Xtr.shape[2], requires_grad=True); b = torch.zeros(Xtr.shape[1], requires_grad=True); opt = torch.optim.Adam([W, b], 5e-2)
    with torch.enable_grad():
        for _ in range(200):
            opt.zero_grad(); z = (Xtr * W).sum(-1) + b; loss = torch.nn.functional.binary_cross_entropy_with_logits(z, ytr) + 1e-4 * W.pow(2).sum(); loss.backward(); opt.step()
    return ((Xte * W).sum(-1) + b).detach()
for L in (2, 6, 10):
    st_p90 = st[L]['p90'].float()
    Hf, Ht = collect(L, FIT), collect(L, TE)
    ok = torch.where(((Hf.abs() >= st_p90).float().mean((0, 1)) > .03))[0]; nidx = ok[torch.randperm(len(ok))[:600]]; ctrl = nidx[torch.randperm(len(nidx))]
    loud_f = (Hf.abs() >= st_p90).float()[..., nidx]; cnt = torch.zeros(V, len(nidx)); n_ = torch.zeros(V)
    cnt.index_add_(0, FIT.reshape(-1), loud_f.reshape(-1, len(nidx))); n_.index_add_(0, FIT.reshape(-1), torch.ones(FIT.numel()))
    base = loud_f.mean((0, 1)); tab = (cnt + 5 * base) / (n_[:, None] + 5)
    Bf, Of, Cf, yf = feats(Hf, FIT, nidx, ctrl, tab, base); Bt, Ot, Ct, yt = feats(Ht, TE, nidx, ctrl, tab, base)
    pb, po, pc = fitpred(Bf, yf, Bt), fitpred(Of, yf, Ot), fitpred(Cf, yf, Ct)
    dA, dC = [], []
    for j in range(len(nidx)):
        y_ = yt[:, j].numpy()
        if y_.sum() < 20 or y_.sum() > len(y_) - 20: continue
        a0 = roc_auc_score(y_, pb[:, j].numpy()); dA.append(roc_auc_score(y_, po[:, j].numpy()) - a0); dC.append(roc_auc_score(y_, pc[:, j].numpy()) - a0)
    r = dict(n=len(dA), dAUROC_own_median=float(np.median(dA)), dAUROC_ctrl_median=float(np.median(dC)), frac_own_gt_02=float(np.mean(np.array(dA) > .02)))
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
res['supported'] = sum(r['dAUROC_own_median'] >= .02 and r['dAUROC_own_median'] - r['dAUROC_ctrl_median'] >= .01 for r in res.values()) >= 2
print(res['supported']); json.dump(res, open(os.path.join(H, 'n1_gpt2.json'), 'w'), indent=1)
