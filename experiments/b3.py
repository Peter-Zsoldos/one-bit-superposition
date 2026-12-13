import os, glob, json, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = 'facebook/opt-125m'; torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000]
ids = tok(RAW, add_special_tokens=False)['input_ids']; seqs = torch.tensor(ids[:1300 * 128]).view(1300, 128)
seqs = torch.cat([torch.full((1300, 1), tok.bos_token_id), seqs[:, :127]], 1)
layers = m.model.decoder.layers; res = {}
for L in (2, 6, 10):
    fc2 = layers[L].fc2; S = {}
    hk = fc2.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].reshape(-1, 128, a[0].shape[-1])[:, 8:]))
    acc = []
    for b in range(0, 100, 20): m(seqs[b:b + 20]); acc.append(S['h'].reshape(-1, S['h'].shape[-1]))
    A = torch.cat(acc); p90 = torch.quantile(A[torch.randperm(A.shape[0])[:20000]], .9, 0)
    wk = A < p90; pos = wk & (A > 0)
    wmean = (A * wk).sum(0) / wk.sum(0).clamp(min=1); pmean = (A * pos).sum(0) / pos.sum(0).clamp(min=1)
    r = dict(frac_exact_zero=float((A == 0).float().mean()), frac_weak_positive=float(pos.float().mean()), p90_median=float(p90.median()))
    hk.remove(); MODE = {}
    def hook(mod, a):
        if not MODE: return None
        h = a[0]; w = h < p90; k = MODE['k']
        if k == 'zero': f_ = torch.zeros_like(h)
        elif k == 'mean': f_ = wmean.expand_as(h)
        elif k == 'onoff': f_ = torch.where(h > 0, pmean, torch.zeros_like(h))
        elif k == 'allpos': f_ = pmean.expand_as(h)
        return (torch.where(w, f_, h),)
    hk = fc2.register_forward_pre_hook(hook)
    EV = seqs[100:220]; LP0 = []
    for b in range(0, EV.shape[0], 20): LP0.append(torch.log_softmax(m(EV[b:b + 20]).logits[:, 8:-1], -1))
    for k in ('zero', 'mean', 'onoff', 'allpos'):
        MODE['k'] = k; t = 0.
        for j, b in enumerate(range(0, EV.shape[0], 20)):
            lp = torch.log_softmax(m(EV[b:b + 20]).logits[:, 8:-1], -1); t += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean())
        r[f'KL_{k}'] = t / len(LP0)
    MODE.clear(); hk.remove()
    r['rec_onoff_vs_zero'] = 1 - r['KL_onoff'] / r['KL_zero']; r['rec_mean_vs_zero'] = 1 - r['KL_mean'] / r['KL_zero']
    # context fraction of the on/off bit (weak entries only), S1b-style: fit token table on 900 seqs, score 300 held-out, frequent tokens
    hk = fc2.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].reshape(-1, 128, a[0].shape[-1])[:, 8:]))
    B, T = [], []
    for b in range(220, 1300, 30): m(seqs[b:b + 30]); B.append(S['h'].reshape(-1, S['h'].shape[-1]).half()); T.append(seqs[b:b + 30, 8:].reshape(-1))
    hk.remove(); Hh = torch.cat(B).float(); Tk = torch.cat(T); n_fit = int(Hh.shape[0] * .75)
    W = Hh < p90; Y = (Hh > 0).float(); cnt = torch.bincount(Tk[:n_fit], minlength=len(tok)); ok = cnt[Tk] >= 100
    fr = []
    for n in torch.randperm(Hh.shape[1])[:600].tolist():
        w = W[:, n]; y = Y[:, n]; fit = w.clone(); fit[n_fit:] = False; te = w.clone(); te[:n_fit] = False; te &= ok
        if te.sum() < 500: continue
        p0 = y[fit].mean().clamp(1e-3, 1 - 1e-3)
        if not (.05 < p0 < .95): continue
        s1 = torch.zeros(len(tok)).index_add_(0, Tk[fit], y[fit]); s0 = torch.zeros(len(tok)).index_add_(0, Tk[fit], torch.ones(int(fit.sum())))
        pt = ((s1 + .5 * p0 * 2) / (s0 + 1))[Tk[te]].clamp(1e-3, 1 - 1e-3); yt = y[te]
        def ce(p): return float(-(yt * torch.log(p) + (1 - yt) * torch.log(1 - p)).mean())
        fr.append(ce(pt) / ce(p0.expand_as(yt)))
    r['context_frac_median'] = float(np.median(fr)) if fr else None; r['n_neurons_ctx'] = len(fr)
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
res['pred_i'] = all(res[f'L{L}']['rec_onoff_vs_zero'] >= .75 for L in (2, 6, 10))
res['pred_ii'] = all((res[f'L{L}']['context_frac_median'] or 0) >= .5 for L in (6, 10))
print(res['pred_i'], res['pred_ii']); json.dump(res, open(os.path.join(H, 'b3_opt-125m.json'), 'w'), indent=1)
