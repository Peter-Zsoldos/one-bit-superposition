import os, json, glob, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); L, LT = 6, 10
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); torch.set_grad_enabled(False)
sae = SAE.from_pretrained('gpt2-small-resid-mid-v5-32k', f'blocks.{LT}.hook_resid_mid', device='cpu'); sae = (sae[0] if isinstance(sae, tuple) else sae).eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; ids = torch.tensor(tok(RAW)['input_ids'][:400 * 128]).view(400, 128)
S = {}; bl = m.transformer.h
bl[L].mlp.act.register_forward_hook(lambda mod, a, o: S.__setitem__('h', o)); bl[LT].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0]))
Hh, A = [], []
for b in range(0, 400, 20):
    m(ids[b:b + 20]); Hh.append(S['h'][:, 8:].half()); A.append((sae.encode(S['r'][:, 8:].reshape(-1, 768)) > 0).view(20, 120, -1).to_sparse() if False else (sae.encode(S['r'][:, 8:].reshape(-1, 768)) > 0).view(20, 120, -1))
Hh = torch.cat(Hh).float(); A = torch.cat(A)                      # [seq, 120, 3072], [seq, 120, 32k]
ntr = 280; p90 = Hh[:ntr].abs().reshape(-1, 3072).quantile(.9, 0); loud = Hh > p90; bits = torch.where(loud, torch.full_like(Hh, .5), (Hh >= 0).float())
freq = A[:ntr].float().mean((0, 1)); cand = torch.nonzero((freq > .01) & (freq < .2)).squeeze(1); feats = cand[torch.randperm(len(cand))[:300]]
Af = A[:, :, feats].float()                                       # [seq, 120, 300]
# relatedness: lift of feature active within +-8 tokens of neuron loud firing (train seqs)
k = torch.ones(1, 1, 17)
near = torch.nn.functional.conv1d(Af[:ntr].permute(0, 2, 1).reshape(-1, 1, 120), k, padding=8).reshape(ntr, 300, 120).permute(0, 2, 1) > 0   # feature active nearby
Ld = loud[:ntr].reshape(-1, 3072).float(); Nr = near.reshape(-1, 300).float()
p_near_given_loud = (Ld.T @ Nr) / Ld.sum(0)[:, None].clamp_min(1); base = Nr.mean(0)[None]; R = torch.log((p_near_given_loud + 1e-4) / (base + 1e-4))   # [3072, 300]
Xtr, Xte = bits[:ntr].reshape(-1, 3072).float().numpy(), bits[ntr:].reshape(-1, 3072).float().numpy()
Ytr, Yte = Af[:ntr].reshape(-1, 300).numpy(), Af[ntr:].reshape(-1, 300).numpy()
sub = np.random.choice(len(Xtr), 20000, replace=False)
res = dict(top=[], rnd=[], bot=[], rho=[])
for j in range(300):
    y, yt = Ytr[sub, j], Yte[:, j]
    if y.sum() < 30 or yt.sum() < 30: continue
    order = torch.argsort(R[:, j], descending=True).numpy()
    for name, idx in (('top', order[:64]), ('rnd', np.random.choice(3072, 64, replace=False)), ('bot', order[-64:])):
        clf = LogisticRegression(max_iter=300, C=1.0).fit(Xtr[sub][:, idx], y); res[name].append(roc_auc_score(yt, clf.predict_proba(Xte[:, idx])[:, 1]))
    sb = np.array([abs(roc_auc_score(yt, Xte[:, i]) - .5) if 0 < Xte[:, i].mean() < 1 else 0 for i in range(0, 3072, 4)])
    res['rho'].append(spearmanr(sb, R[::4, j].numpy()).correlation)
out = {k: float(np.nanmedian(v)) for k, v in res.items()}; out['n_feats'] = len(res['top']); out['top_minus_rnd'] = out['top'] - out['rnd']
print(json.dumps(out), flush=True); json.dump(out, open(os.path.join(H, 'y5q_gpt2.json'), 'w'), indent=1)
