import os, sys, json, glob, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']; os.environ.pop('CORPUS', None)
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')].replace('.cuda()', ''))
torch.set_grad_enabled(False); torch.manual_seed(0); HUB = os.path.expanduser('~/.cache/huggingface/hub/')
T = {'wiki': None,
     'reviews': '\n\n'.join(pd.read_parquet(glob.glob(HUB + 'datasets--fancyzhx--yelp_polarity/snapshots/*/plain_text/test-00000-of-00001.parquet')[0])['text'].tolist()[:3000]),
     'french': '\n'.join(r['fr'] for r in pd.read_parquet(glob.glob(HUB + 'datasets--Helsinki-NLP--opus_books/snapshots/*/en-fr/train-00000-of-00001.parquet')[0])['translation'].tolist()[:8000]),
     'maths': '\n\n'.join(json.loads(l)['problem'] + '\n' + json.loads(l)['solution'] for l in open(glob.glob(HUB + 'datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl')[0], encoding='utf-8')),
     'code': '\n\n'.join(open(p, encoding='utf-8', errors='ignore').read() for p in sorted(glob.glob(os.path.join(H, '..', '**', '*.py'), recursive=True))[:400])}
X = {'wiki': seqs[100:160]}
for k, t in T.items():
    if t is not None: X[k] = torch.tensor(tok(t)['input_ids'][:60 * 128]).view(60, 128)
freq = torch.bincount(seqs[:100].reshape(-1), minlength=m.config.vocab_size).float() + 1
S = {}; hs = [d.register_forward_pre_hook(lambda mod, a, i=i: S.__setitem__(i, a[0].float())) for i, d in enumerate(downs)]
rows = []
for di, (k, x) in enumerate(X.items()):
    for b in range(0, 60, 20):
        lp = torch.log_softmax(m(x[b:b + 20]).logits.float(), -1); ent = -(lp.exp() * lp).sum(-1)[:, 8:-1]
        q = [S[i][:, 8:-1].abs() < st[i]['p90'].float() for i in range(len(downs))]
        mur = torch.stack([((S[i][:, 8:-1] > 0) & q[i]).float().sum(-1) / q[i].float().sum(-1).clamp(min=1) for i in range(len(downs))], -1)
        loud = torch.stack([(~q[i]).float().mean(-1) for i in range(len(downs))], -1)
        lf = torch.log(freq[x[b:b + 20, 8:-1]])
        for s_ in range(mur.shape[0]): rows.append((di, b + s_, mur[s_], loud[s_], ent[s_], lf[s_]))
D = torch.tensor([r[0] for r in rows for _ in range(r[2].shape[0])]); SEQ = torch.tensor([r[1] for r in rows for _ in range(r[2].shape[0])])
MUR = torch.cat([r[2] for r in rows]); LOUD = torch.cat([r[3] for r in rows]); ENT = torch.cat([r[4] for r in rows]); LF = torch.cat([r[5] for r in rows])
def resid(v, z):
    Z = torch.stack([z, torch.ones_like(z)], 1); return v - Z @ torch.linalg.lstsq(Z, v[:, None]).solution[:, 0]
res = {}
rho = []
for i in range(len(downs)): rho.append(float(spearmanr(resid(MUR[:, i], LF).numpy(), resid(ENT, LF).numpy()).correlation))
res['rho_entropy_per_layer'] = rho; res['rho_entropy_maxabs'] = float(max(rho, key=abs))
# entropy from all 12 numbers (held-out seqs >= 45)
tr, te = SEQ < 45, SEQ >= 45
def r2(Xf):
    Xf = torch.cat([Xf, LF[:, None], torch.ones(len(Xf), 1)], 1); A = torch.linalg.lstsq(Xf[tr], ENT[tr, None]).solution; p = (Xf[te] @ A)[:, 0]
    return float(1 - (p - ENT[te]).pow(2).sum() / (ENT[te] - ENT[te].mean()).pow(2).sum())
res['entropy_R2_murmur12+freq'] = r2(MUR); res['entropy_R2_loud12+freq'] = r2(LOUD); res['entropy_R2_freq_only'] = r2(torch.zeros(len(ENT), 0))
def acc(Xf):
    mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6; Xf = (Xf - mu) / sd; W = torch.zeros(Xf.shape[1], 5, requires_grad=True); b = torch.zeros(5, requires_grad=True); opt = torch.optim.Adam([W, b], 5e-2)
    with torch.enable_grad():
        for _ in range(400): opt.zero_grad(); l = torch.nn.functional.cross_entropy(Xf[tr] @ W + b, D[tr]); l.backward(); opt.step()
    return float(((Xf[te] @ W + b).argmax(1) == D[te]).float().mean())
res['domain_acc_murmur12'] = acc(MUR); res['domain_acc_loud12'] = acc(LOUD); res['domain_acc_both'] = acc(torch.cat([MUR, LOUD], 1))
res['supported'] = bool(abs(res['rho_entropy_maxabs']) >= .3 and res['domain_acc_murmur12'] >= .8 and res['domain_acc_murmur12'] >= res['domain_acc_loud12'])
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 'n3_gpt2.json'), 'w'), indent=1)
