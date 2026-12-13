import os, json, re, numpy as np, torch, glob, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False); L = 6
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
lines = pd.read_parquet(f)['text'].tolist()[:200000]; docs, cur = [], []
for t in lines:
    if re.match(r'^ = [^=].* = \n?$', t):
        if cur: docs.append(''.join(cur))
        cur = [t]
    else: cur.append(t)
docs = [d for d in docs if len(tok(d)['input_ids']) >= 4 * 128 + 10][:40]; assert len(docs) == 40
seqs, did = [], []
for k, d in enumerate(docs):
    ids = tok(d)['input_ids']
    for j in range(4): seqs.append(ids[j * 128:(j + 1) * 128]); did.append(k)
seqs = torch.tensor(seqs); did = torch.tensor(did)
blk = m.transformer.h[L]; S = {}
blk.mlp.c_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0])); blk.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0]))
Hs, Rs = [], []
for b in range(0, 160, 20): m(seqs[b:b + 20]); Hs.append(S['h']); Rs.append(S['r'])
Hh, R = torch.cat(Hs), torch.cat(Rs)                       # 160 x 128 x d
p90 = torch.quantile(Hh.reshape(-1, 3072)[torch.randperm(160 * 128)[:20000]].abs(), .9, 0); q = Hh.abs() < p90
FE = {'murmur_bits': torch.sign(Hh) * q, 'loud_only': Hh * ~q, 'residual': R}
# targets
pos = torch.arange(128).expand(160, 128).float(); doc = did[:, None].expand(160, 128)
top = torch.bincount(seqs.reshape(-1), minlength=len(tok)).topk(50).indices; lut = torch.full((len(tok),), -1); lut[top] = torch.arange(50)
lag = {k: torch.cat([torch.full((160, k), -1), lut[seqs[:, :-k]]], 1) for k in (2, 4)}
txt_open = torch.zeros(160, 128, dtype=torch.long)
for i in range(160):
    depth = 0
    for t in range(128):
        s_ = tok.decode([int(seqs[i, t])]); depth = max(0, depth + s_.count('(') - s_.count(')')); txt_open[i, t] = int(depth > 0)
mask_t = torch.zeros(160, 128, dtype=torch.bool); mask_t[:, 8:] = True
tr_seq = torch.tensor([j % 4 != 3 for j in range(160)]); te_seq = ~tr_seq          # hold out the 4th sequence of every document
def fit_cls(X, y, ncls):
    tr = (tr_seq[:, None] & mask_t & (y >= 0)).reshape(-1); te = (te_seq[:, None] & mask_t & (y >= 0)).reshape(-1)
    Xf = X.reshape(-1, X.shape[-1]).float(); mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6; Xf = (Xf - mu) / sd; yf = y.reshape(-1)
    W = torch.zeros(Xf.shape[1], ncls, requires_grad=True); b = torch.zeros(ncls, requires_grad=True); opt = torch.optim.Adam([W, b], 1e-2)
    with torch.enable_grad():
        for _ in range(300):
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xf[tr] @ W + b, yf[tr]) + 1e-3 * W.pow(2).sum(); loss.backward(); opt.step()
    return float(((Xf[te] @ W + b).argmax(1) == yf[te]).float().mean())
def fit_reg(X, y):
    tr = (tr_seq[:, None] & mask_t).reshape(-1); te = (te_seq[:, None] & mask_t).reshape(-1)
    Xf = X.reshape(-1, X.shape[-1]).float(); Xf = torch.cat([Xf, torch.ones(Xf.shape[0], 1)], 1); yf = y.reshape(-1)
    A = torch.linalg.solve(Xf[tr].T @ Xf[tr] + 10 * torch.eye(Xf.shape[1]), Xf[tr].T @ yf[tr]); pr = Xf[te] @ A
    return float(1 - (pr - yf[te]).pow(2).sum() / (yf[te] - yf[te].mean()).pow(2).sum())
res = {}
for k, X in FE.items():
    res[k] = dict(document_acc=fit_cls(X, doc, 40), position_R2=fit_reg(X, pos), lag2_acc=fit_cls(X, lag[2], 50), lag4_acc=fit_cls(X, lag[4], 50), in_bracket_acc=fit_cls(X, txt_open, 2))
    print(k, json.dumps({a: round(v, 3) for a, v in res[k].items()}), flush=True)
res['chance'] = dict(document=1 / 40, in_bracket=float(1 - txt_open[te_seq][:, 8:].float().mean()))
mb, ld = res['murmur_bits'], res['loud_only']; res['H_CTX'] = bool(mb['document_acc'] >= ld['document_acc'] and mb['lag2_acc'] >= ld['lag2_acc'] and mb['lag4_acc'] >= ld['lag4_acc'])
print(json.dumps(res['chance']), res['H_CTX']); json.dump(res, open(os.path.join(H, 'q2_gpt2_L6.json'), 'w'), indent=1)
