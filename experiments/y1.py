import os, json, glob, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(6); torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); L, L2 = 6, 8
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').eval(); torch.set_grad_enabled(False)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:3_000_000]; ids = torch.tensor(tok(RAW)['input_ids'][:420 * 128]).view(420, 128)
S = {}; bl = m.transformer.h
hk = [bl[L].ln_2.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0])), bl[L].mlp.act.register_forward_hook(lambda mod, a, o: S.__setitem__('h', o)),
      bl[L2].mlp.c_fc.register_forward_hook(lambda mod, a, o: S.__setitem__('z2', o))]
R, Hh, Z2, NX = [], [], [], []
for b in range(0, 420, 20):
    x = ids[b:b + 20]; m(x); R.append(S['r'][:, 8:-1].reshape(-1, 768)); Hh.append(S['h'][:, 8:-1].reshape(-1, 3072)); Z2.append(S['z2'][:, 8:-1].reshape(-1, 3072)); NX.append(x[:, 9:].reshape(-1))
R, Hh, Z2, NX = map(torch.cat, (R, Hh, Z2, NX)); N = R.shape[0]; tr, va, te = slice(0, int(.6 * N)), slice(int(.6 * N), int(.7 * N)), slice(int(.7 * N), N)
p90 = Hh[tr].abs().quantile(.9, 0); bits = (Hh >= 0).float(); loud = torch.where(Hh.abs() >= p90, Hh, torch.zeros_like(Hh))
G = torch.randn(768, 3072); rbits = ((R - R[tr].mean(0)) @ G >= 0).float()
nidx = torch.randperm(3072)[:500]; t2 = Z2[:, nidx] > Z2[tr][:, nidx].quantile(.9, 0)
top = torch.bincount(NX[tr], minlength=50257).argsort(descending=True)[:100]; tn = NX[:, None] == top[None]
def probe(X, Y):
    X = (X - X[tr].mean(0)) / X[tr].std(0).clamp_min(1e-4); Y = Y.float()
    torch.set_grad_enabled(True); lin = torch.nn.Linear(X.shape[1], Y.shape[1]); opt = torch.optim.Adam(lin.parameters(), 2e-3, weight_decay=1e-4); best, bw = 1e9, None
    for ep in range(400):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(X[tr]), Y[tr]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 20 == 19:
            with torch.no_grad(): v = float(torch.nn.functional.binary_cross_entropy_with_logits(lin(X[va]), Y[va]))
            if v < best: best, bw = v, {k: t.clone() for k, t in lin.state_dict().items()}
    torch.set_grad_enabled(False); lin.load_state_dict(bw); P = lin(X[te]); Yt = Y[te]
    au = [roc_auc_score(Yt[:, j].numpy(), P[:, j].numpy()) for j in range(Y.shape[1]) if 20 < Yt[:, j].sum() < len(Yt) - 20]
    return float(np.median(au))
res = {}
for tname, Y in (('later_neurons', t2), ('next_token', tn)):
    r = {'resid': probe(R, Y), 'resid+quiet_bits': probe(torch.cat([R, bits], 1), Y), 'resid+random_bits': probe(torch.cat([R, rbits], 1), Y), 'resid+loud': probe(torch.cat([R, loud], 1), Y)}
    r['gain_quiet'] = r['resid+quiet_bits'] - r['resid']; r['gain_random'] = r['resid+random_bits'] - r['resid']; r['gain_loud'] = r['resid+loud'] - r['resid']
    res[tname] = r; print(tname, {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(res, open(os.path.join(H, 'y1_gpt2.json'), 'w'), indent=1)
