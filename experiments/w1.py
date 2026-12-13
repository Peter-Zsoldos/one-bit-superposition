import os, sys, json, time, numpy as np, torch, warnings
warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd, glob
H = os.path.dirname(os.path.abspath(__file__)); R = np.random.default_rng(0)
NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; NSEQ, T, NNEU, NPOS, WIN = int(os.environ.get('NSEQ', 6000)), 128, 150, 48, 32
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).cuda().eval()
def downproj(L):
    for path in ('transformer.h.{L}.mlp.c_proj', 'model.layers.{L}.mlp.down_proj', 'gpt_neox.layers.{L}.mlp.dense_4h_to_h'):
        try: return m.get_submodule(path.format(L=L))
        except AttributeError: pass
nl = m.config.num_hidden_layers; L = nl // 2; dp = downproj(L); width = dp.weight.shape[1] if 'Conv1D' not in type(dp).__name__ else dp.weight.shape[0]
signed = 'qwen' in NAME.lower() or 'llama' in NAME.lower()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
text = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:200000] if t.strip())
ids = tok(text[:9_000_000])['input_ids']; seqs = torch.tensor(ids[: NSEQ * T]).view(NSEQ, T)
# neuron-signs
cand = R.choice(width, NNEU * 2, replace=False); signs = [(int(n), s) for n in cand for s in ((1, -1) if signed else (1,))]
R.shuffle(signs); signs = signs[: NNEU * (2 if signed else 1)]
NI = sorted(set(n for n, _ in signs)); col = {n: i for i, n in enumerate(NI)}
cap = {}
def grab(mod, a): cap['a'] = a[0][..., NI].detach().float().cpu()
hk = dp.register_forward_pre_hook(grab); A = []
with torch.no_grad():
    for b in range(0, NSEQ, 16): m(seqs[b:b + 16].cuda()); A.append(cap['a'].half())
hk.remove(); A = torch.cat(A).float().numpy()   # NSEQ x T x len(NI)
print(TAG, 'layer', L, 'width', width, 'acts', A.shape, flush=True)
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda')
def window(s, p): return tok.decode(seqs[s, max(0, p - WIN + 1): p + 1])
VALIDP = np.arange(T) >= 8
rand_pos = [(int(R.integers(NSEQ)), int(R.integers(8, T))) for _ in range(400)]
E_rand = emb.encode([window(s, p) for s, p in rand_pos], batch_size=128, normalize_embeddings=True)
BANDS = {'TOP': (99.9, 100), 'STRONG': (99, 99.9), 'MID': (90, 99), 'WEAK': (50, 90)}
def kl_ablate(n, pos, val=0.):
    out = []
    for i in range(0, len(pos), 16):
        ch = pos[i:i + 16]; x = seqs[[s for s, _ in ch]].cuda(); P = torch.tensor([p for _, p in ch])
        with torch.no_grad():
            lc = torch.log_softmax(m(x).logits.float()[torch.arange(len(ch)), P], -1)
            def zero(mod, a, P=P):
                h = a[0].clone(); h[torch.arange(len(ch)), P, n] = val; return (h,) + tuple(a[1:])
            hk = dp.register_forward_pre_hook(zero); la = torch.log_softmax(m(x).logits.float()[torch.arange(len(ch)), P], -1); hk.remove()
        out += (lc.exp() * (lc - la)).sum(-1).clamp_min(0).tolist()
    return np.array(out)
res = []; skipped = []; t0 = time.time()
for q, (n, sg) in enumerate(signs):
    a = A[:, :, col[n]] * sg; a[:, ~VALIDP] = -np.inf; pos_mask = a > 0
    if pos_mask.sum() < 2000: skipped.append((n, sg, 'fires')); continue
    v = a[pos_mask]; qs = {b: np.percentile(v, lo) for b, (lo, hi) in BANDS.items()}; qhi = {b: np.percentile(v, hi) if hi < 100 else np.inf for b, (lo, hi) in BANDS.items()}
    r = dict(neuron=n, sign=sg, nfire=int(pos_mask.sum()), frac_fire=float(pos_mask.mean()), bands={})
    top_all = np.argwhere((a >= qs['TOP'])); top_all = top_all[R.permutation(len(top_all))]; top_idx = top_all[:60]; top_eval = top_all[60:60 + NPOS]
    E_top = emb.encode([window(s, p) for s, p in top_idx], batch_size=128, normalize_embeddings=True)
    c_top = E_top[:40].mean(0); c_top /= np.linalg.norm(c_top)
    thr = np.quantile(E_rand @ c_top, .9); top_toks = set(pd.Series([int(seqs[s, p]) for s, p in top_idx]).value_counts().index[:20])
    self_rel = float((E_top[40:] @ c_top).mean()); null_rel = float((E_rand @ c_top).mean())
    rnd_rel = ((E_rand @ c_top) > thr) | np.array([int(seqs[s_, p_]) in top_toks for s_, p_ in rand_pos]); r['rand_frac_related'] = float(rnd_rel.mean())
    for b, (lo, hi) in BANDS.items():
        idx = top_eval if b == 'TOP' else np.argwhere((a >= qs[b]) & (a < qhi[b]))[R.permutation(int(((a >= qs[b]) & (a < qhi[b])).sum()))][:NPOS]
        if len(idx) < 20: skipped.append((n, sg, 'top')); break
        pos = [(int(s), int(p)) for s, p in idx]; E = emb.encode([window(s, p) for s, p in pos], batch_size=128, normalize_embeddings=True)
        sim = E @ c_top; rel_sem = sim > thr; rel_tok = np.array([int(seqs[s, p]) in top_toks for s, p in pos]); related = rel_sem | rel_tok
        bmean = float(np.mean([A[s_, p_, col[n]] for s_, p_ in pos])); kl = kl_ablate(n, pos, bmean); kl0 = kl_ablate(n, pos, 0.); freq = float(((a >= qs[b]) & (a < qhi[b])).mean())
        r['bands'][b] = dict(rel_norm=float((sim.mean() - null_rel) / max(self_rel - null_rel, 1e-6)), frac_related=float(related.mean()),
                             U=float(kl[~related].sum() / max(kl.sum(), 1e-12)), U0=float(kl0[~related].sum() / max(kl0.sum(), 1e-12)), mean_kl=float(kl.mean()), mean_kl0=float(kl0.mean()), freq=freq, mass=float(kl.mean() * freq))
    if len(r['bands']) < 4: continue
    tot = sum(v['mass'] for v in r['bands'].values()); [v.__setitem__('mass_share', v['mass'] / max(tot, 1e-12)) for v in r['bands'].values()]
    res.append(r)
    if len(res) % 20 == 0: print(TAG, len(res), 'neuron-signs %.0fs' % (time.time() - t0), flush=True)
    json.dump(dict(model=TAG, layer=L, res=res), open(os.path.join(H, f'w1_{TAG}.json'), 'w'))
def med(b, k): return float(np.median([r['bands'][b][k] for r in res]))
summ = {b: {k: med(b, k) for k in ('rel_norm', 'frac_related', 'U', 'U0', 'mean_kl', 'mean_kl0', 'mass_share')} for b in BANDS}
dU = np.array([r['bands']['WEAK']['U'] - r['bands']['TOP']['U'] for r in res])
summ['dU_weak_top'] = [float(np.median(dU)), float(np.quantile([np.median(R.choice(dU, len(dU))) for _ in range(1000)], .025)), float(np.quantile([np.median(R.choice(dU, len(dU))) for _ in range(1000)], .975))]
summ['rand_frac_related'] = float(np.median([r['rand_frac_related'] for r in res])); summ['verdict'] = 'PACK' if summ['dU_weak_top'][0] >= .2 and summ['WEAK']['mass_share'] >= .25 else ('CLEAN' if summ['dU_weak_top'][0] < .1 else 'MIXED')
print(TAG, json.dumps(summ, indent=0)); json.dump(dict(model=TAG, layer=L, res=res, summary=summ, skipped=skipped), open(os.path.join(H, f'w1_{TAG}.json'), 'w'))
