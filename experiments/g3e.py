import os, json, glob, re, collections, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(6); np.random.seed(0)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from scipy.stats import spearmanr, rankdata
H = os.path.dirname(os.path.abspath(__file__))
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
TXT = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:200000] if t.strip())[:12_000_000]
cnt = collections.Counter(re.findall(r'(?<= )[a-z]{4,12}(?= )', TXT))
names = {'gpt2': 'gpt2', 'pythia': 'EleutherAI/pythia-160m', 'qwen': 'Qwen/Qwen2.5-1.5B-Instruct'}; toks = {k: AutoTokenizer.from_pretrained(v) for k, v in names.items()}
W = [w for w, c in cnt.most_common(6000) if c >= 50 and all(len(t.encode(' ' + w, add_special_tokens=False)) == 1 for t in toks.values())][:1500]
print('words', len(W), flush=True)
st = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); stt = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
with torch.no_grad():
    e = st(**stt(W, return_tensors='pt', padding=True)); msk = stt(W, return_tensors='pt', padding=True)['attention_mask'][..., None]
    S = (e.last_hidden_state * msk).sum(1) / msk.sum(1); S = torch.nn.functional.normalize(S, dim=-1); SEM = (S @ S.T).numpy()
REP = {}
for k, v in names.items():
    m = AutoModelForCausalLM.from_pretrained(v, torch_dtype=torch.float32).eval(); ids = [toks[k].encode(' ' + w, add_special_tokens=False)[0] for w in W]
    REP[f'emb_{k}'] = m.get_input_embeddings().weight[ids].detach().float()
    if k in ('gpt2', 'pythia'):
        tk = toks[k]; enc = torch.tensor(tk(TXT[:6_000_000])['input_ids'][:1200 * 128]).view(1200, 128); pos = {i: j for j, i in enumerate(ids)}
        layers = m.transformer.h if k == 'gpt2' else m.gpt_neox.layers; S_ = {}; hk = layers[6].register_forward_pre_hook(lambda mod, a: S_.__setitem__('r', a[0]))
        acc = torch.zeros(len(W), m.config.hidden_size); n = torch.zeros(len(W))
        with torch.no_grad():
            for b in range(0, 1200, 20):
                m(enc[b:b + 20]); r = S_['r']; x = enc[b:b + 20]
                for j in range(x.shape[0]):
                    for t in range(4, 128):
                        i = pos.get(int(x[j, t]))
                        if i is not None and n[i] < 100: acc[i] += r[j, t]; n[i] += 1
        hk.remove(); REP[f'ctx_{k}'] = acc / n.clamp_min(1)[:, None]; REP[f'ctx_{k}_n'] = n
    del m
keep = (REP['ctx_gpt2_n'] >= 10) & (REP['ctx_pythia_n'] >= 10)
def cosm(X): X = X - X.mean(0); X = torch.nn.functional.normalize(X, dim=-1); return (X @ X.T).numpy()
iu = np.triu_indices(len(W), 1); unrel = SEM[iu] < np.quantile(SEM[iu], .3); lf = np.log(np.array([cnt[w] for w in W]))
LF = (lf[:, None] + lf[None])[iu]; LF1 = np.minimum(lf[:, None], lf[None])[iu]; LF2 = np.maximum(lf[:, None], lf[None])[iu]
toks_all = re.findall(r"[a-z]+|[^a-z\s]", TXT.lower()); top = {w: i for i, (w, _) in enumerate(collections.Counter(toks_all).most_common(3000))}; wi = {w: i for i, w in enumerate(W)}
Lc = np.zeros((len(W), 3000), np.float32); Rc = np.zeros((len(W), 3000), np.float32)
for a_, b_, c_ in zip(toks_all, toks_all[1:], toks_all[2:]):
    i = wi.get(b_)
    if i is not None:
        if a_ in top: Lc[i, top[a_]] += 1
        if c_ in top: Rc[i, top[c_]] += 1
docs = [d for d in re.split(r'\n = [^=\n]+ = \n', TXT) if len(d) > 2000]; Dm = np.zeros((len(W), len(docs)), np.float32)
for di, d in enumerate(docs):
    for w_ in set(re.findall(r'[a-z]+', d.lower())):
        i_ = wi.get(w_)
        if i_ is not None: Dm[i_, di] = 1
Dm = Dm - Dm.mean(1, keepdims=True); Dm /= np.linalg.norm(Dm, axis=1, keepdims=True) + 1e-9; TOP = (Dm @ Dm.T)[iu]; print('docs', len(docs), flush=True)
import nltk
UT = ['NN', 'NNS', 'NNP', 'NNPS', 'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ', 'JJ', 'JJR', 'JJS', 'RB', 'RBR', 'IN', 'DT', 'PRP', 'PRP$', 'CD', 'CC', 'MD', 'WDT', 'WRB', 'TO', 'RP', 'EX', 'FW', 'UH', 'POS', 'SYM']; PP = np.zeros((len(W), len(UT)), np.float32)
for sent in re.split(r' \. |\n', TXT[:3_000_000]):
    ws = sent.split()
    if not ws or not any(w_ in wi for w_ in ws): continue
    for w_, t_ in nltk.pos_tag(ws):
        i_ = wi.get(w_)
        if i_ is not None and t_ in UT: PP[i_, UT.index(t_)] += 1
PP /= np.linalg.norm(PP, axis=1, keepdims=True) + 1e-9; POSS = (PP @ PP.T)[iu]; S2 = np.array([[a_[-2:] == b_[-2:] for b_ in W] for a_ in W], np.float32)[iu]; S3 = np.array([[a_[-3:] == b_[-3:] for b_ in W] for a_ in W], np.float32)[iu]; print('pos done', flush=True)
DV = np.concatenate([np.log1p(Lc), np.log1p(Rc)], 1); DV = DV - DV.mean(0); DV /= np.linalg.norm(DV, axis=1, keepdims=True) + 1e-9; DIST = (DV @ DV.T)[iu]
def partial(a, b, ctrl):
    ra, rb = rankdata(a), rankdata(b); C = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in ctrl])
    ea = ra - C @ np.linalg.lstsq(C, ra, rcond=None)[0]; eb = rb - C @ np.linalg.lstsq(C, rb, rcond=None)[0]; return float(np.corrcoef(ea, eb)[0, 1])
res = {}
C = {k: cosm(v)[iu] for k, v in REP.items() if not k.endswith('_n')}
kk = keep.numpy(); pk = (kk[:, None] & kk[None])[iu]
for a, b in (('emb_gpt2', 'emb_pythia'), ('emb_gpt2', 'emb_qwen'), ('emb_pythia', 'emb_qwen'), ('ctx_gpt2', 'ctx_pythia')):
    sel = unrel & (pk if a.startswith('ctx') else True); sel_all = (pk if a.startswith('ctx') else np.ones_like(unrel))
    res[f'{a}~{b}'] = dict(unrelated_partial=partial(C[a][sel], C[b][sel], [SEM[iu][sel], LF[sel]]), unrel_partial_usage=partial(C[a][sel], C[b][sel], [SEM[iu][sel], LF[sel], DIST[sel], LF1[sel], LF2[sel]]), unrel_partial_all=partial(C[a][sel], C[b][sel], [SEM[iu][sel], LF[sel], DIST[sel], LF1[sel], LF2[sel], TOP[sel]]), unrel_partial_all_pos=partial(C[a][sel], C[b][sel], [SEM[iu][sel], LF[sel], DIST[sel], LF1[sel], LF2[sel], TOP[sel], POSS[sel], S2[sel], S3[sel]]), suf_vs_a=float(spearmanr(S2[sel], C[a][sel]).correlation), pos_vs_a=float(spearmanr(POSS[sel], C[a][sel]).correlation), pos_vs_b=float(spearmanr(POSS[sel], C[b][sel]).correlation), unrel_freq_only=partial(C[a][sel], C[b][sel], [LF1[sel], LF2[sel]]), all_pairs_spearman=float(spearmanr(C[a][sel_all], C[b][sel_all]).correlation), n_unrel=int(sel.sum()))
    print(a, b, res[f'{a}~{b}'], flush=True)
sel = unrel & pk; ra = rankdata(C['ctx_gpt2'][sel]) + rankdata(C['ctx_pythia'][sel]); pairs = np.stack(iu, 1)[sel]; best = np.argsort(-ra)[:40]
res['top_pairs'] = [(W[pairs[b][0]], W[pairs[b][1]]) for b in best]; print(res['top_pairs'], flush=True)
res['n_words'] = len(W); res['n_ctx_words'] = int(keep.sum())
json.dump(res, open(os.path.join(H, 'g3e.json'), 'w'), indent=1)
