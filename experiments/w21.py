import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; REV = os.environ.get('REV'); TAG = NAME.split('/')[-1] + (f'_{REV}' if REV else '')
tok = AutoTokenizer.from_pretrained(NAME, revision=REV); BIG = any(k in NAME for k in ('Qwen', 'OLMo', 'xl', 'SmolLM', 'Llama', 'gemma'))
if os.environ.get('Q4'):
    from transformers import BitsAndBytesConfig
    m = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, device_map='cuda', quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)).eval(); TAG = TAG + '_q4'
else: m = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, torch_dtype=torch.bfloat16 if BIG else torch.float32).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_500_000]
FMT = os.environ.get('FMT', 'raw')
if FMT == 'detok':     # standard wikitext detokenisation (normal punctuation spacing)
    import re
    R = RAW.replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
    for p in (' ,', ' .', ' ;', ' :', ' !', ' ?', " 's", " n't", ' )', ' ]'): R = R.replace(p, p[1:])
    R = R.replace('( ', '(').replace('[ ', '[')
    R = re.sub(r'" (.*?) "', r'"\1"', R); RAW = R; TAG = TAG + '_detok'
TAG = TAG + ('' if os.environ.get('PCT', '.9') in ('.9', '0.9') else '_p' + os.environ['PCT']); ids = tok(RAW)['input_ids']; OFF = int(os.environ.get('SEQOFF', '0')); ids = ids[OFF * 300 * 128:]; TAG = TAG + (f'_o{OFF}' if OFF else ''); seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
CORPUS = os.environ.get('CORPUS')
if CORPUS:   # calibration rows 0-99 stay WikiText; evaluation rows 100-299 come from another domain (cross-domain test)
    import json as _j
    HUB = os.path.expanduser('~/.cache/huggingface/hub/')
    if CORPUS == 'yelp': OT = '\n\n'.join(pd.read_parquet(glob.glob(HUB + 'datasets--fancyzhx--yelp_polarity/snapshots/*/plain_text/test-00000-of-00001.parquet')[0])['text'].tolist()[:6000])
    elif CORPUS == 'french': OT = '\n'.join(r['fr'] for r in pd.read_parquet(glob.glob(HUB + 'datasets--Helsinki-NLP--opus_books/snapshots/*/en-fr/train-00000-of-00001.parquet')[0])['translation'].tolist()[:20000])
    elif CORPUS == 'math': OT = '\n\n'.join(_j.loads(l)['problem'] + '\n' + _j.loads(l)['solution'] for l in open(glob.glob(HUB + 'datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl')[0], encoding='utf-8'))
    elif CORPUS == 'chat': OT = '\n\n'.join(pd.read_csv(glob.glob(HUB + 'datasets--lmsys--toxic-chat/snapshots/*/data/0124/toxic-chat_annotation_train.csv')[0])['user_input'].astype(str).tolist()[:5000])
    elif CORPUS == 'code': OT = '\n\n'.join(open(p, encoding='utf-8', errors='ignore').read() for p in sorted(glob.glob(os.path.join(H, '..', '**', '*.py'), recursive=True))[:400])
    oid = tok(OT)['input_ids']; n = min(200, len(oid) // 128); seqs = torch.cat([seqs[:100], torch.tensor(oid[:n * 128]).view(n, 128)]); TAG = TAG + '_c' + CORPUS
blocks = m.transformer.h if hasattr(m, 'transformer') else (m.gpt_neox.layers if hasattr(m, 'gpt_neox') else m.model.layers)
downs = [b.mlp.c_proj if hasattr(b.mlp, 'c_proj') else (b.mlp.dense_4h_to_h if hasattr(b.mlp, 'dense_4h_to_h') else b.mlp.down_proj) for b in blocks]
# calibrate per-neuron thresholds and sign-wise weak means on rows 0-99
st = [dict() for _ in downs]; acc = [[] for _ in downs]; SUB = 3 if sum(p.numel() for p in m.parameters()) > 2e9 else 1
hs = [d.register_forward_pre_hook(lambda mod, a, i=i: acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::SUB].half().cpu())) for i, d in enumerate(downs)]
with torch.no_grad():
    for b in range(0, 100, 10): m(seqs[b:b + 10].cuda())
for h in hs: h.remove()
for i in range(len(downs)):
    A = torch.cat(acc[i]).float(); acc[i] = None; p90 = torch.quantile(A[torch.randperm(A.shape[0])[:20000]].abs(), float(os.environ.get('PCT', .9)), 0); w = A.abs() < p90
    pos, neg = (A >= 0) & w, (A < 0) & w
    st[i] = dict(p90=p90.cuda(), mp=((A * pos).sum(0) / pos.sum(0).clamp_min(1)).cuda(), mn=((A * neg).sum(0) / neg.sum(0).clamp_min(1)).cuda())
del acc
def lesion(kind, q=0.):
    def mk(i):
        s = st[i]
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); strong = v.abs() >= s['p90']; sm = torch.where(v >= 0, s['mp'], s['mn'])
            if kind == 'background': nv = torch.where(strong, v, sm)
            else: nv = torch.where(strong & (torch.rand_like(v) < q), sm, v)
            x = x.clone(); x[:, 8:] = nv.to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    return [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)]
EV = seqs[100:300]
def losses(kind=None, q=0., rows=EV):
    hs = lesion(kind, q) if kind else []; out = []; torch.manual_seed(1)
    with torch.no_grad():
        for b in range(0, rows.shape[0], 10):
            x = rows[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]
            out.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='none').cpu())
    for h in hs: h.remove()
    return torch.cat(out)
# categories of target tokens
tgt = EV[:, 9:].reshape(-1); prv = EV[:, 8:-1].reshape(-1); dec = lambda t: tok.decode([int(t)])
FUNC = {' the', ' of', ' and', ' to', ' a', ' in', ' is', ' was', ' for', ' on', ' that', ' with', ' as', ' by', ' at', ' from', ' his', ' it', ' an', ' were', ' which', ' he'}
cache = {}
def cat(t, p):
    s = cache.get(int(t)) or cache.setdefault(int(t), dec(t)); ps = cache.get(int(p)) or cache.setdefault(int(p), dec(p))
    if s.strip().isdigit() or s.strip() in ('@,@', '@.@', ',@', '@'): return 'NUM' if (s.strip().isdigit() or ps.strip().isdigit() or '@' in ps) else 'OTHER'
    if s.strip() in ('"', ')', ']') and not s.startswith(' ('): return 'QUOTE'
    if s and s[0] != ' ' and s.isalpha(): return 'PIECE'
    if s.startswith(' ') and len(s) > 1 and s[1].isupper() and ps.strip() not in ('.', '\n', ''): return 'NAME'
    if s in FUNC: return 'FUNC'
    if s.strip() in (',', '.', ';', ':'): return 'PUNCT'
    return 'OTHER'
cats = np.array([cat(t, p) for t, p in zip(tgt.tolist(), prv.tolist())])
base = losses(); bg = losses('background'); dbg = (bg - base).numpy(); res = dict(counts={c: int((cats == c).sum()) for c in set(cats)}, dCE_background=float(dbg.mean()))
best = None
for q in (.02, .05, .1, .2, .3, .5):
    hd = (losses('headline', q) - base).numpy(); print('q', q, round(float(hd.mean()), 4), 'target', round(float(dbg.mean()), 4), flush=True)
    if best is None or abs(hd.mean() - dbg.mean()) < abs(best[1].mean() - dbg.mean()): best = (q, hd)
q, dhd = best; res['q'] = q; res['dCE_headline'] = float(dhd.mean())
sel = {}
for c in ('NUM', 'QUOTE', 'PIECE', 'NAME', 'FUNC', 'PUNCT', 'OTHER'):
    mk = cats == c
    if mk.sum() < 30: continue
    sb, sh = dbg[mk].mean() / dbg.mean(), dhd[mk].mean() / dhd.mean()
    sel[c] = dict(n=int(mk.sum()), S_background=float(sb), S_headline=float(sh), ratio_bg_over_hd=float(sb / sh) if sh != 0 else None); print(c, sel[c], flush=True)
res['selectivity'] = sel
r = {c: sel[c]['ratio_bg_over_hd'] for c in sel}
res['bg_structure_hits'] = int(sum(1 for c in ('NUM', 'QUOTE', 'PIECE') if c in r and r[c] is not None and r[c] >= 1.5))
res['hd_name_hit'] = bool('NAME' in r and r['NAME'] is not None and r['NAME'] <= 1 / 1.5)
res['all_within'] = bool(all(r[c] is not None and .67 <= r[c] <= 1.5 for c in r))
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w21_{TAG}.json'), 'w'), indent=1)
