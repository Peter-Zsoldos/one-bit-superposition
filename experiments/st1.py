import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
from langdetect import detect, DetectorFactory; DetectorFactory.seed = 0
H = os.path.dirname(os.path.abspath(__file__)); NAME = 'Qwen/Qwen2.5-1.5B-Instruct'; torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = 'left'
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval(); layers = m.model.layers; downs = [l.mlp.down_proj for l in layers]
HUB = os.path.expanduser('~/.cache/huggingface/hub/')
PAIRS = pd.read_parquet(glob.glob(HUB + 'datasets--Helsinki-NLP--opus_books/snapshots/*/en-fr/train-00000-of-00001.parquet')[0])['translation'].tolist()
EN = '\n'.join(r['en'] for r in PAIRS[:20000]); FR = '\n'.join(r['fr'] for r in PAIRS[:20000])
sq = lambda T: torch.tensor(tok(T)['input_ids'][:40 * 128]).view(40, 128)
SEN, SFR = sq(EN), sq(FR)
MODE = {'m': None}; ACC = [dict() for _ in downs]; ST = [dict() for _ in downs]
def mk(i):
    def hook(mod, a):
        mm = MODE['m']
        if mm is None: return None
        h = a[0]; hf = h.float()
        if mm[0] == 'cal':
            ACC[i].setdefault(mm[1], []).append(hf[:, ::2].reshape(-1, hf.shape[-1]).half().cpu()); return None
        s = ST[i]; q = hf.abs() < s['p90']; kind, dom = mm
        fill = torch.where(hf >= 0, s[dom + 'p'], s[dom + 'n']) if kind == 'bit' else s[dom + 'm'].expand_as(hf)
        return (torch.where(q, fill, hf).to(h.dtype),) + tuple(a[1:])
    return hook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
RES = {}
def rhook(mod, a, out):
    if MODE.get('steer') is None: return None
    o = out[0] if isinstance(out, tuple) else out; o = o + MODE['steer'].to(o.dtype)
    return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
MID = len(layers) // 2; layers[MID].register_forward_hook(rhook)
RS = {}
def rcap(mod, a, out):
    if MODE.get('rcap'): RS.setdefault(MODE['rcap'], []).append((out[0] if isinstance(out, tuple) else out).float().mean((0, 1)))
layers[MID].register_forward_hook(rcap)
for dom, S in (('en', SEN), ('fr', SFR)):
    MODE['m'] = ('cal', dom); MODE['rcap'] = dom
    for b in range(0, 40, 8): m(S[b:b + 8].cuda())
MODE['m'] = None; MODE['rcap'] = None
for i in range(len(downs)):
    A = torch.cat(ACC[i]['en']).cuda().float(); p90 = A.abs().sort(0).values[int(.9 * (A.shape[0] - 1))]; ST[i]['p90'] = p90; del A
    for dom in ('en', 'fr'):
        X = torch.cat(ACC[i][dom]).cuda().float(); q = X.abs() < p90; qp, qn = q & (X >= 0), q & (X < 0); mm = lambda M: (X * M).sum(0) / M.sum(0).clamp_min(1)
        ST[i][dom + 'p'], ST[i][dom + 'n'], ST[i][dom + 'm'] = mm(qp), mm(qn), mm(q)
    ACC[i] = None
DIFF = torch.stack(RS['fr']).mean(0) - torch.stack(RS['en']).mean(0); print('calibrated; mean-diff norm', float(DIFF.norm()), flush=True)
prompts = [' '.join(r['en'].split()[:12]) for r in PAIRS[30000:] if len(r['en'].split()) >= 16][:100]
def gen(cond):
    MODE['m'] = cond.get('m'); MODE['steer'] = cond.get('steer'); outs = []
    for b in range(0, 100, 20):
        enc = tok(prompts[b:b + 20], return_tensors='pt', padding=True).to('cuda')
        o = m.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=tok.eos_token_id)
        outs += tok.batch_decode(o[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    MODE['m'] = None; MODE['steer'] = None
    def lang(t):
        try: return detect(t)
        except Exception: return 'xx'
    fr = float(np.mean([lang(t) == 'fr' for t in outs]))
    nll = []
    for p, t in zip(prompts, outs):
        ids = tok(p + t, return_tensors='pt')['input_ids'].cuda(); n0 = len(tok(p)['input_ids'])
        if ids.shape[1] <= n0 + 1: continue
        lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1); nll.append(float(-lp[torch.arange(n0 - 1, ids.shape[1] - 1), ids[0, n0:]].mean()))
    return dict(fr_rate=fr, nll_intact=float(np.mean(nll)), examples=outs[:3])
CONDS = {'intact': {}, 'bit_en': {'m': ('bit', 'en')}, 'bit_fr': {'m': ('bit', 'fr')}, 'mean_fr': {'m': ('mean', 'fr')}, 'mean_en': {'m': ('mean', 'en')},
         'resid_a4': {'steer': 4 * DIFF / DIFF.norm() * 1.0}, 'resid_a1x': {'steer': DIFF}, 'resid_a2x': {'steer': 2 * DIFF}}
for k, c in CONDS.items():
    RES[k] = gen(c); print(k, RES[k]['fr_rate'], round(RES[k]['nll_intact'], 3), repr(RES[k]['examples'][0][:80]), flush=True)
json.dump(RES, open(os.path.join(H, 'st1_qwen15.json'), 'w'), indent=1, ensure_ascii=False)
