import os, glob, json, numpy as np, torch, pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['HF_HUB_OFFLINE'] = '1'; torch.set_num_threads(6); torch.manual_seed(0); torch.set_grad_enabled(False)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); HUB = os.path.expanduser('~/.cache/huggingface/hub/')
tok = AutoTokenizer.from_pretrained('google/gemma-2-2b-it')
B = AutoModelForCausalLM.from_pretrained('google/gemma-2-2b', torch_dtype=torch.bfloat16).eval(); I = AutoModelForCausalLM.from_pretrained('google/gemma-2-2b-it', torch_dtype=torch.bfloat16).eval()
CH = [t for t in pd.read_csv(glob.glob(HUB + 'datasets--lmsys--toxic-chat/snapshots/*/data/0124/toxic-chat_annotation_train.csv')[0])['user_input'].astype(str).tolist() if 40 < len(t) < 300][:40]
chat = [tok.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True) for c in CH]
f = sorted(glob.glob(HUB + 'datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet'))[0]
W = [t for t in pd.read_parquet(f)['text'].tolist()[:20000] if len(t) > 600][:40]
def enc(t): return tok(t, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=128).input_ids
S = {}; MODE = {}
def cap(name):
    def h(mod, a):
        if MODE.get('patch') is None: S[name] = a[0].clone(); return None
        kind, Hb, p90 = MODE['patch']; hi = a[0]; q = hi.abs() < p90
        sel = {'all': torch.ones_like(q), 'quiet': q, 'loud': ~q}[kind]
        return (torch.where(sel, Hb, hi),) + tuple(a[1:])
    return h
nL = len(I.model.layers); res = {}
for L in (nL // 4, nL // 2, 3 * nL // 4):
    hb = B.model.layers[L].mlp.down_proj.register_forward_pre_hook(cap('b')); hi = I.model.layers[L].mlp.down_proj.register_forward_pre_hook(cap('i'))
    calib = []
    for t in W[:10] + chat[:10]: MODE['patch'] = None; I(enc(t)); calib.append(S['i'][0].float())
    p90 = torch.cat(calib).abs().quantile(.9, 0).to(torch.bfloat16); r = {k: 0. for k in ('all', 'quiet', 'loud')}; flips = {'chat': [], 'wiki': []}
    for dom, T in (('chat', chat), ('wiki', W)):
        for t in T:
            ids = enc(t); MODE['patch'] = None; B(ids); Hb = S['b']; lp0 = torch.log_softmax(I(ids).logits.float(), -1); Hi = S['i']
            qb = (Hb.abs() < p90) & (Hi.abs() < p90); flips[dom].append(float(((Hb > 0) != (Hi > 0))[qb].float().mean()))
            if dom == 'chat':
                for k in r:
                    MODE['patch'] = (k, Hb, p90); lp = torch.log_softmax(I(ids).logits.float(), -1); r[k] += float((lp0.exp() * (lp0 - lp)).sum(-1).mean()) / len(T)
    MODE['patch'] = None; hb.remove(); hi.remove()
    r.update(quiet_share=r['quiet'] / r['all'], loud_share=r['loud'] / r['all'], flip_chat=float(np.mean(flips['chat'])), flip_wiki=float(np.mean(flips['wiki'])))
    res[L] = r; print('L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
json.dump(res, open(os.path.join(H, 'diff1_gemma.json'), 'w'), indent=1)
