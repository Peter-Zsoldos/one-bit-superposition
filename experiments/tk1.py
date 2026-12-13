import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '' else 'cpu'
torch.manual_seed(0); torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(NAME)
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16 if DEV == 'cuda' else torch.float32).to(DEV).eval()
downs = [b.mlp.c_proj for b in m.transformer.h] if hasattr(m, 'transformer') else [l.mlp.down_proj for l in m.model.layers]
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:1_000_000]; seqs = torch.tensor(tok(RAW)['input_ids'][:100 * 128]).view(100, 128)
MODE = {'k': None, 'fill': None, 'calib': False}; ST = [dict() for _ in downs]
def mk(i):
    def hook(mod, a):
        k = MODE['k']
        if k is None: return None
        h = a[0]; hf = h.float(); thr = hf.abs().topk(k, -1).values[..., -1:]; keep = hf.abs() >= thr; rest = ~keep
        if MODE['calib']:
            d = ST[i].setdefault(k, dict(sa=0., na=0., sp=0., np_=0., sn=0., nn_=0.)); rp, rn = rest & (hf >= 0), rest & (hf < 0); fl = lambda x: x.reshape(-1, x.shape[-1]).sum(0)
            d['sa'] += fl(hf * rest); d['na'] += fl(rest.float()); d['sp'] += fl(hf * rp); d['np_'] += fl(rp.float()); d['sn'] += fl(hf * rn); d['nn_'] += fl(rn.float()); return None
        s = ST[i][k]; fill = {'zero': torch.zeros_like(hf), 'mean': s['all'].expand_as(hf), 'bit': torch.where(hf >= 0, s['mp'], s['mn'])}[MODE['fill']]
        return (torch.where(keep, hf, fill).to(h.dtype),) + tuple(a[1:])
    return hook
for i, d in enumerate(downs): d.register_forward_pre_hook(mk(i))
KS = (8, 16, 32, 64, 128); BS = 10
MODE['calib'] = True
for k in KS:
    MODE['k'] = k
    for b in range(0, 40, BS): m(seqs[b:b + BS].to(DEV))
MODE['calib'] = False
for i in range(len(downs)):
    for k, d in ST[i].items(): d.update(all=d['sa'] / d['na'].clamp_min(1), mp=d['sp'] / d['np_'].clamp_min(1), mn=d['sn'] / d['nn_'].clamp_min(1))
EV = seqs[40:100]; MODE['k'] = None; LP0 = [torch.log_softmax(m(EV[b:b + BS].to(DEV)).logits[:, 8:-1].float(), -1) for b in range(0, 60, BS)]
dff = downs[0].weight.shape[0] if hasattr(m, 'transformer') else downs[0].weight.shape[1]; res = dict(d_mlp=dff)
for k in KS:
    for fl in ('zero', 'mean', 'bit'):
        MODE['k'], MODE['fill'] = k, fl; kl = 0.
        for j, b in enumerate(range(0, 60, BS)):
            lp = torch.log_softmax(m(EV[b:b + BS].to(DEV)).logits[:, 8:-1].float(), -1); kl += float((LP0[j].exp() * (LP0[j] - lp)).sum(-1).mean()) / 6
        res[f'k{k}_{fl}'] = kl; print(TAG, k, fl, round(kl, 4), flush=True)
json.dump(res, open(os.path.join(H, f'tk1_{TAG}.json'), 'w'), indent=1)
