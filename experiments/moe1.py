import os, glob, json, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0); torch.set_grad_enabled(False)
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.olmoe import modeling_olmoe as MO
H = os.path.dirname(os.path.abspath(__file__)); NAME = 'allenai/OLMoE-1B-7B-0125-Instruct'
MODE = {'m': 'clean'}; ST = {}; CAL = {}
def fwd(self, hidden_states, top_k_index, top_k_weights):
    out = torch.zeros_like(hidden_states); L = self._L
    mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0); hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = int(e[0]); kp, ti = torch.where(mask[e]); x = hidden_states[ti]
        g, u = nn.functional.linear(x, self.gate_up_proj[e]).chunk(2, dim=-1); h = self.act_fn(g) * u; k = (L, e); m = MODE['m']
        if m == 'calib':
            c = CAL.setdefault(k, []); 
            if sum(t.shape[0] for t in c) < 800: c.append(h.float().cpu())
        elif m != 'clean':
            s = ST[k]; hf = h.float()
            if m.startswith('q'):
                sel = hf.abs() < s['p90']; fill = {'qzero': torch.zeros_like(hf), 'qmean': s['qmean'].expand_as(hf), 'qbit': torch.where(hf >= 0, s['qmp'], s['qmn'])}[m]
            else:
                sel = (hf >= s['lo']) & (hf <= s['hi']); fill = s['bmean'].expand_as(hf) if m == 'bmean' else torch.where(hf >= 0, s['bmp'], s['bmn'])
            h = torch.where(sel, fill, hf).to(h.dtype)
        y = nn.functional.linear(h, self.down_proj[e]) * top_k_weights[ti, kp, None]; out.index_add_(0, ti, y.to(out.dtype))
    return out
MO.OlmoeExperts.forward = fwd
tok = AutoTokenizer.from_pretrained(NAME)
m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16, device_map='auto', max_memory={0: '6GiB', 'cpu': '11GiB'}).eval()
for i, l in enumerate(m.model.layers): l.mlp.experts._L = i
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
RAW = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:60000] if t.strip())[:2_000_000]; ids = tok(RAW)['input_ids']; seqs = torch.tensor(ids[:100 * 128]).view(100, 128)
MODE['m'] = 'calib'
for b in range(0, 40, 5): m(seqs[b:b + 5].to(m.device))
for k, c in CAL.items():
    A = torch.cat(c).cuda(); p90 = A.abs().quantile(.9, 0); q = A.abs() < p90; qp, qn = q & (A >= 0), q & (A < 0)
    lo, hi = A.quantile(.1, 0), A.quantile(.9, 0); bd = (A >= lo) & (A <= hi); bp, bn = bd & (A >= 0), bd & (A < 0)
    mm = lambda M: (A * M).sum(0) / M.sum(0).clamp_min(1)
    ST[k] = dict(p90=p90, qmean=mm(q), qmp=mm(qp), qmn=mm(qn), lo=lo, hi=hi, bmean=mm(bd), bmp=mm(bp), bmn=mm(bn))
CAL.clear(); print('calibrated', len(ST), flush=True)
EV = seqs[40:100]; LP0 = []; res = {}
for c in ('clean', 'qzero', 'qmean', 'qbit', 'bmean', 'bbit'):
    MODE['m'] = c; kl = 0.
    for j, b in enumerate(range(0, 60, 5)):
        lp = torch.log_softmax(m(EV[b:b + 5].to(m.device)).logits[:, 8:-1].float(), -1)
        if c == 'clean': LP0.append(lp.cpu())
        else: p0 = LP0[j].to(lp.device); kl += float((p0.exp() * (p0 - lp)).sum(-1).mean()) / 12
    if c != 'clean': res[c] = kl; print(c, round(kl, 4), flush=True)
res['repair_qbit'] = 1 - res['qbit'] / res['qzero']; res['repair_qmean'] = 1 - res['qmean'] / res['qzero']; res['band_bit_over_mean'] = res['bbit'] / res['bmean']
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, 'moe1_olmoe.json'), 'w'), indent=1)
