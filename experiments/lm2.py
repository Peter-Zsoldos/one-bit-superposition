import os, sys, json, numpy as np, torch, torch.nn.functional as F
os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM
H = os.path.dirname(os.path.abspath(__file__)); COND = sys.argv[1]; torch.manual_seed(0)
T, BS, STEPS, EVAL_AT = 512, 8, 800, (0, 100, 300, 800)
tr = torch.from_numpy(np.load(os.path.join(H, 'lm_train.npy')).astype(np.int64)); va = torch.from_numpy(np.load(os.path.join(H, 'lm_valid.npy')).astype(np.int64))
m = AutoModelForCausalLM.from_pretrained('gpt2').cuda()
if COND == 'deleted':
    P90 = []
    with torch.no_grad():
        x = torch.stack([tr[j:j + T] for j in torch.randint(0, len(tr) - T, (16,))]).cuda()
        for b in m.transformer.h:
            acc = []; hk = b.mlp.act.register_forward_hook(lambda mod, a, o, acc=acc: acc.append(o.float().reshape(-1, o.shape[-1])))
            m(x); hk.remove(); P90.append(torch.cat(acc).abs().quantile(.9, 0) if torch.cat(acc).shape[0] < 16_000_000 else None)
    for b, p in zip(m.transformer.h, P90): b.mlp.act.register_forward_hook(lambda mod, a, o, p=p: torch.where(o.abs() < p.to(o.dtype), torch.zeros_like(o), o))
def evaluate():
    m.eval(); g = torch.Generator().manual_seed(123); idx = torch.randint(0, len(va) - T - 1, (64,), generator=g); tot = 0.
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for b in range(0, 64, 8):
            x = torch.stack([va[j:j + T + 1] for j in idx[b:b + 8]]).cuda(); tot += float(F.cross_entropy(m(x[:, :-1]).logits.float().reshape(-1, 50257), x[:, 1:].reshape(-1)))
    m.train(); return tot / 8
opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=0.); res = {}; gen = torch.Generator().manual_seed(7)
for step in range(STEPS + 1):
    if step in EVAL_AT: res[step] = evaluate(); print(COND, step, round(res[step], 4), flush=True)
    if step == STEPS: break
    i = torch.randint(0, len(tr) - T - 1, (BS,), generator=gen); x = torch.stack([tr[j:j + T + 1] for j in i]).cuda()
    with torch.autocast('cuda', torch.bfloat16): loss = F.cross_entropy(m(x[:, :-1]).logits.float().reshape(-1, 50257), x[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
json.dump(res, open(os.path.join(H, f'lm2_{COND}.json'), 'w'), indent=1)
