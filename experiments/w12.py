# W12: clamp all MLP activations of GPT-2 to {strong value | sign-conditional weak mean}; fine-tune with clamp vs without
import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings, copy; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.manual_seed(0); H = os.path.dirname(os.path.abspath(__file__)); STEPS = int(os.environ.get('STEPS', 400)); Q = float(os.environ.get('Q', .90))
tok = AutoTokenizer.from_pretrained('gpt2'); base_model = AutoModelForCausalLM.from_pretrained('gpt2')
tr = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet')))[0]
te = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
trids = torch.tensor(tok('\n'.join(t for t in pd.read_parquet(tr)['text'].tolist()[:200000] if t.strip())[:12_000_000])['input_ids'])
teids = tok('\n'.join(t for t in pd.read_parquet(te)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; ev = torch.tensor(teids[200 * 128:300 * 128]).view(100, 128)
def calib(m):
    th, mp, mn = {}, {}, {}; caps = {}
    hs = [m.transformer.h[L].mlp.c_proj.register_forward_pre_hook((lambda L: lambda mod, a: caps.__setitem__(L, a[0].detach()))(L)) for L in range(12)]
    S = {L: [] for L in range(12)}
    with torch.no_grad():
        for b in range(0, 64, 8):
            x = trids[b * 128:(b + 8) * 128].view(8, 128).cuda(); m(x)
            for L in range(12): a = caps[L][:, 8:].reshape(-1, 3072).float(); S[L].append(a[torch.randperm(a.shape[0])[:256]])
    for h in hs: h.remove()
    for L in range(12):
        s = torch.cat(S[L]); t = torch.quantile(s.abs(), Q, 0); w = s.abs() < t
        th[L] = t; mp[L] = torch.where(w & (s >= 0), s, torch.nan).nanmean(0).nan_to_num(0); mn[L] = torch.where(w & (s < 0), s, torch.nan).nanmean(0).nan_to_num(0)
    return th, mp, mn
def add_clamp(m, th, mp, mn):
    def mk(L):
        def hk(mod, a):
            v = a[0]; weak = v.abs() < th[L]; rep = torch.where(v >= 0, mp[L], mn[L]).to(v.dtype)
            # straight-through: forward uses clamp, gradient passes to the real value
            return (v + (torch.where(weak, rep, v) - v).detach(),)
        return hk
    return [m.transformer.h[L].mlp.c_proj.register_forward_pre_hook(mk(L)) for L in range(12)]
def ce(m):
    m.eval(); Ls = []
    with torch.no_grad():
        for b in range(0, 100, 10):
            x = ev[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    return float(np.mean(Ls))
def finetune(m, clamp):
    hs = []
    if clamp: th, mp, mn = calib(m); hs = add_clamp(m, th, mp, mn)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0); m.train(); R = np.random.default_rng(1); traj = []
    for s in range(STEPS):
        i = R.integers(0, len(trids) - 16 * 128 - 1, 16); x = torch.stack([trids[j:j + 128] for j in i]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): loss = m(x, labels=x).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if s % 100 == 99: traj.append(round(ce(m), 4)); m.train(); print('clamp' if clamp else 'ctrl', s + 1, traj[-1], flush=True)
        if clamp and s % 100 == 99:   # recalibrate thresholds as the model adapts
            for h in hs: h.remove()
            th, mp, mn = calib(m); hs = add_clamp(m, th, mp, mn)
    return ce(m), traj, hs
res = {}
m = copy.deepcopy(base_model).cuda(); res['orig'] = ce(m)
th, mp, mn = calib(m); hs = add_clamp(m, th, mp, mn); res['orig_clamped'] = ce(m); [h.remove() for h in hs]
print(res, flush=True)
m = copy.deepcopy(base_model).cuda(); res['ctrl_ft'], res['ctrl_traj'], _ = finetune(m, False); del m; torch.cuda.empty_cache()
m = copy.deepcopy(base_model).cuda(); res['clamp_ft'], res['clamp_traj'], hs = finetune(m, True)
res['clamp_ft_unclamped'] = None
for h in hs: h.remove()
res['clamp_ft_unclamped'] = ce(m)
res['gap_nats'] = res['clamp_ft'] - res['ctrl_ft']; res['verdict'] = 'DISPENSABLE' if res['gap_nats'] <= .02 else 'NEEDED'
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, f'w12_gpt2_q{int(Q*100)}.json'), 'w'), indent=1)
