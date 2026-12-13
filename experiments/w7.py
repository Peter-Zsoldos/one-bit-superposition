import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; H = os.path.dirname(os.path.abspath(__file__)); G = torch.Generator(device='cuda').manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16 if 'qwen' in NAME.lower() else torch.float32).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
CORPUS = os.environ.get('CORPUS', 'wiki'); RG = np.random.default_rng(1)
if CORPUS != 'wiki':      # OOD evaluation sets; calibration stays on wiki rows 0-199
    ev = seqs[200:300].clone()
    if CORPUS == 'randtok': ev = torch.tensor(RG.integers(0, min(tok.vocab_size, 50000), tuple(ev.shape)))
    if CORPUS == 'shuffled': ev = torch.stack([r[torch.randperm(len(r))] for r in ev])
    if CORPUS == 'repeat': ev = torch.cat([ev[:, :16]] * 8, 1)
    if CORPUS == 'reversed': ev = ev.flip(1)
    if CORPUS == 'code':
        import inspect, transformers; src = inspect.getsource(transformers.modeling_utils)
        cid = tok(src)['input_ids']; ev = torch.tensor(cid[:100 * 128]).view(100, 128)
    seqs = torch.cat([seqs[:200], ev]); TAG = TAG + '_' + CORPUS
nl = m.config.num_hidden_layers; LAYERS = sorted(set([nl // 6, nl // 2, (5 * nl) // 6])); BS = 8
def downproj(L):
    for p in ('transformer.h.{L}.mlp.c_proj', 'model.layers.{L}.mlp.down_proj', 'gpt_neox.layers.{L}.mlp.dense_4h_to_h'):
        try: return m.get_submodule(p.format(L=L))
        except AttributeError: pass
out = {}
for L in LAYERS:
    dp = downproj(L); W = dp.in_features if hasattr(dp, "in_features") else dp.weight.shape[0]; cap = {}
    h = dp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); S = []
    with torch.no_grad():
        for b in range(0, 200, BS): m(seqs[b:b + BS].cuda()); a = cap['a'][:, 8:].reshape(-1, W).float(); S.append(a[torch.randperm(a.shape[0], device='cuda', generator=G)[:256]])
    h.remove(); S = torch.cat(S); A = S.abs(); cuts = torch.stack([torch.quantile(A, q, 0) for q in (.75, .90)], -1)   # cells: <p75, p75-90, >=p90
    def cell(v): return (v.abs()[..., None] >= cuts).sum(-1), (v >= 0).long()
    bS, sS = cell(S); MEAN = torch.zeros(2, 3, W, device='cuda')
    for sg in (0, 1):
        for bb in range(3): msk = (bS == bb) & (sS == sg); MEAN[sg, bb] = (S * msk).sum(0) / msk.sum(0).clamp_min(1)
    ar = torch.arange(W, device='cuda')
    def f_zero(v, b, s): return torch.where(b == 0, torch.zeros_like(v), v)
    def f_mean(v, b, s): return torch.where(b == 0, MEAN[s, b, ar.expand_as(b)], v)
    def f_shuf(v, b, s):
        o = v.clone()
        for sg in (0, 1):
            mask = (b == 0) & (s == sg); key = torch.rand(v.shape, device='cuda', generator=G) + (~mask).float() * 2; vals = torch.gather(v, 0, key.argsort(0))
            pidx = ((~mask).float() * 2 + torch.arange(v.shape[0], device='cuda')[:, None].float() / v.shape[0]).argsort(0); cnt = mask.sum(0)
            take = torch.arange(v.shape[0], device='cuda')[:, None] < cnt[None]; nv = torch.where(take, vals, torch.gather(v, 0, pidx)); sh = torch.empty_like(v).scatter_(0, pidx, nv); o = torch.where(mask, sh, o)
        return o
    def f_keep_zero(v, b, s): return torch.where(b == 2, v, torch.zeros_like(v))
    def f_keep_mean(v, b, s): return torch.where(b == 2, v, MEAN[s, b, ar.expand_as(b)])
    unitmean = S.mean(0)
    cw = (S * (bS == 0)).mean(0); cs = (S * (bS < 2)).mean(0)      # unconditional expected weak / non-strong contribution per unit
    def f_zero_const(v, b, s): return torch.where(b == 0, cw.expand_as(v) / (b == 0).float().mean(0).clamp_min(1e-6) * 0 + cw.expand_as(v), v) if False else torch.where(b == 0, 0 * v, v) + cw.expand_as(v)
    def f_keep_const(v, b, s): return torch.where(b == 2, v, 0 * v) + cs.expand_as(v)
    def f_allmean(v, b, s): return unitmean.expand_as(v)
    def f_allzero(v, b, s): return torch.zeros_like(v)
    def evaluate(fn):
        L_, tops, KL = [], [], []; act = {'on': False}
        def hk(mod, a):
            if not act['on']: return None
            x = a[0]; xs = x[:, 8:]; v = xs.reshape(-1, W).float(); b, s = cell(v); nv = fn(v, b, s); x = x.clone(); x[:, 8:] = nv.reshape(xs.shape).to(x.dtype); return (x,) + tuple(a[1:])
        hh = dp.register_forward_pre_hook(hk) if fn else None
        with torch.no_grad():
            for b in range(200, 300, BS):
                x = seqs[b:b + BS].cuda(); y = x[:, 9:]
                act['on'] = False; lc = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
                if fn: act['on'] = True; lg = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
                else: lg = lc
                KL.append((lc.exp() * (lc - lg)).sum(-1).reshape(-1).cpu())
                L_.append(torch.nn.functional.nll_loss(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction='none').cpu()); tops.append(lg.argmax(-1).cpu())
        if hh: hh.remove()
        evaluate.kl = float(torch.cat(KL).mean())
        return torch.cat(L_), torch.cat(tops)
    base, btop = evaluate(None); r = {'base_ce': float(base.mean())}
    for nm, fn in (('ZERO75', f_zero), ('MEAN75', f_mean), ('SHUF75', f_shuf), ('KEEP90_ZERO', f_keep_zero), ('KEEP90_MEAN', f_keep_mean), ('ALL_MEAN', f_allmean), ('ALL_ZERO', f_allzero), ('ZERO75_CONST', f_zero_const), ('KEEP90_CONST', f_keep_const)):
        l, t = evaluate(fn); d = (l - base).numpy(); bs = [d[np.random.default_rng(i).integers(0, len(d), len(d))].mean() for i in range(300)]
        r[nm] = dict(dCE=float(d.mean()), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], flip=float((t != btop).float().mean()), kl=evaluate.kl)
    for q in ('zero', 'mean', 'const'): r['kl_recovery_' + q] = 1 - r['KEEP90_' + q.upper()]['kl'] / max(r['ALL_MEAN']['kl'], 1e-9)
    r['stand_in_recovery_zero'] = 1 - r['KEEP90_ZERO']['dCE'] / max(r['ALL_MEAN']['dCE'], 1e-9)
    r['stand_in_recovery_mean'] = 1 - r['KEEP90_MEAN']['dCE'] / max(r['ALL_MEAN']['dCE'], 1e-9)
    r['stand_in_recovery_const'] = 1 - r['KEEP90_CONST']['dCE'] / max(r['ALL_MEAN']['dCE'], 1e-9)
    out[f'L{L}'] = r; print(TAG, 'L', L, json.dumps({k: (v if not isinstance(v, dict) else (round(v['dCE'], 4), round(v['flip'], 3))) for k, v in r.items()}), flush=True)
    json.dump(out, open(os.path.join(H, f'w7_{TAG}.json'), 'w'), indent=1)
