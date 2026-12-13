import os, sys, json, time, glob, numpy as np, torch, warnings, pandas as pd
warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); G = torch.Generator(device='cuda').manual_seed(0)
NAME = sys.argv[1]; REV = os.environ.get('REV'); TAG = NAME.split('/')[-1] + (f'_{REV}' if REV else ''); T, NCAL, NEV, BS = 128, 400, 300, 16
tok = AutoTokenizer.from_pretrained(NAME, revision=REV); m = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, dtype=torch.float32 if 'qwen' not in NAME.lower() else torch.bfloat16).cuda().eval()
def downproj(L):
    for path in ('transformer.h.{L}.mlp.c_proj', 'model.layers.{L}.mlp.down_proj', 'gpt_neox.layers.{L}.mlp.dense_4h_to_h'):
        try: return m.get_submodule(path.format(L=L))
        except AttributeError: pass
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
text = '\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:100000] if t.strip())
ids = tok(text[:4_000_000])['input_ids']; seqs = torch.tensor(ids[: (NCAL + NEV) * T]).view(-1, T); cal, ev = seqs[:NCAL], seqs[NCAL:NCAL + NEV]
nl = m.config.num_hidden_layers; LAYERS = sorted(set([nl // 6, nl // 2, (5 * nl) // 6]))
BANDS = {'TOP': (99, 100.1), 'MID': (90, 99), 'WEAK': (50, 90), 'LOW': (-1, 50), 'ALL': (-1, 100.1)}
def ce(x, hook=None):
    hs = [hook] if hook else []
    with torch.no_grad():
        lg = m(x).logits.float(); l = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='none').view(x.shape[0], -1)
    return l[:, 7:].mean(1)   # skip first positions
out = {}
for L in LAYERS:
    dp = downproj(L); width = dp.in_features if hasattr(dp, 'in_features') else dp.weight.shape[0]
    rot = None
    for basis in ('neuron', 'rotated'):
        if basis == 'rotated':
            q, _ = torch.linalg.qr(torch.randn(width, width, device='cuda', generator=G)); rot = q.to(torch.float32)
        # calibration: per-unit |a| percentiles (sample of positions)
        samp = []; cap = {}
        h = dp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach()))
        with torch.no_grad():
            for b in range(0, NCAL, BS):
                m(cal[b:b + BS].cuda()); a = cap['a'][:, 7:].reshape(-1, width).float()
                if rot is not None: a = a @ rot
                samp.append(a[torch.randperm(a.shape[0], device='cuda', generator=G)[:512]].cpu())
        h.remove(); Ssg = torch.cat(samp); S = Ssg.abs()
        pct = {p: torch.quantile(S, p / 100, dim=0).cuda() for p in (50, 90, 99)}
        def edges(lo, hi):
            elo = torch.full((width,), -1., device='cuda') if lo < 0 else pct[lo]; ehi = torch.full((width,), float('inf'), device='cuda') if hi > 100 else pct[hi]; return elo, ehi
        res = {}
        base = torch.cat([ce(ev[b:b + BS].cuda()) for b in range(0, NEV, BS)])
        for bn, (lo, hi) in BANDS.items():
            elo, ehi = edges(lo, hi)
            def perm(mod, a, elo=elo, ehi=ehi):
                x0 = a[0]; x = x0[:, 8:]; sh = x.shape; v = x.reshape(-1, width).float()
                if rot is not None: v = v @ rot
                mask_all = (v.abs() >= elo) & (v.abs() < ehi); out_acc = v.clone()
                for sgn in (True, False):
                    mask = mask_all & ((v >= 0) == sgn)
                    # permute values within band, per unit: sort-key trick
                    key = torch.rand(v.shape, device='cuda', generator=G) + (~mask).float() * 2   # in-band first, random order
                    idx = key.argsort(0); vals = torch.gather(v, 0, idx)                   # in-band values shuffled to top rows
                    cnt = mask.sum(0); out_v = v.clone()
                    # scatter shuffled in-band values back onto in-band positions (positions sorted in original order)
                    pos_key = (~mask).float() * 2 + torch.arange(v.shape[0], device='cuda')[:, None].float() / v.shape[0]
                    pidx = pos_key.argsort(0)
                    take = torch.arange(v.shape[0], device='cuda')[:, None] < cnt[None]
                    newvals = torch.where(take, vals, torch.gather(v, 0, pidx)); out_v = torch.empty_like(v).scatter_(0, pidx, newvals); out_acc = torch.where(mask, out_v, out_acc)
                out_v = out_acc
                if rot is not None: out_v = out_v @ rot.T
                xn = x0.clone(); xn[:, 8:] = out_v.reshape(sh).to(x0.dtype); return (xn,) + tuple(a[1:])
            hk = dp.register_forward_pre_hook(perm)
            pl = torch.cat([ce(ev[b:b + BS].cuda()) for b in range(0, NEV, BS)]); hk.remove()
            d = (pl - base).cpu().numpy(); bs = [np.mean(np.random.default_rng(i).choice(d, len(d))) for i in range(500)]
            res[bn] = [float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]

        # LEVEL tests: replace values by the calibration mean of their (sign, band) cell -> keeps coarse level, erases detail
        cuts = [pct[50], pct[90], pct[99]]
        def cell(v):   # band index 0..3 by |v|, times sign
            b = (v.abs()[..., None] >= torch.stack(cuts, -1)).sum(-1); return b, (v >= 0)
        bS, sS = cell(Ssg.cuda()); MEANS = torch.zeros(2, 4, width, device='cuda')
        for sg in (0, 1):
            for bb in range(4):
                msk = (bS == bb) & (sS == bool(sg)); cntm = msk.sum(0).clamp_min(1)
                MEANS[sg, bb] = (Ssg.cuda() * msk).sum(0) / cntm
        for qn, which in (('LEVEL_ALL', (0, 1, 2, 3)), ('LEVEL_WEAKLOW', (0, 1)), ('LEVEL_STRONG', (2, 3))):
            def quant(mod, a, which=which):
                x0 = a[0]; x = x0[:, 8:]; sh = x.shape; v = x.reshape(-1, width).float()
                if rot is not None: v = v @ rot
                b, sg = cell(v); q = MEANS[sg.long(), b, torch.arange(width, device='cuda')[None].expand_as(b)]
                sel = torch.zeros_like(b, dtype=torch.bool)
                for w_ in which: sel |= (b == w_)
                v = torch.where(sel, q, v)
                if rot is not None: v = v @ rot.T
                xn = x0.clone(); xn[:, 8:] = v.reshape(sh).to(x0.dtype); return (xn,) + tuple(a[1:])
            hk = dp.register_forward_pre_hook(quant); pl = torch.cat([ce(ev[b:b + BS].cuda()) for b in range(0, NEV, BS)]); hk.remove()
            d = (pl - base).cpu().numpy(); res[qn] = [float(d.mean())]
        res['frac_of_ALL'] = {b: res[b][0] / max(res['ALL'][0], 1e-9) for b in ('TOP', 'MID', 'WEAK', 'LOW')}
        res['base_ce'] = float(base.mean())
        out[f'L{L}_{basis}'] = res
        print(TAG, 'L', L, basis, 'base %.3f' % res['base_ce'], {b: round(v[0], 4) for b, v in res.items() if b in BANDS or b.startswith('LEVEL')}, 'frac', {b: round(v, 3) for b, v in res['frac_of_ALL'].items()}, flush=True)
        json.dump(out, open(os.path.join(H, f'w5_{TAG}.json'), 'w'), indent=1)
