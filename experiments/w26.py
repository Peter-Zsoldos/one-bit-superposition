import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w24.py'), encoding='utf-8').read(); src = src[:src.index('base = losses(); D = {}')]
exec(src)
def run_rows(rows, kind=None, q=0.):
    hs = lesion(kind, q, None) if kind else []; out = []; torch.manual_seed(1)
    with torch.no_grad():
        for b in range(0, rows.shape[0], 10):
            x = rows[b:b + 10].cuda(); lg = m(x).logits.float()[:, :-1]
            out.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='none').view(x.shape[0], -1).cpu())
    for h in hs: h.remove()
    return torch.cat(out)
g = torch.Generator().manual_seed(5); freq = torch.bincount(torch.tensor(ids), minlength=max(ids) + 1); common = torch.argsort(freq, descending=True)[:20000]
seg = common[torch.randint(0, 20000, (100, 60), generator=g)]; pre = seqs[100:200, :8]
IND = torch.cat([pre, seg, seg], 1)                                   # 128 tokens
res = {}
b0 = run_rows(IND); bb = run_rows(IND, 'bg'); bh = run_rows(IND, 'hd', Q)
sec = slice(8 + 60, 127); fst = slice(8, 8 + 59)
for nm, x in (('bg', bb), ('hd', bh)):
    res[f'induction_{nm}'] = dict(second=float((x - b0)[:, sec].mean()), first=float((x - b0)[:, fst].mean()))
res['clean_loss_first_second'] = [float(b0[:, fst].mean()), float(b0[:, sec].mean())]
# real text copyable split
rows = seqs[100:300]; r0 = run_rows(rows)[:, 8:]; rb = run_rows(rows, 'bg')[:, 8:] - r0; rh = run_rows(rows, 'hd', Q)[:, 8:] - r0
cop = torch.zeros_like(r0, dtype=torch.bool)
for r in range(rows.shape[0]):
    row = rows[r].tolist(); seen = set()
    for j in range(1, 128):
        if j - 1 >= 8: cop[r, j - 1 - 8] = (row[j - 1], row[j]) in seen
        seen.add((row[j - 1], row[j]))
sel = lambda d: float(d[cop].mean() / d[~cop].mean())
res['copy_frac'] = float(cop.float().mean()); res['copy_sel_bg'] = sel(rb); res['copy_sel_hd'] = sel(rh)
res['dCE_bg_copy_noncopy'] = [float(rb[cop].mean()), float(rb[~cop].mean())]; res['dCE_hd_copy_noncopy'] = [float(rh[cop].mean()), float(rh[~cop].mean())]
ra = res['induction_bg']['second'] / max(res['induction_hd']['second'], 1e-9); rb_ = res['copy_sel_bg'] / res['copy_sel_hd']
res['induction_ratio_bg_over_hd'] = ra; res['copy_sel_ratio'] = rb_
res['supported'] = bool(ra >= 2 and rb_ >= 1.5); res['rejected'] = bool(ra <= 1)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w26_{TAG}.json'), 'w'), indent=1)
