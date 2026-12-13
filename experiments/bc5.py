import os, sys, json, random, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); exec(src[:src.index('def lesion(kind')].replace('.cuda()', ''))
torch.set_grad_enabled(False); random.seed(0); POOL = seqs[:300]; res = {}
for L in (2, 6, 10):
    s = st[L]; S = {}
    hk = downs[L].register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0].half()))
    HP = []
    for b in range(0, 300, 20): m(POOL[b:b + 20]); HP.append(S['h'])
    hk.remove(); HP = torch.cat(HP)
    idx = {1: {}, 2: {}, 3: {}}
    for i in range(300):
        for t in range(8, 128):
            for n in (1, 2, 3): idx[n].setdefault(tuple(POOL[i, t - n + 1:t + 1].tolist()), []).append((i, t))
    KL = dict(own=0., tok=0., bi=0., tri=0., rand=0.); npos = 0; nb = 0
    for b0 in range(100, 300, 20):
        x = POOL[b0:b0 + 20]; lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
        tgt, don = [], {k: [] for k in ('tok', 'bi', 'tri', 'rand')}
        for i in range(20):
            for t in range(8, 128):
                gi = b0 + i; c = {}
                for n, k in ((1, 'tok'), (2, 'bi'), (3, 'tri')):
                    lst = [(j, u) for (j, u) in idx[n][tuple(POOL[gi, t - n + 1:t + 1].tolist())] if j != gi]
                    if not lst: break
                    c[k] = random.choice(lst)
                if len(c) < 3: continue
                while True:
                    j, u = random.randrange(300), random.randrange(8, 128)
                    if j != gi and int(POOL[j, u]) != int(POOL[gi, t]): break
                c['rand'] = (j, u); tgt.append((i, t))
                for k in don: don[k].append(c[k])
        if not tgt: continue
        ti = torch.tensor([a for a, _ in tgt]); tt = torch.tensor([b for _, b in tgt]); npos += len(tgt)
        def run(cond):
            def hook(mod, a):
                hf = a[0].float(); wk = hf.abs() < s['p90']; new = torch.where(wk, torch.where(hf >= 0, s['mp'], s['mn']), hf)
                if cond != 'own':
                    dj = torch.tensor([a_ for a_, _ in don[cond]]); du = torch.tensor([b_ for _, b_ in don[cond]])
                    donor = HP[dj, du].float(); rec = new[ti, tt]; wkr = wk[ti, tt]
                    new[ti, tt] = torch.where(wkr, torch.where(donor >= 0, s['mp'], s['mn']), rec)
                return (new,)
            h_ = downs[L].register_forward_pre_hook(hook); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); h_.remove()
            return float((lp0.exp() * (lp0 - lp)).sum(-1).mean())
        for c in KL: KL[c] += run(c)
        nb += 1
    KL = {k: v / nb for k, v in KL.items()}; d = KL['rand'] - KL['own']
    r = dict(KL=KL, n_positions=npos, share_tok=(KL['tok'] - KL['own']) / d, share_bigram=(KL['bi'] - KL['own']) / d, share_trigram=(KL['tri'] - KL['own']) / d)
    res[f'L{L}'] = r; print('L', L, json.dumps(r), flush=True)
json.dump(res, open(os.path.join(H, 'bc5_gpt2.json'), 'w'), indent=1)
