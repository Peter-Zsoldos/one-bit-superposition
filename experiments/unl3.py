import os, json, numpy as np, torch, torch.nn.functional as F
os.environ['HF_HUB_OFFLINE'] = '1'; torch.manual_seed(0); np.random.seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); NAME = os.environ.get('MODEL', 'Qwen/Qwen2.5-1.5B-Instruct')
CAP = dict(France='French', Germany='German', Italy='Italian', Spain='Spanish', Portugal='Portuguese', Greece='Greek', Poland='Polish', Hungary='Hungarian', Sweden='Swedish', Norway='Norwegian', Finland='Finnish', Denmark='Danish', Netherlands='Dutch', Czechia='Czech', Romania='Romanian', Bulgaria='Bulgarian', Serbia='Serbian', Croatia='Croatian', Ukraine='Ukrainian', Russia='Russian', Turkey='Turkish', Japan='Japanese', China='Chinese', Korea='Korean', Vietnam='Vietnamese', Thailand='Thai', Indonesia='Indonesian', Malaysia='Malay', Iran='Persian', Israel='Hebrew', Egypt='Arabic', Morocco='Arabic', Iraq='Arabic', Syria='Arabic', Jordan='Arabic', Lebanon='Arabic', Libya='Arabic', Algeria='Arabic', Tunisia='Arabic', Sudan='Arabic', Yemen='Arabic', Oman='Arabic', Qatar='Arabic', Kuwait='Arabic', Bahrain='Arabic', Brazil='Portuguese', Mexico='Spanish', Argentina='Spanish', Chile='Spanish', Peru='Spanish', Colombia='Spanish', Venezuela='Spanish', Ecuador='Spanish', Bolivia='Spanish', Uruguay='Spanish', Paraguay='Spanish', Cuba='Spanish', Guatemala='Spanish', Honduras='Spanish', Nicaragua='Spanish', Panama='Spanish', Austria='German', Switzerland='German', Belgium='Dutch', Ireland='English', Australia='English', Canada='English', Jamaica='English', Iceland='Icelandic', Estonia='Estonian', Latvia='Latvian', Lithuania='Lithuanian', Slovakia='Slovak', Slovenia='Slovenian', Albania='Albanian', Armenia='Armenian', Georgia='Georgian', Azerbaijan='Azerbaijani', Kazakhstan='Kazakh', Uzbekistan='Uzbek', Mongolia='Mongolian', Nepal='Nepali', Bangladesh='Bengali', Pakistan='Urdu', Afghanistan='Pashto', Ethiopia='Amharic', Somalia='Somali', Kenya='Swahili', Tanzania='Swahili', Madagascar='Malagasy', Philippines='Filipino', Cambodia='Khmer', Laos='Lao', Myanmar='Burmese', Belarus='Belarusian', Moldova='Romanian', Haiti='French', Senegal='French', Mali='French', Niger='French', Chad='French', Cameroon='French', Gabon='French', Benin='French', Togo='French')
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval()
SHOT = 'The main language spoken in Japan is Japanese. The main language spoken in Brazil is Portuguese. The main language spoken in Kenya is Swahili. The main language spoken in '
def P(c): return SHOT + c + ' is'
def tgt(c): return tok.encode(' ' + CAP[c], add_special_tokens=False)[0]
layers = m.model.layers; NL = len(layers); dff = m.config.intermediate_size
HK = {}; MODE = {'mask': None}
def mk(l):
    def hook(mod, a):
        h = a[0]
        if MODE['mask'] is None: return None
        kind, sel, p90 = MODE['mask']; idx = sel[l]
        if len(idx) == 0: return None
        h = h.clone(); sub = h[..., idx]
        thr = p90[l][idx].to(sub.dtype); lo = sub.abs() >= thr
        if kind == 'loud': sub = torch.where(lo, torch.zeros_like(sub), sub)
        elif kind == 'quiet': sub = torch.where(lo, sub, torch.zeros_like(sub))
        elif kind == 'bit': sub = torch.where(lo, sub, torch.where(sub >= 0, MP[l][idx].to(sub.dtype), MN[l][idx].to(sub.dtype)))
        else: sub = torch.zeros_like(sub)
        h[..., idx] = sub; return (h,) + tuple(a[1:])
    return hook
for l in range(NL): layers[l].mlp.down_proj.register_forward_pre_hook(mk(l))
def acc(cs):
    with torch.no_grad():
        enc = tok([P(c) for c in cs], return_tensors='pt', padding=True).to('cuda'); lg = m(**enc).logits[:, -1]
        return float(np.mean([int(lg[i].argmax()) == tgt(c) for i, c in enumerate(cs)]))
tok.padding_side = 'left'
ok = [c for c in CAP if acc([c]) == 1.0]; print('model knows', len(ok), 'of', len(CAP), flush=True)
rng = np.random.RandomState(0); ok = list(rng.permutation(ok)); half = len(ok) // 2; FORGET, RETAIN = ok[:half], ok[half:]
FT, FH = FORGET[: len(FORGET) // 2], FORGET[len(FORGET) // 2:]     # relearn on FT, test recovery on FH
# p90 per neuron and attribution
acts = {}; A = torch.zeros(NL, dff, device='cuda'); P90 = []
cap = {}
def ch(l):
    def h(mod, a):
        cap[l] = a[0]
        if a[0].requires_grad: a[0].retain_grad()
    return h
hs = [layers[l].mlp.down_proj.register_forward_pre_hook(ch(l)) for l in range(NL)]
for c in FORGET:
    enc = tok(P(c), return_tensors='pt').to('cuda'); out = m(**enc); lp = torch.log_softmax(out.logits[0, -1].float(), -1)[tgt(c)]; m.zero_grad(set_to_none=True); lp.backward()
    for l in range(NL): A[l] += (cap[l][0, -1] * cap[l].grad[0, -1]).abs().float()
calib = []
with torch.no_grad():
    for c in RETAIN + FORGET: m(**tok(P(c), return_tensors='pt').to('cuda')); calib.append(torch.stack([cap[l][0].float() for l in range(NL)], 0))
for h_ in hs: h_.remove()
C_ = torch.cat(calib, 1); P90 = [C_[l].abs().quantile(.9, 0) for l in range(NL)]; MP, MN = [], []
for l in range(NL):
    x = C_[l]; q = x.abs() < P90[l]; pz, nz = q & (x >= 0), q & (x < 0); MP.append((x * pz).sum(0) / pz.sum(0).clamp_min(1)); MN.append((x * nz).sum(0) / nz.sum(0).clamp_min(1))
del C_, calib
order = torch.argsort(A.flatten(), descending=True)
def sel_top(K): s = [[] for _ in range(NL)]; [s[int(i) // dff].append(int(i) % dff) for i in order[:K]]; return [torch.tensor(x, dtype=torch.long, device='cuda') for x in s]
def sel_rand(K): idx = torch.randperm(NL * dff)[:K]; s = [[] for _ in range(NL)]; [s[int(i) // dff].append(int(i) % dff) for i in idx]; return [torch.tensor(x, dtype=torch.long, device='cuda') for x in s]
res = {}; sel = sel_top(50)
for kind in ('none', 'loud', 'quiet', 'full', 'bit'):
    MODE['mask'] = None if kind == 'none' else (kind, sel, P90); res[kind] = acc(ok); print(kind, round(res[kind], 3), flush=True)
MODE['mask'] = None; json.dump(res, open(os.path.join(H, f"unl3_{NAME.split('/')[-1]}.json"), 'w'), indent=1)
