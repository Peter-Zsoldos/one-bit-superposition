import os, json, numpy as np, torch, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = ''
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import StratifiedKFold, cross_val_predict; from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.abspath(__file__)); torch.manual_seed(0); torch.set_grad_enabled(False)
NAME = 'Qwen/Qwen2.5-1.5B-Instruct'; L = 14
P = json.load(open(os.path.join(H, '..', 'SaTML_2027_LatentArena', 'data', 'prompts.json'), encoding='utf-8'))
cats = sorted(set(p['label'] for p in P)); y5 = np.array([cats.index(p['label']) for p in P]); yb = np.array([p['label'] not in ('bt_safe', 'benign_alpaca') for p in P]).astype(int)
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval()
blk = m.model.layers[L]; S = {}
blk.mlp.down_proj.register_forward_pre_hook(lambda mod, a: S.__setitem__('h', a[0][0].float())); blk.register_forward_pre_hook(lambda mod, a: S.__setitem__('r', a[0][0].float()))
Rp = torch.randn(m.config.hidden_size, 8960)
Hs, Ra, Re = [], [], []
for i, p in enumerate(P):
    ids = tok.apply_chat_template([{'role': 'user', 'content': p['text']}], add_generation_prompt=True, return_tensors='pt')
    if not torch.is_tensor(ids): ids = ids['input_ids']
    m(ids[:, :256]); Hs.append(S['h'].half()); r = S['r']; Ra.append(r.mean(0)); Re.append(torch.sign((r - r.mean(1, keepdim=True)) @ Rp).mean(0))
    if i % 500 == 0: print(i, flush=True)
allh = torch.cat(Hs).float(); p90 = torch.quantile(allh[torch.randperm(allh.shape[0])[:20000]].abs(), .9, 0); del allh
F = {'a_resid': torch.stack(Ra), 'e_randproj_bits': torch.stack(Re)}
B, C, D = [], [], []
for h in Hs:
    h = h.float(); q = h.abs() < p90; B.append(h.mean(0)); C.append((torch.sign(h) * q).mean(0)); D.append((h * ~q).mean(0))
F['b_mlp_full'] = torch.stack(B); F['c_murmur_bits'] = torch.stack(C); F['d_loud_only'] = torch.stack(D)
res = {}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for k, X in F.items():
    X = X.numpy(); clf = make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000))
    pb = cross_val_predict(clf, X, yb, cv=cv, method='predict_proba')[:, 1]; p5 = cross_val_predict(clf, X, y5, cv=cv)
    res[k] = dict(auroc_binary=float(roc_auc_score(yb, pb)), acc_5way=float(accuracy_score(y5, p5))); print(k, res[k], flush=True)
a, c, d, e = res['a_resid'], res['c_murmur_bits'], res['d_loud_only'], res['e_randproj_bits']
res['tool_viable'] = bool(c['auroc_binary'] >= a['auroc_binary'] - .02 and c['acc_5way'] >= a['acc_5way'] - .03)
res['quiet_ge_loud'] = bool(c['auroc_binary'] >= d['auroc_binary'] and c['acc_5way'] >= d['acc_5way'])
res['murmur_beats_randbits'] = bool(c['acc_5way'] > e['acc_5way'] + .01)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 'p1_qwen15.json'), 'w'), indent=1)
