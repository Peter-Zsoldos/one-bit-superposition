# W2: train small GPT-2-architecture LMs with controlled MLP width (same data, same everything else), save in HF format
import os, sys, glob, time, math, numpy as np, torch, pandas as pd
os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, GPT2TokenizerFast
H = os.path.dirname(os.path.abspath(__file__))
PAR, SEED = int(sys.argv[1]), int(sys.argv[2]); DMLP = 1024; NL, DM, NH, T, BS, STEPS = 4, 256, 4, 128, 64, int(os.environ.get('STEPS', 8000))
out = os.path.join(H, 'models', f'w28_par{PAR}_s{SEED}' + os.environ.get('SUF', ''))
if os.path.exists(os.path.join(out, 'model.safetensors')): sys.exit(0)
torch.manual_seed(SEED); np.random.seed(SEED)
tok = GPT2TokenizerFast.from_pretrained('gpt2')
cache = os.path.join(H, 'models', 'wt103_train_ids.npy')
if not os.path.exists(cache):
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    fs = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-*.parquet')))
    txt = [t for f in fs for t in pd.read_parquet(f)['text'].tolist() if t.strip()]
    ids = []
    import itertools
    for i in range(0, len(txt), 20000): ids.extend(itertools.chain.from_iterable(tok(txt[i:i + 20000])["input_ids"]))
    np.save(cache, np.array(ids, dtype=np.uint16))
data = torch.from_numpy(np.load(cache).astype(np.int64)); print('tokens', len(data), flush=True)
cfg = GPTNeoXConfig(num_hidden_layers=NL, hidden_size=DM, num_attention_heads=NH, intermediate_size=DMLP, max_position_embeddings=T, vocab_size=len(tok), use_parallel_residual=bool(PAR), rotary_pct=0.25, hidden_act='gelu', tie_word_embeddings=False, bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
m = GPTNeoXForCausalLM(cfg).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1, betas=(.9, .95))
sched = lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))
g = torch.Generator().manual_seed(SEED); t0 = time.time()
for s in range(STEPS):
    for pg in opt.param_groups: pg['lr'] = 1e-3 * sched(s)
    ix = torch.randint(0, len(data) - T - 1, (BS,), generator=g); x = torch.stack([data[i:i + T] for i in ix]).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16): loss = m(x, labels=x).loss
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if s % 500 == 0 or s == STEPS - 1: print(f'par {PAR} seed {SEED} step {s} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
m.save_pretrained(out); tok.save_pretrained(out)
