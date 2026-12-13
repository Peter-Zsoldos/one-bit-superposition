import os, glob, numpy as np, pandas as pd
from transformers import AutoTokenizer
H = os.path.dirname(os.path.abspath(__file__)); tok = AutoTokenizer.from_pretrained('gpt2')
fs = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-*.parquet')))
T = '\n'.join(t for f in fs for t in pd.read_parquet(f)['text'].tolist() if t.strip())[:130_000_000]
ids = np.array(tok(T)['input_ids'], dtype=np.uint16); np.save(os.path.join(H, 'lm_train.npy'), ids)
v = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/validation-*.parquet')))
V = '\n'.join(t for t in pd.read_parquet(v[0])['text'].tolist() if t.strip()); np.save(os.path.join(H, 'lm_valid.npy'), np.array(tok(V)['input_ids'], dtype=np.uint16))
print(len(ids))
