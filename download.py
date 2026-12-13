"""Download the models and datasets the experiments read from the Hugging Face cache.

The scripts run with HF_HUB_OFFLINE=1 and find data under ~/.cache/huggingface/hub,
so run this once first. Gemma models require accepting Google's licence on the Hub
and `huggingface-cli login`. Edit MODELS to download only what you need.
"""
from huggingface_hub import snapshot_download

DATASETS = [
    ("Salesforce/wikitext", ["wikitext-103-raw-v1/*"]),
    ("allenai/ai2_arc", ["ARC-Challenge/*"]),
    ("openai/gsm8k", ["main/*"]),
    ("HuggingFaceH4/MATH-500", ["*"]),
    ("Helsinki-NLP/opus_books", ["en-fr/*"]),
    ("fancyzhx/yelp_polarity", ["*"]),
    ("lmsys/toxic-chat", ["data/0124/*"]),
]
MODELS = [
    "gpt2", "EleutherAI/pythia-160m", "facebook/opt-125m",
    "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "allenai/OLMo-2-0425-1B-Instruct",
    "google/gemma-2-2b", "google/gemma-2-2b-it", "allenai/OLMoE-1B-7B-0125-Instruct",
    "sentence-transformers/all-MiniLM-L6-v2",
]
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges*", "vocab*"]

for repo, pat in DATASETS:
    print("dataset", repo); snapshot_download(repo, repo_type="dataset", allow_patterns=pat)
for repo in MODELS:
    print("model", repo); snapshot_download(repo, allow_patterns=PATTERNS)
