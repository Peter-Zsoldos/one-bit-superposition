# One Bit of Superposition

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25156394.svg)](https://doi.org/10.5281/zenodo.25156394)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/paper-CC%20BY%204.0-lightgrey.svg)](paper/one_bit_of_superposition.pdf)

Code and results for **One Bit of Superposition: What Quiet MLP Neurons Carry, and Why Models Need It** (Peter Zsoldos, 2026).
Paper: [PDF](paper/one_bit_of_superposition.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.25156394)

![Overview](figures/figure1_overview.png)

Most of the time an MLP neuron is *quiet*: its activation is small. The "are neurons already clean?" debate asks whether those quiet values matter, and answers it by replacing them with zero or with the neuron's mean. Both replacements erase the one thing the quiet range mainly carries, **its sign**.

- Keeping only the sign (one constant per neuron and sign) repairs **75–93%** of the damage of deleting the quiet range, in all ten models tested (GPT-2 to 7B, including a mixture of experts). The neuron's mean repairs between **−6% and 85%**.
- On GSM8K and ARC-Challenge, the sign beats mean ablation in every model tested.
- The quiet sign is mostly **interference from other features**, and across many neurons it carries **context** that the model uses.

<img src="figures/figure2_one_bit.png" width="480" alt="Share of deletion damage repaired by the one-bit fill (blue) and the neuron's mean (gray)">

## Try it in one command

```bash
pip install -r requirements.txt
python quickstart.py                                   # GPT-2, small enough to run on a CPU
python quickstart.py --model Qwen/Qwen2.5-1.5B-Instruct
```

`quickstart.py` downloads the model and some WikiText itself, deletes every neuron's quiet range (below its own 90th percentile of |activation|) in all layers at once, and compares the three replacements. Output on GPT-2:

```
KL from intact model   zero 2.591   mean 0.444   bit 0.219
share of damage repaired   mean 83%   bit 92%
```

It works with GPT-2, Pythia, OPT and the gated models (Qwen2.5, Qwen3, Gemma-2, OLMo-2, SmolLM2 and other Llama-style models). Options: `--seqs` (sample size), `--len` (tokens per sequence), `--pct` (quiet cut-off). Gemma needs its licence accepted on Hugging Face and `huggingface-cli login`.

## Reproduce the paper

The full experiments read data from the Hugging Face cache, so download it once:

```bash
python download.py                     # edit the MODELS list to fetch only what you need
python experiments/w32.py gpt2         # writes experiments/w32_gpt2.json
```

Scripts take a Hugging Face model id as their first argument where relevant and write `<script>_<model>.json` next to themselves. The results from my runs are included, so you can compare without rerunning anything. Every experiment ran on a single 8 GB GPU; 7B models load in 4-bit.

| Result in the paper | Script | Results |
|---|---|---|
| One bit vs mean vs zero, ten models | `w32.py <model>` | `w32_*.json` |
| Mixture of experts (OLMoE) | `moe1.py` | `moe1_*.json` |
| GSM8K | `c1b.py <model>` | `c1b_*.json`, with all generations |
| ARC-Challenge, seven models | `arc1.py <model>` | `arc1_*.json` |
| Own vs other directions (SAE / PCA) | `x1.py`, `x1gp.py` | `x1*_*.json` |
| Exact context count, all GPT-2 neurons | `s1.py` | `s1_gpt2.json` |
| Same word, other document swap | `x2.py <model>` | `x2_*.json` |
| Twenty-questions decoding | `r1m.py <model>` | `r1m_*.json` |
| Context shared between GPT-2 and Pythia | `l1.py` | `l1_*.json` |
| Where quiet inputs come from | `z1.py` | `z1_*.json` |
| Offset vs information | `z4b.py`, `z4g.py <model>` | `z4*_*.json` |
| Training with and without the quiet range | `lmdata.py`, then `lm1.py <variant> <seed>` | `lm1_*.json` |
| Not a linear bypass | `lin1.py <model>`, `lin2.py <model>` | `lin1_*.json`, `lin2_*.json` |
| Learned early (Pythia checkpoints) | `w5.py <model>` | `w5_*.json` |
| Knowledge backup | `unl2.py`, `unl3.py` | `unl*_*.json` |
| Monitoring | `mon1.py <model>` | `mon1_*.json` |
| What SAEs leave out | `saefp.py`, `saefp_ctl.py` | `saefp*_*.json` |
| Activation sparsity | `tk2.py <model>` | `tk2_*.json` |
| Quantization | `qz5.py <model>` | `qz5_*.json` |
| Loud firings | `ni4.py` | `ni4_*.json` |
| Figures | `fig_overview.py`, `fig_paper.py`, `fig_paper2.py` | `figures/` |

Many scripts share a model loader by executing the top of `experiments/w21.py`, so keep the folder together. The folder also holds scripts from exploratory runs that are not in the paper.

## Repository layout

```
quickstart.py        self-contained demo of the main result
download.py          fetches models and datasets for the full experiments
experiments/         all experiment scripts and their JSON results
figures/             figures from the paper
paper/               the paper (PDF)
```

## Notes

This is research code written to answer questions quickly, not a library. Results can differ slightly with GPU, sample and library versions; I used Python 3.14, torch 2.11, transformers 5.9 and sae_lens 6.55. Issues and questions are welcome.

## Citation

```bibtex
@misc{zsoldos2026onebit,
  author    = {Zsoldos, Peter},
  title     = {One Bit of Superposition: What Quiet {MLP} Neurons Carry, and Why Models Need It},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25156394},
  url       = {https://doi.org/10.5281/zenodo.25156394}
}
```

Code: MIT licence. Paper: CC BY 4.0.
