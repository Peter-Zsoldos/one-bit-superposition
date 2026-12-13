# One Bit of Superposition

Code and results for *One Bit of Superposition: What Quiet MLP Neurons Carry, and Why Models Need It* (Peter Zsoldos, Tampere University, 2026). Paper: [`paper/one_bit_of_superposition.pdf`](paper/one_bit_of_superposition.pdf), DOI: [Zenodo DOI].

**The short version.** When an MLP neuron is quiet (its activation below its own 90th percentile), what the model needs from it is mostly its sign. Replacing quiet values with one constant per neuron and sign repairs 75–93% of the damage of deleting them, across ten models up to 7B, while the neuron's mean (the usual ablation) repairs between −6% and 85%. The quiet sign is mostly interference from other features, and across many neurons it carries context that the model uses.

## Try it

```bash
pip install -r requirements.txt
python download.py                    # models + datasets into the HF cache (Gemma needs licence + login)
python experiments/w32.py gpt2        # main result for one model: zero vs mean vs one-bit fill
```

`w32.py` writes `experiments/w32_gpt2.json`. The `repair` numbers in the paper are `1 - KL(fill) / KL(zero)` from that file. Every experiment here ran on a single 8 GB GPU; 7B models are loaded in 4-bit.

## Where each result comes from

Scripts write their results as JSON next to themselves (`<script>_<model>.json`); the files from my runs are included. Scripts that take a model take its Hugging Face id as the first argument.

| Result | Script | Results |
|---|---|---|
| One bit vs mean vs zero, ten models (Fig. 2) | `w32.py <model>` | `w32_*.json` |
| Mixture of experts (OLMoE) | `moe1.py` | `moe1_*.json` |
| GSM8K reasoning | `c1b.py <model>` | `c1b_*.json` (incl. all generations) |
| ARC-Challenge, seven models | `arc1.py <model>` | `arc1_*.json` |
| Own vs other directions (SAE / PCA) | `x1.py`, `x1gp.py` | `x1*_*.json` |
| Exact context count, all GPT-2 neurons | `s1.py` | `s1_gpt2.json` |
| Same-word swap from another document (Fig. context) | `x2.py <model>` | `x2_*.json` |
| Twenty-questions decoding | `r1m.py <model>` | `r1m_*.json` |
| Context shared between GPT-2 and Pythia | `l1.py` | `l1_*.json` |
| Where quiet inputs come from | `z1.py` | `z1_*.json` |
| Offset vs information | `z4b.py`, `z4g.py <model>` | `z4*_*.json` |
| Training from scratch with/without the quiet range | `lmdata.py`, then `lm1.py <variant> <seed>` | `lm1_*.json` |
| Not a linear bypass | `lin1.py <model>`, `lin2.py <model>` | `lin1_*.json`, `lin2_*.json` |
| Side vs size (sign scrambling) | `mag1.py <model>` | `mag1_*.json` |
| Learned early (Pythia checkpoints) | `w5.py <model>` | `w5_*.json` |
| Knowledge backup | `unl2.py`, `unl3.py` | `unl*_*.json` |
| Monitoring | `mon1.py <model>` | `mon1_*.json` |
| What SAEs leave out | `saefp.py`, `saefp_ctl.py` | `saefp*_*.json` |
| Activation sparsity | `tk2.py <model>` | `tk2_*.json` |
| Quantization | `qz5.py <model>` | `qz5_*.json` |
| Loud firings | `ni4.py` | `ni4_*.json` |
| Figures | `fig_overview.py`, `fig_paper.py`, `fig_paper2.py` | `../figures/` |

Many scripts share a model loader and quiet-band statistics by executing the top of `w21.py`, so keep the folder together.

Only the scripts behind the paper are listed above; the folder also holds scripts from exploratory runs.

## Caveats

This is research code written to answer questions quickly, not a library. Paths assume the Hugging Face cache layout created by `download.py`. Results can differ slightly across GPUs and library versions; I used torch 2.11, transformers 5.9 and sae_lens 6.55 on Python 3.14.

## Citation

```
@misc{zsoldos2026onebit,
  author = {Zsoldos, Peter},
  title  = {One Bit of Superposition: What Quiet {MLP} Neurons Carry, and Why Models Need It},
  year   = {2026},
  doi    = {[Zenodo DOI]}
}
```

Code: MIT licence. Paper: CC BY 4.0.
