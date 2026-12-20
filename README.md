# SOAR: Confidence-Switched Position Beam Search for Diffusion Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2602.10953-b31b1b.svg)](https://arxiv.org/abs/2602.10953)
[![Project Page](https://img.shields.io/badge/Project-Introduction-blue)](https://duterscmy.github.io/soar-introduction/)

## 📅 Timeline

- **2026.12.20**: We refactored the code with Claude to make the results easier to reproduce.
- **2026.04.30**: SOAR was accepted to [ICML 2026](https://icml.cc/virtual/2026/poster/65806).
- **2026.02.12**: We released the code.

<p align="center">
  <img src="figures/uos.png" alt="University of Surrey" height="35px" style="margin: 30px;"/>&nbsp;&nbsp;&nbsp;
  <img src="figures/Qualcomm-Logo.png" alt="Qualcomm AI Research" height="35px" style="margin: 30px;"/>&nbsp;&nbsp;&nbsp;
  <img src="figures/ellis-insittute-logo-horiz.png" alt="ELLIS Institute Tübingen" height="35px" style="margin: 30px;"/>&nbsp;&nbsp;&nbsp;
  <img src="figures/Max-Planck-Gesellschaft_logo.png" alt="Max Planck Institute for Intelligent Systems" height="100px" style="margin: 30px;"/>&nbsp;&nbsp;&nbsp;
  <img src="figures/logo-tueai.png" alt="Tübingen AI Center" height="50px" style="margin: 30px;"/>
</p>

**[Mingyu Cao](https://scholar.google.com/citations?user=nq7uHwQAAAAJ&hl=en)** · 
**[Alvaro H.C. Correia](https://scholar.google.com/citations?hl=en&user=E9h9QKEAAAAJ)** · 
**[Christos Louizos](https://scholar.google.com/citations?hl=en&user=xrSUChoAAAAJ&view_op=list_works&sortby=pubdate)** · 
**[Shiwei Liu](https://shiweiliuiiiiiii.github.io/)** · 
**[Lu Yin](https://luuyin.com/)**

**SOAR** (Search Or AcceleRate) is a training-free decoding method for diffusion language models. At each step it looks at the model's confidence:

- **Confident** (some masked positions exceed a threshold τ): commit those tokens **in parallel** and keep a single path.
- **Uncertain** (none does): run **position beam search**, which keeps several choices of *which position to unmask next*.

<p align="center"><img src="figures/method.gif" alt="Illustration of SOAR" width="100%"></p>

## Updated results: Instruct model, block diffusion

After publication, we found block diffusion to be the more lasting configuration, with no few-shot examples needed. These results use the **Instruct model** with **block diffusion** (LLaDA-8B-Instruct, zero-shot, length 256, block 32, τ = 0.95):

| Method | | GSM8K | MATH500 | HumanEval | MBPP | Avg. |
|---|---|---:|---:|---:|---:|---:|
| Standard (one token per step) | Acc. | 72.4 | 32.6 | 39.6 | 40.4 | 46.3 |
| | SpeedUp | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| APD (parallel only) | Acc. | 72.8 | 33.0 | 39.6 | **40.6** | 46.5 |
| | SpeedUp | ×2.65 | ×1.98 | ×2.03 | ×3.07 | ×2.43 |
| **SOAR** | Acc. | **74.5** | **34.8** | 39.6 | 39.8 | **47.2** |
| | SpeedUp | ×2.76 | ×2.06 | ×2.04 | ×3.02 | ×2.47 |

MBPP is scored after extracting the function from the answer. Reproduce with `bash scripts/5_block_diffusion.sh`. Our answer, steps and NFE for every question are in [`results/`](results).

## Results in the paper: Base models, pure diffusion

The paper uses **Base models** with **pure diffusion** (the whole output is decoded as one block):

<p align="center"><img src="figures/table1.png" alt="Table 1: accuracy and speedup on LLaDA-8B-Base and Dream-7B-Base" width="85%"></p>

Averaged over HumanEval, MBPP and GSM8K, SOAR is more accurate *and* faster than greedy decoding: 47.8 → **49.2** at **×1.62** speed on LLaDA-8B-Base (top), 60.1 → **62.4** at **×1.43** speed on Dream-7B-Base (bottom).

## Installation

```bash
git clone https://github.com/duterscmy/SOAR.git && cd SOAR
conda create -n soar python=3.10 -y && conda activate soar
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Models are downloaded from the Hugging Face Hub on first use. To use local copies, set `LLADA_PATH` and `DREAM_PATH`. The checkpoints are not modified.

Then check your setup on 5 GSM8K questions. This prints your answers, steps and NFE next to ours; small differences are normal on other hardware:

```bash
bash scripts/0_check.sh
```

## Use SOAR in your codebase

Each model has one self-contained file that only needs PyTorch. Copy the one you need:

| | File | Functions |
|---|---|---|
| LLaDA | [`generate_llada.py`](generate_llada.py) | `generate_soar`, `generate_pbs`, `generate_greedy` |
| Dream | [`generate_dream.py`](generate_dream.py) | `generate_soar`, `generate_pbs`, `generate_greedy` |

> [!TIP]
> Results can differ noticeably with the chat template, few-shot examples and hardware. If you use SOAR as a baseline, we recommend moving the `generate_soar` function into your own codebase and running it under your own setup.

**LLaDA**

```python
import torch
from transformers import AutoModel, AutoTokenizer
from generate_llada import generate_soar

name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

messages = [{"role": "user", "content": "What is 12 * 7 + 5?"}]
text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
prompt = tokenizer(text, return_tensors="pt").input_ids.cuda()

output = generate_soar(model, prompt, gen_length=256, block_length=32, threshold=0.95, beam_size=2)
print(tokenizer.decode(output[0, prompt.shape[1]:], skip_special_tokens=True))
```

**Dream**

```python
import torch
from transformers import AutoModel, AutoTokenizer
from generate_dream import generate_soar

name = "Dream-org/Dream-v0-Base-7B"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.float16).cuda().eval()

text = tokenizer.bos_token + "Question: What is 12 * 7 + 5?\nAnswer:"
prompt = tokenizer(text, return_tensors="pt").input_ids.cuda()

output = generate_soar(model, prompt, gen_length=256, threshold=0.90, beam_size=2)
print(tokenizer.decode(output[0, prompt.shape[1]:]).split(tokenizer.eos_token)[0])
```

`threshold` is τ and `beam_size` is K in the paper; `beam_size=1` gives adaptive parallel decoding (APD). `block_length` turns on block diffusion for either model; by default the whole output is one block. Add `return_stats=True` to also get the decoding steps and the number of model evaluations.

## Reproducing the paper

One script per experiment. Each skips finished runs and ends by printing a table of accuracy, speedup, steps and NFE.

| Script | Reproduces |
|---|---|
| `scripts/0_check.sh` | Quick check of your setup, not an experiment |
| `scripts/1_main.sh` | Table 1, Figure 3 (`bash scripts/1_main.sh dream` for one model) |
| `scripts/2_threshold.sh` | Figure 4 (b, c): confidence threshold |
| `scripts/3_beam_size.sh` | Figure 5: beam size |
| `scripts/4_unmask_metric.sh` | Table 2: margin and negative entropy |
| `scripts/5_block_diffusion.sh` | **Updated results** above: block diffusion on LLaDA-8B-Instruct |
| `scripts/run_all.sh` | scripts 1 to 5 |

```bash
LIMIT=5 LENGTHS=256 METHODS="greedy soar" bash scripts/1_main.sh   # quick check on 5 examples
bash scripts/1_main.sh                                             # full Table 1
```

Other variables: `BENCHMARKS`, `OUT_ROOT` (default `outputs`), `DRY_RUN=1` (print the commands only) and `LAUNCHER` (e.g. `"accelerate launch --num_processes 4"`); see `scripts/common.sh`.

- **SpeedUp** is measured decoding time relative to greedy, as in the paper (one A100 80GB). Compare runs on the same, otherwise idle GPU. **NFE** counts model evaluations and does not depend on hardware.
- HumanEval and MBPP **execute model-generated code**; run them in a sandbox.

## Code structure

```
generate_llada.py    decoding for LLaDA: greedy, PBS, SOAR
generate_dream.py    decoding for Dream: greedy, PBS, SOAR
eval_llada.py        lm-evaluation-harness entry point for LLaDA
eval_dream.py        lm-evaluation-harness entry point for Dream
scripts/             one script per experiment
results/             our outputs for the updated results, one line per question
tasks/               MATH500 task definition
tools/               result tables, comparison with results/, code extraction for HumanEval and MBPP
```

## Citation

```bibtex
@inproceedings{cao2026soar,
    title={Search or Accelerate: Confidence-Switched Position Beam Search for Diffusion Language Models},
    author={Cao, Mingyu and Correia, Alvaro and Louizos, Christos and Liu, Shiwei and Yin, Lu},
    booktitle={Proceedings of the 43rd International Conference on Machine Learning},
    pages={11141--11157},
    year={2026},
    volume={306},
    series={Proceedings of Machine Learning Research},
    publisher={PMLR},
    url={https://proceedings.mlr.press/v306/cao26d.html},
}
```

## Acknowledgments

Built on [LLaDA](https://github.com/ML-GSAI/LLaDA), [Dream](https://github.com/DreamLM/Dream) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). We thank the teams for open-sourcing their models and code.

## License

[MIT](LICENSE). `tools/sanitize.py` is adapted from Dream and keeps its Apache 2.0 license.
