# SOAR: Confidence-Switched Position Beam Search for Diffusion Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2602.10953-b31b1b.svg)](https://arxiv.org/abs/2602.10953)
[![Project Page](https://img.shields.io/badge/Project-Introduction-blue)](https://duterscmy.github.io/soar-introduction/)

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

University of Surrey · Qualcomm AI Research · ELLIS Institute Tübingen · Max Planck Institute for Intelligent Systems · Tübingen AI Center

📧 **Contact**: The code can be contacted at [m.cao@surrey.ac.uk](mailto:m.cao@surrey.ac.uk)

**SOAR** (Search Or AcceleRate) is a training-free decoding method for diffusion language models. At each step it looks at the model's confidence:

- **Confident** (some masked positions exceed a threshold τ): commit those tokens **in parallel** and keep a single path.
- **Uncertain** (none does): run **position beam search**, which keeps several choices of *which position to unmask next*.

<p align="center"><img src="figures/method.gif" alt="Illustration of SOAR" width="100%"></p>

## Updated results: block diffusion, zero-shot

Since the paper was published, we have found block diffusion to be the more lasting configuration, and it needs no few-shot examples. We have therefore updated our results for this setting: LLaDA-8B-Instruct, 256 tokens in blocks of 32, zero-shot, τ = 0.95, K = 2.

| Method | | GSM8K | MATH500 | HumanEval | MBPP | Avg. |
|---|---|---:|---:|---:|---:|---:|
| Standard (one token per step) | Acc. | 72.4 | 32.6 | 39.6 | 40.4 | 46.3 |
| | SpeedUp | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| APD (parallel only) | Acc. | 72.8 | 33.0 | 39.6 | **40.6** | 46.5 |
| | SpeedUp | ×2.65 | ×1.98 | ×2.03 | ×3.07 | ×2.43 |
| **SOAR** | Acc. | **74.5** | **34.8** | 39.6 | 39.8 | **47.2** |
| | SpeedUp | ×2.76 | ×2.06 | ×2.04 | ×3.02 | ×2.47 |

SOAR is the most accurate on average, at the same speed as APD. The gain comes from GSM8K and MATH500; HumanEval is a tie, and on MBPP SOAR is slightly behind.

- Accuracy is pass@1 for HumanEval and MBPP, `math_verify` for MATH500, and the last number in the answer for GSM8K. SpeedUp is measured decoding time relative to standard decoding, on one GH200 GPU.
- Without few-shot examples the model often wraps MBPP answers in Markdown, so MBPP is scored after extracting the function (`tools/rescore_code.py`), in the same way for every method. The raw lm-eval scores are 6.6, 6.6 and 7.2.

Reproduce with `bash scripts/6_block_diffusion.sh`.

## Results in the paper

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

## Use SOAR on LLaDA

To build on SOAR or compare with it, import one function from [`generate_llada.py`](generate_llada.py):

```python
import torch
from transformers import AutoModel, AutoTokenizer
from generate_llada import generate_soar

name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

messages = [{"role": "user", "content": "What is 12 * 7 + 5?"}]
text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
input_ids = tokenizer(text, return_tensors="pt").input_ids.cuda()

output = generate_soar(model, input_ids, gen_length=256, block_length=32, threshold=0.95, beam_size=2)
print(tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True))
```

`output` is the prompt plus the generated tokens, like LLaDA's own `generate`. Pass `return_nfe=True` to also get the number of model evaluations. Or from the command line:

```bash
python generate_llada.py --prompt "What is 12 * 7 + 5?"
```

## All decoding methods, LLaDA and Dream

```python
import torch
from transformers import AutoModel, AutoTokenizer
from soar import generate

name = "Dream-org/Dream-v0-Base-7B"          # or a LLaDA model
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

input_ids = tokenizer("Question: What is 12 * 7 + 5?\nAnswer:", return_tensors="pt").input_ids.cuda()
result = generate(model, input_ids, method="soar", gen_length=128)

print(tokenizer.decode(result.sequences[0, input_ids.shape[1]:], skip_special_tokens=True))
print(result.steps, "steps")
```

`method` is one of:

| `method` | In the paper |
|---|---|
| `greedy` | Greedy |
| `adaptive_parallel` | Greedy (Adaptive Parallel) |
| `pbs` | PBS (Single Token) |
| `pbs_parallel` | PBS (Parallel), two tokens per step |
| `soar` | **SOAR** |

The main options are `threshold` (τ; default 0.95 for LLaDA, 0.90 for Dream) and `beam_size` (K; default 2).

## Reproducing the paper

One script per experiment. Each skips finished runs and ends by printing a table of accuracy, speedup, steps and NFE.

| Script | Reproduces |
|---|---|
| `scripts/1_main.sh` | Table 1, Figure 3 (`bash scripts/1_main.sh dream` for one model) |
| `scripts/2_threshold.sh` | Figure 4 (b, c): confidence threshold |
| `scripts/3_beam_size.sh` | Figure 5: beam size |
| `scripts/4_unmask_metric.sh` | Table 2: margin and negative entropy |
| `scripts/5_llada_instruct.sh` | LLaDA-8B-Instruct with chat prompts, block length 32 (not in the paper) |
| `scripts/6_block_diffusion.sh` | **Updated results** above: block diffusion on LLaDA-8B-Instruct |
| `scripts/run_all.sh` | all of the above |

```bash
LIMIT=5 LENGTHS=256 METHODS="greedy soar" bash scripts/1_main.sh   # quick check on 5 examples
bash scripts/1_main.sh                                             # full Table 1
```

Other variables: `BENCHMARKS`, `OUT_ROOT` (default `outputs`), `DRY_RUN=1` (print the commands only) and `LAUNCHER` (e.g. `"accelerate launch --num_processes 4"`); see `scripts/common.sh`.

- **SpeedUp** is measured decoding time relative to greedy, as in the paper (one A100 80GB). Compare runs on the same, otherwise idle GPU. **NFE** counts model evaluations and does not depend on hardware.
- HumanEval and MBPP **execute model-generated code**; run them in a sandbox.

## Code structure

```
generate_llada.py    SOAR inference function for LLaDA
soar/decoding.py     all decoding methods, for both models
eval.py              lm-evaluation-harness entry point
scripts/             one script per experiment
tasks/               MATH500 task definition
tools/               result tables, code extraction for HumanEval (Dream) and MBPP (zero-shot)
```

## Citation

```bibtex
@misc{cao2026searchaccelerateconfidenceswitchedposition,
    title={Search or Accelerate: Confidence-Switched Position Beam Search for Diffusion Language Models}, 
    author={Mingyu Cao and Alvaro Correia and Christos Louizos and Shiwei Liu and Lu Yin},
    year={2026},
    eprint={2602.10953},
    archivePrefix={arXiv},
    primaryClass={cs.CL},
    url={https://arxiv.org/abs/2602.10953}, 
}
```

## Acknowledgments

Built on [LLaDA](https://github.com/ML-GSAI/LLaDA), [Dream](https://github.com/DreamLM/Dream) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). We thank the teams for open-sourcing their models and code.
