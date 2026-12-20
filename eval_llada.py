"""lm-evaluation-harness entry point for LLaDA.

    python eval_llada.py --model soar_llada --tasks humaneval \
        --model_args pretrained=GSAI-ML/LLaDA-8B-Base,method=soar,gen_length=256

Options in ``--model_args``:

    pretrained      Hugging Face name or local directory of the model
    method          greedy | adaptive_parallel | pbs | pbs_parallel | soar
    gen_length      number of generated tokens
    block_length    decode in blocks (default: one block)
    threshold       tau of soar and adaptive_parallel (default: 0.95)
    beam_size       K of soar, pbs and pbs_parallel (default: 2)
    chat            apply the chat template (default: only for *Instruct* models)

Each sample prints ``[soar] steps=.. nfe=.. seconds=..``; tools/summarize.py
turns these lines and the lm-eval results into the tables of the README.
"""

import time

import torch
from accelerate import Accelerator
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from generate_llada import generate_greedy, generate_pbs, generate_soar


def as_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes")


@register_model("soar_llada")
class LLaDA(LM):
    def __init__(self, pretrained, method="soar", gen_length=256, block_length=None,
                 threshold=0.95, beam_size=2, chat=None, device=None, batch_size=1, max_batch_size=None):
        super().__init__()
        if int(batch_size) != 1:
            raise ValueError("Only --batch_size 1 is supported")

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        accelerator = Accelerator()
        if accelerator.num_processes > 1:      # data parallel: one model per GPU
            self.accelerator = accelerator
            self._rank = accelerator.process_index
            self._world_size = accelerator.num_processes
            device = accelerator.device
        self._device = torch.device(device)

        self.model = AutoModel.from_pretrained(
            pretrained, trust_remote_code=True, torch_dtype=torch.bfloat16).to(self._device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)

        self.method = method
        self.gen_length = int(gen_length)
        self.block_length = int(block_length) if block_length else None
        self.threshold = float(threshold)
        self.beam_size = int(beam_size)
        self.chat = "instruct" in str(pretrained).lower() if chat is None else as_bool(chat)
        if self.rank == 0:
            print(f"[soar] model={pretrained} method={method} gen_length={gen_length} "
                  f"block_length={block_length} threshold={threshold} beam_size={beam_size} chat={self.chat}")

    def generate(self, prompt):
        args = dict(gen_length=self.gen_length, block_length=self.block_length, return_stats=True)
        if self.method == "greedy":
            return generate_greedy(self.model, prompt, **args)
        if self.method == "pbs":
            return generate_pbs(self.model, prompt, beam_size=self.beam_size, **args)
        if self.method == "pbs_parallel":
            return generate_pbs(self.model, prompt, beam_size=self.beam_size, tokens_per_step=2, **args)
        if self.method == "adaptive_parallel":
            return generate_soar(self.model, prompt, threshold=self.threshold, beam_size=1, **args)
        if self.method == "soar":
            return generate_soar(self.model, prompt, threshold=self.threshold, beam_size=self.beam_size, **args)
        raise ValueError(f"Unknown method {self.method!r}")

    def generate_until(self, requests, disable_tqdm=False):
        outputs = []
        for request in tqdm(requests, desc="Generating", disable=disable_tqdm or self.rank != 0):
            text, gen_kwargs = request.args
            if self.chat:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
            input_ids = self.tokenizer(text)["input_ids"]
            prompt = torch.tensor([input_ids], device=self._device)

            start = time.perf_counter()
            x, steps, nfe = self.generate(prompt)
            tokens = x[0, prompt.shape[1]:].tolist()
            seconds = time.perf_counter() - start
            print(f"\n[soar] steps={steps} nfe={nfe} seconds={seconds:.4f}", flush=True)

            until = gen_kwargs.get("until") or []
            until = [until] if isinstance(until, str) else until
            if self.chat and str((request.doc or {}).get("task_id", "")).lower().startswith("humaneval"):
                until = []     # chat models answer HumanEval with a complete program: keep all of it
            answer = self.tokenizer.decode(tokens, skip_special_tokens=False)
            for stop in until:
                answer = answer.split(stop)[0]
            answer = self.tokenizer.decode(self.tokenizer(answer)["input_ids"], skip_special_tokens=True)
            outputs.append(answer)
        return outputs

    def loglikelihood(self, requests):
        raise NotImplementedError("Only generation tasks are supported")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("Only generation tasks are supported")


if __name__ == "__main__":
    cli_evaluate()
