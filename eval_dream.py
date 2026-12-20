"""lm-evaluation-harness entry point for Dream.

    python eval_dream.py --model soar_dream --tasks humaneval \
        --model_args pretrained=Dream-org/Dream-v0-Base-7B,method=soar,gen_length=256

Options in ``--model_args``:

    pretrained      Hugging Face name or local directory of the model
    method          greedy | adaptive_parallel | pbs | pbs_parallel | soar
    gen_length      number of generated tokens
    block_length    decode in blocks (default: one block)
    threshold       tau of soar and adaptive_parallel (default: 0.90)
    beam_size       K of soar, pbs and pbs_parallel (default: 2)
    metric          prob | margin | neg_entropy (default: prob)
    ignore_until    keep the text after the task's stop strings (default: false)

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

from generate_dream import generate_greedy, generate_pbs, generate_soar


def as_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes")


@register_model("soar_dream")
class Dream(LM):
    def __init__(self, pretrained, method="soar", gen_length=256, block_length=None,
                 threshold=0.90, beam_size=2, metric="prob", ignore_until=False,
                 device=None, batch_size=1, max_batch_size=None):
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
            pretrained, trust_remote_code=True, torch_dtype=torch.float16).to(self._device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)

        self.method = method
        self.gen_length = int(gen_length)
        self.block_length = int(block_length) if block_length else None
        self.threshold = float(threshold)
        self.beam_size = int(beam_size)
        self.metric = metric
        self.ignore_until = as_bool(ignore_until)
        if self.rank == 0:
            print(f"[soar] model={pretrained} method={method} gen_length={gen_length} "
                  f"block_length={block_length} threshold={threshold} beam_size={beam_size} metric={metric}")

    def generate(self, prompt):
        args = dict(gen_length=self.gen_length, block_length=self.block_length, metric=self.metric,
                    return_stats=True)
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
            input_ids = self.tokenizer(self.tokenizer.bos_token + text)["input_ids"]
            prompt = torch.tensor([input_ids], device=self._device)

            start = time.perf_counter()
            x, steps, nfe = self.generate(prompt)
            tokens = x[0, prompt.shape[1]:].tolist()
            seconds = time.perf_counter() - start
            print(f"\n[soar] steps={steps} nfe={nfe} seconds={seconds:.4f}", flush=True)

            until = gen_kwargs.get("until") or []
            until = [until] if isinstance(until, str) else until
            answer = self.tokenizer.decode(tokens).split(self.tokenizer.eos_token)[0]
            for stop in [] if self.ignore_until else until:
                answer = answer.split(stop)[0]
            outputs.append(answer)
        return outputs

    def loglikelihood(self, requests):
        raise NotImplementedError("Only generation tasks are supported")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("Only generation tasks are supported")


if __name__ == "__main__":
    cli_evaluate()
