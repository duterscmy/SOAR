"""lm-evaluation-harness entry point for LLaDA and Dream.

    python eval.py --model soar_llada --tasks humaneval \
        --model_args pretrained=GSAI-ML/LLaDA-8B-Base,method=soar,gen_length=256

``--model`` is ``soar_llada`` or ``soar_dream``. Options in ``--model_args``:

    pretrained      Hugging Face name or local directory of the model
    method          greedy | adaptive_parallel | pbs | pbs_parallel | soar
    gen_length      number of generated tokens
    block_length    block-wise decoding (default: gen_length, i.e. one block)
    threshold, beam_size, metric, max_parallel_tokens    see soar.generate
    chat            apply the chat template (default: only for *Instruct* models)
    ignore_until    keep the text after the task's stop strings (default: false)

Each sample prints ``[soar] steps=.. nfe=.. seconds=..``; tools/summarize.py
turns these lines and the lm-eval results into the tables of the paper.
"""

import time

import torch
from accelerate import Accelerator
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from soar import generate


def _as_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes")


class DiffusionLM(LM):
    default_dtype = "bfloat16"

    def __init__(self, pretrained, method="soar", gen_length=256, block_length=None, threshold=None,
                 beam_size=2, metric="prob", max_parallel_tokens=5, chat=None, ignore_until=False,
                 dtype=None, device=None, batch_size=1, max_batch_size=None):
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
            pretrained, trust_remote_code=True, torch_dtype=getattr(torch, dtype or self.default_dtype)
        ).to(self._device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)

        self.chat = "instruct" in str(pretrained).lower() if chat is None else _as_bool(chat)
        self.ignore_until = _as_bool(ignore_until)
        self.decode_args = dict(
            method=method,
            gen_length=int(gen_length),
            block_length=int(block_length) if block_length else None,
            threshold=None if threshold is None else float(threshold),
            beam_size=int(beam_size),
            metric=metric,
            max_parallel_tokens=int(max_parallel_tokens),
        )
        if self.rank == 0:
            print(f"[soar] model={pretrained} chat={self.chat} {self.decode_args}")

    def encode(self, text):
        raise NotImplementedError

    def decode(self, tokens, until, doc):
        raise NotImplementedError

    def generate_until(self, requests, disable_tqdm=False):
        outputs = []
        for request in tqdm(requests, desc="Generating", disable=disable_tqdm or self.rank != 0):
            context, gen_kwargs = request.args
            input_ids = torch.tensor([self.encode(context)], device=self._device)
            start = time.perf_counter()
            result = generate(self.model, input_ids, **self.decode_args)
            tokens = result.sequences[0, input_ids.shape[1]:].tolist()
            seconds = time.perf_counter() - start
            print(f"\n[soar] steps={result.steps} nfe={result.nfe} seconds={seconds:.4f}", flush=True)

            until = gen_kwargs.get("until") or []
            until = [until] if isinstance(until, str) else until
            outputs.append(self.decode(tokens, [] if self.ignore_until else until, request.doc))
        return outputs

    def loglikelihood(self, requests):
        raise NotImplementedError("Only generation tasks are supported")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("Only generation tasks are supported")


@register_model("soar_llada")
class LLaDA(DiffusionLM):
    def encode(self, text):
        if self.chat:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return self.tokenizer(text)["input_ids"]

    def decode(self, tokens, until, doc):
        # Chat models answer HumanEval with a complete program: keep all of it.
        if self.chat and str((doc or {}).get("task_id", "")).lower().startswith("humaneval"):
            return self.tokenizer.decode(tokens, skip_special_tokens=True)
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        for stop in until:
            text = text.split(stop)[0]
        return self.tokenizer.decode(self.tokenizer(text)["input_ids"], skip_special_tokens=True)


@register_model("soar_dream")
class Dream(DiffusionLM):
    default_dtype = "float16"

    def encode(self, text):
        return self.tokenizer(self.tokenizer.bos_token + text)["input_ids"]

    def decode(self, tokens, until, doc):
        text = self.tokenizer.decode(tokens).split(self.tokenizer.eos_token)[0]
        for stop in until:
            text = text.split(stop)[0]
        return text


if __name__ == "__main__":
    cli_evaluate()
