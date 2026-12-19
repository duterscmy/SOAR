"""SOAR inference on LLaDA: the function to import in follow-up work.

    from generate_llada import generate_soar
    output = generate_soar(model, input_ids, gen_length=256, block_length=32)

``output`` has shape (1, prompt + gen_length), like LLaDA's own ``generate``.

Command line:

    python generate_llada.py --prompt "What is 12 * 7 + 5?"
"""

import argparse

import torch

from soar import generate


def generate_soar(model, prompt, gen_length=256, block_length=None, threshold=0.95, beam_size=2,
                  max_parallel_tokens=5, return_nfe=False):
    """Generate with SOAR on LLaDA.

    Args:
        model: LLaDA loaded with ``AutoModel.from_pretrained(..., trust_remote_code=True)``.
        prompt: token ids of one prompt, shape (1, L).
        gen_length: number of tokens to generate.
        block_length: decode in blocks, left to right; must divide ``gen_length``.
            Default: a single block (LLaDA-Base in the paper). Use 32 for LLaDA-Instruct.
        threshold: tau. Tokens above it are committed in parallel; if there are
            none, SOAR searches over positions.
        beam_size: maximum beam size K of the search. 1 disables the search.
        max_parallel_tokens: most tokens committed in one parallel step.
        return_nfe: also return the number of model evaluations.

    There is no ``steps`` argument: SOAR decides how many steps it needs.

    Returns:
        Token ids of shape (1, L + gen_length), or ``(ids, nfe)``.
    """
    result = generate(model, prompt, method="soar", gen_length=gen_length, block_length=block_length,
                      threshold=threshold, beam_size=beam_size, max_parallel_tokens=max_parallel_tokens)
    return (result.sequences, result.nfe) if return_nfe else result.sequences


def main():
    parser = argparse.ArgumentParser(description="Generate with SOAR on LLaDA")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct", help="Hugging Face name or local directory")
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--beam-size", type=int, default=2)
    args = parser.parse_args()

    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()

    text = args.prompt
    if "instruct" in args.model.lower():
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             add_generation_prompt=True, tokenize=False)
    prompt = tokenizer(text, return_tensors="pt").input_ids.to(device)
    output, nfe = generate_soar(model, prompt, args.gen_length, args.block_length, args.threshold,
                                args.beam_size, return_nfe=True)
    print(tokenizer.decode(output[0, prompt.shape[1]:], skip_special_tokens=True))
    print(f"\n[{args.gen_length} tokens, {nfe} model evaluations]")


if __name__ == "__main__":
    main()
