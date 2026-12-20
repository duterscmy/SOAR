"""Decoding for Dream. This file is self-contained: copy it to use SOAR elsewhere.

    generate_greedy   one token per step (standard decoding)
    generate_pbs      position beam search
    generate_soar     SOAR; with beam_size=1 it is adaptive parallel decoding (APD)

All take one prompt of shape (1, L) and return shape (1, L + gen_length). With
``return_stats=True`` they return ``(sequence, steps, nfe)``, where nfe counts
the sequences run through the model.

Two things differ from LLaDA: Dream predicts position i from output i - 1, and
it applies a top-p filter before the softmax.

    python generate_dream.py --prompt "Question: What is 12 * 7 + 5? Answer:"
"""

import argparse
from itertools import combinations
from math import comb

import torch
import torch.nn.functional as F

MASK_ID = 151666
TOP_P = 0.95


def get_confidence(logits, metric="prob"):
    """logits (N, V) -> confidence (N,) and top-1 token (N,).

    metric: ``prob`` (top-1 probability), or for Table 2 ``margin`` (top-1 minus
    top-2 probability) or ``neg_entropy`` (negative entropy)."""
    # Top-p filter: drop the tokens after the cumulative probability exceeds TOP_P.
    sorted_logits, order = torch.sort(logits, descending=True)
    remove = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1) > TOP_P
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    remove = torch.zeros_like(remove).scatter_(-1, order, remove)
    logits = logits.masked_fill(remove, torch.finfo(logits.dtype).min)

    probs = torch.softmax(logits, dim=-1)
    conf, token = probs.max(dim=-1)
    if metric == "margin":
        top2 = probs.topk(2, dim=-1).values
        conf = top2[:, 0] - top2[:, 1]
    elif metric == "neg_entropy":
        conf = torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
    return conf, token


@torch.no_grad()
def generate_greedy(model, prompt, gen_length=256, block_length=None, metric="prob", return_stats=False):
    """Dream's standard decoding with as many steps as tokens: its noise schedule gives
    the number of tokens per step, which is one except at the two ends of a block."""
    prompt_len = prompt.shape[1]
    block_length = block_length or gen_length
    assert gen_length % block_length == 0
    x = F.pad(prompt, (0, gen_length), value=MASK_ID)
    times = torch.linspace(1, 1e-3, block_length + 1)

    for step in range(gen_length):
        block, i = divmod(step, block_length)          # i: step within the block
        block_end = prompt_len + (block + 1) * block_length
        positions = (x[0, :block_end] == MASK_ID).nonzero().squeeze(1)
        logits = model(x).logits[0, positions - 1]

        n = len(positions)
        if i < block_length - 1:
            n = int(torch.tensor(float(n)) * (1 - times[i + 1] / times[i]))
        if n == 0:
            continue
        conf, token = get_confidence(logits, metric)

        # Rank over the whole sequence, as Dream does (this decides how ties are broken).
        full_conf = torch.full((x.shape[1],), -torch.inf, dtype=conf.dtype, device=x.device)
        full_conf[positions] = conf
        best = torch.searchsorted(positions, full_conf.topk(n).indices)
        x[0, positions[best]] = token[best]

    return (x, gen_length, gen_length) if return_stats else x


@torch.no_grad()
def generate_pbs(model, prompt, gen_length=256, block_length=None, beam_size=2, tokens_per_step=1,
                 metric="prob", return_stats=False):
    """Position beam search: keep the ``beam_size`` best choices of which
    ``tokens_per_step`` positions to unmask next."""
    prompt_len = prompt.shape[1]
    block_length = block_length or gen_length
    assert gen_length % block_length == 0
    x = F.pad(prompt, (0, gen_length), value=MASK_ID)

    beam = [(x, 0.0)]                         # (sequence, sum of the confidence of each step)
    steps = nfe = 0
    while (beam[0][0] == MASK_ID).any():
        steps += 1
        candidates = []
        for seq, score in beam:
            # Masked positions of the first unfinished block.
            masked = (seq[0] == MASK_ID).nonzero().squeeze(1)
            block = (masked[0] - prompt_len) // block_length
            positions = masked[masked < prompt_len + (block + 1) * block_length]
            conf, token = get_confidence(model(seq).logits[0, positions - 1], metric)
            nfe += 1

            # Take just enough top positions to form beam_size groups of n positions (Eq. 9).
            n = min(tokens_per_step, len(positions))
            m = n
            while comb(m, n) < beam_size and m < len(positions):
                m += 1
            top = conf.topk(m).indices
            groups = [top[list(group)] for group in combinations(range(m), n)]
            groups.sort(key=lambda group: conf[group].double().sum().item(), reverse=True)

            for group in groups[:beam_size]:
                new_seq = seq.clone()
                new_seq[0, positions[group]] = token[group]
                candidates.append((new_seq, score + conf[group].double().mean().item()))

        # Keep the best beam_size different sequences.
        candidates.sort(key=lambda c: c[1], reverse=True)
        beam = []
        for cand in candidates:
            if len(beam) < beam_size and not any(torch.equal(cand[0], kept[0]) for kept in beam):
                beam.append(cand)

    x = beam[0][0]
    return (x, steps, nfe) if return_stats else x


@torch.no_grad()
def generate_soar(model, prompt, gen_length=256, block_length=None, threshold=0.90, beam_size=2,
                  metric="prob", return_stats=False):
    """SOAR (Algorithm 1). At every step, for every sequence in the beam:

    * some masked positions have confidence > threshold: unmask all of them in parallel;
    * none has: search, i.e. try each of the ``beam_size`` most confident positions.

    Args:
        model: Dream loaded with ``AutoModel.from_pretrained(..., trust_remote_code=True)``.
        prompt: token ids of one prompt, shape (1, L).
        block_length: decode in blocks, left to right; must divide ``gen_length``.
            Default: one block (pure diffusion, as in the paper).
        threshold: tau in the paper. Table 2 uses 0.9 for ``margin`` and -0.1 for ``neg_entropy``.
        beam_size: K in the paper. 1 disables the search (APD).
        metric: see ``get_confidence``.
    """
    prompt_len = prompt.shape[1]
    block_length = block_length or gen_length
    assert gen_length % block_length == 0
    x = F.pad(prompt, (0, gen_length), value=MASK_ID)

    # (sequence, sum of the average confidence of each step, number of steps, from parallel decoding?)
    beam = [(x, 0.0, 0, False)]
    steps = nfe = 0
    while (beam[0][0] == MASK_ID).any():
        steps += 1
        candidates = []
        for seq, total, n, _ in beam:
            logits = model(seq).logits[0]
            nfe += 1
            masked = (seq[0] == MASK_ID).nonzero().squeeze(1)
            if len(masked) == 0:              # already finished: keep it as it is
                candidates.append((seq, total, n, False))
                continue
            # Masked positions of the first unfinished block.
            block = (masked[0] - prompt_len) // block_length
            positions = masked[masked < prompt_len + (block + 1) * block_length]
            conf, token = get_confidence(logits[positions - 1], metric)

            confident = conf > threshold
            if confident.any():
                # Confident: unmask all these positions in parallel (Eq. 12).
                new_seq = seq.clone()
                new_seq[0, positions[confident]] = token[confident]
                candidates.append((new_seq, total + conf[confident].double().mean().item(), n + 1, True))
            else:
                # Uncertain: one new candidate for each of the top positions.
                for i in conf.topk(min(beam_size, len(positions))).indices:
                    new_seq = seq.clone()
                    new_seq[0, positions[i]] = token[i]
                    candidates.append((new_seq, total + conf[i].item(), n + 1, False))

        # Rank by average confidence per step (Eq. 6, 7). If the best candidate comes from
        # parallel decoding keep only that one, otherwise the best beam_size (Eq. 13).
        candidates.sort(key=lambda c: c[1] / max(c[2], 1), reverse=True)
        width = 1 if candidates[0][3] else beam_size
        beam = []
        for cand in candidates:
            if len(beam) < width and not any(torch.equal(cand[0], kept[0]) for kept in beam):
                beam.append(cand)

    x = beam[0][0]
    return (x, steps, nfe) if return_stats else x


def main():
    parser = argparse.ArgumentParser(description="Generate with SOAR on Dream")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default="Dream-org/Dream-v0-Base-7B", help="Hugging Face name or local directory")
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--block-length", type=int, default=None, help="default: one block")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--beam-size", type=int, default=2)
    args = parser.parse_args()

    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.float16).to(device).eval()

    prompt = tokenizer(tokenizer.bos_token + args.prompt, return_tensors="pt").input_ids.to(device)
    x, steps, nfe = generate_soar(model, prompt, args.gen_length, args.block_length, args.threshold,
                                  args.beam_size, return_stats=True)
    print(tokenizer.decode(x[0, prompt.shape[1]:]).split(tokenizer.eos_token)[0])
    print(f"\n[{args.gen_length} tokens, {steps} steps, {nfe} model evaluations]")


if __name__ == "__main__":
    main()
