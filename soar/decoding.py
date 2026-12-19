"""SOAR and the decoding strategies it is compared with, for LLaDA and Dream.

    greedy             one most-confident token per step (standard decoding)
    adaptive_parallel  commit confident tokens in parallel, never search
                       (SOAR with beam size 1)
    pbs                position beam search, one token per step
    pbs_parallel       position beam search, two tokens per step
    soar               parallel decoding when confident, position beam search
                       otherwise (Algorithm 1 of the paper)

Entry point: ``generate(model, input_ids, method="soar", gen_length=256)``.
Decoding is deterministic and handles one prompt at a time.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Optional

import torch
import torch.nn.functional as F

METHODS = ("greedy", "adaptive_parallel", "pbs", "pbs_parallel", "soar")


@dataclass(frozen=True)
class ModelSpec:
    """What differs between the two model families."""

    mask_id: int
    threshold: float          # tau in the paper
    shift_logits: bool        # Dream predicts position i from output i-1
    top_p: Optional[float]    # nucleus filter applied before the softmax
    batch_beam: bool          # evaluate the SOAR beam in one forward pass
    sum_score: bool           # rank by summed token confidence (else by average confidence)


# LLaDA keeps the beam rules of the original SOAR code: candidates are ranked by
# the summed confidence of their tokens, and the beam shrinks to 1 as soon as any
# candidate was decoded in parallel. Dream follows Sec. 3.3 of the paper: average
# confidence, and the beam shrinks if the best candidate was decoded in parallel.
SPECS = {
    "llada": ModelSpec(mask_id=126336, threshold=0.95, shift_logits=False, top_p=None,
                       batch_beam=True, sum_score=True),
    "dream": ModelSpec(mask_id=151666, threshold=0.90, shift_logits=True, top_p=0.95,
                       batch_beam=False, sum_score=False),
}
# Thresholds for the other unmask metrics (Table 2).
METRIC_THRESHOLDS = {"margin": 0.9, "neg_entropy": -0.1}


@dataclass
class DecodeResult:
    sequences: torch.Tensor   # prompt + generated tokens, shape (1, L)
    steps: int                # decoding steps
    nfe: int                  # sequences evaluated by the model (a beam of 2 costs 2)


@dataclass
class Candidate:
    seq: torch.Tensor         # (1, L)
    token_sum: float = 0.0    # summed confidence of the committed tokens
    step_sum: float = 0.0     # sum over steps of the step's average confidence (Eq. 6, 7)
    steps: int = 0            # decoding steps taken
    parallel: bool = False    # produced by parallel decoding in this step

    def score(self, use_sum):
        # The average is over steps, so that a finished sequence stays comparable.
        return self.token_sum if use_sum else self.step_sum / max(self.steps, 1)


# ---------------------------------------------------------------------------
# Model predictions
# ---------------------------------------------------------------------------
def _top_p_filter(logits, top_p):
    sorted_logits, order = torch.sort(logits, descending=True)
    remove = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()   # keep the first token above top_p
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, order, remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


class Predictor:
    """Top-1 token and its confidence at chosen positions, counting model cost."""

    def __init__(self, model, spec, metric):
        self.model, self.spec, self.metric = model, spec, metric
        self.nfe = 0

    def logits(self, seqs):
        self.nfe += seqs.shape[0]
        logits = self.model(seqs).logits
        if self.spec.shift_logits:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

    def beam_logits(self, seqs, batched):
        if batched:
            yield from self.logits(torch.cat(seqs, dim=0))
        else:
            for seq in seqs:
                yield self.logits(seq)[0]

    def confidence(self, logits):
        """logits (N, V) -> confidence (N,), token (N,)"""
        if self.spec.top_p is not None:
            logits = _top_p_filter(logits, self.spec.top_p)
        probs = torch.softmax(logits, dim=-1)
        if self.spec.top_p is not None:
            conf, token = probs.max(dim=-1)
        else:
            token = logits.argmax(dim=-1)
            conf = probs.gather(-1, token.unsqueeze(-1)).squeeze(-1)
        if self.metric == "margin":
            top2 = probs.topk(2, dim=-1).values
            conf = top2[:, 0] - top2[:, 1]
        elif self.metric == "neg_entropy":
            conf = torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
        return conf, token


def _topk_in_sequence(conf, positions, k, length):
    """Indices of the k most confident positions, ranked over the full sequence.

    Confidences are often tied at exactly 1.0 (always the case for Dream when
    the top-1 probability exceeds top_p). topk breaks ties by memory layout, so
    the layout is part of the decoder: greedy decoding and LLaDA's PBS rank the
    whole sequence, the other decoders rank the masked positions only.
    """
    full = torch.full((length,), -torch.inf, dtype=conf.dtype, device=conf.device)
    full[positions] = conf
    index = torch.zeros(length, dtype=torch.long, device=conf.device)
    index[positions] = torch.arange(len(positions), device=conf.device)
    return index[full.topk(k).indices]


# ---------------------------------------------------------------------------
# Greedy decoding
# ---------------------------------------------------------------------------
def _greedy_block(predictor, seq, start, end, steps, dream_schedule):
    masked = int((seq[0, start:end] == predictor.spec.mask_id).sum())
    times = torch.linspace(1, 1e-3, steps + 1)
    for i in range(steps):
        positions = start + (seq[0, start:end] == predictor.spec.mask_id).nonzero().squeeze(1)
        logits = predictor.logits(seq)[0]
        if dream_schedule:     # Dream: fraction of the remaining masks given by its noise schedule
            n = len(positions)
            if i < steps - 1:
                n = int(torch.tensor(float(n)) * (1 - times[i + 1] / times[i]))
        else:                  # LLaDA: masks split evenly over the steps
            n = masked // steps + (i < masked % steps)
        if n == 0:
            continue
        conf, token = predictor.confidence(logits[positions])
        chosen = _topk_in_sequence(conf, positions, n, seq.shape[1])
        seq[0, positions[chosen]] = token[chosen]
    return steps


# ---------------------------------------------------------------------------
# Beam decoding: PBS, SOAR and adaptive parallel decoding
# ---------------------------------------------------------------------------
def _commit(cand, positions, tokens, confs, parallel=False):
    seq = cand.seq.clone()
    seq[0, positions] = tokens
    confs = confs.tolist()
    return Candidate(seq, sum(confs, cand.token_sum), cand.step_sum + sum(confs) / len(confs),
                     cand.steps + 1, parallel)


def _parallel_step(cand, positions, conf, token, threshold):
    """Commit all confident positions together (Eq. 12); None if there are none."""
    confident = (conf > threshold).nonzero().squeeze(1)
    if len(confident) == 0:
        return None
    confident = confident[conf[confident].argsort(descending=True)]
    return _commit(cand, positions[confident], token[confident], conf[confident], parallel=True)


def _search_step(cand, positions, conf, token, beam_size, tokens_per_step, rank_in_sequence):
    """Expand a sequence into the ``beam_size`` most confident position choices."""
    n = min(tokens_per_step, len(positions))
    if n == 1:
        k = min(beam_size, len(positions))
        order = _topk_in_sequence(conf, positions, k, cand.seq.shape[1]) if rank_in_sequence else conf.topk(k).indices
        values = conf[order]
        groups = [[i] for i in range(len(order))]
    else:
        # Smallest number of top positions that yields beam_size n-subsets (Eq. 9).
        m = n
        while comb(m, n) < beam_size and m < len(positions):
            m += 1
        values, order = conf.topk(m)
        groups = sorted(combinations(range(m), n), key=lambda g: -sum(values[list(g)].tolist()))
        groups = [list(g) for g in groups[:beam_size]]
    return [_commit(cand, positions[order[g]], token[order[g]], values[g]) for g in groups]


def _dedup(candidates):
    seen, unique = set(), []
    for cand in candidates:
        key = tuple(cand.seq[0].tolist())
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _beam_decode(predictor, seq, prompt_len, block_length, beam_size, tokens_per_step,
                 threshold, trace):
    """``threshold=None`` disables parallel decoding, which gives plain PBS."""
    spec = predictor.spec
    switch = threshold is not None
    beam, steps = [Candidate(seq)], 0

    while (beam[0].seq == spec.mask_id).any():
        steps += 1
        candidates = []
        all_logits = predictor.beam_logits([c.seq for c in beam], batched=spec.batch_beam and switch)
        for cand, logits in zip(beam, all_logits):
            masked = (cand.seq[0] == spec.mask_id).nonzero().squeeze(1)
            if len(masked) == 0:
                candidates.append(Candidate(cand.seq, cand.token_sum, cand.step_sum, cand.steps))
                continue
            # Only the first unfinished block is decoded.
            block = (int(masked[0]) - prompt_len) // block_length
            positions = masked[masked < prompt_len + (block + 1) * block_length]
            conf, token = predictor.confidence(logits[positions])

            parallel = _parallel_step(cand, positions, conf, token, threshold) if switch else None
            if parallel is not None:
                candidates.append(parallel)
            else:
                candidates += _search_step(cand, positions, conf, token, beam_size, tokens_per_step,
                                           rank_in_sequence=not switch and not spec.shift_logits)

        candidates.sort(key=lambda c: c.score(spec.sum_score), reverse=True)
        # After parallel decoding keep only the best path, otherwise up to beam_size
        # paths (Eq. 13). See SPECS for which candidates count.
        confident = any(c.parallel for c in candidates) if spec.sum_score else candidates[0].parallel
        beam = _dedup(candidates)[:1 if confident else beam_size]
        if trace is not None:
            trace.append({"step": steps, "mode": "parallel" if beam[0].parallel else "search",
                          "masked": int((beam[0].seq == spec.mask_id).sum()), "beam": len(beam)})
    return beam[0].seq, steps


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def model_family(model) -> str:
    name = str(getattr(model.config, "model_type", "")).lower()
    for family in SPECS:
        if family in name:
            return family
    raise ValueError(f"Unsupported model_type {name!r}; expected LLaDA or Dream")


@torch.no_grad()
def generate(model, input_ids, method="soar", gen_length=256, block_length=None, steps=None,
             threshold=None, beam_size=2, metric="prob", trace=None) -> DecodeResult:
    """Decode ``gen_length`` tokens after ``input_ids`` (shape (1, L)).

    Args:
        method: one of METHODS.
        block_length: decode block by block, left to right. Default: one block.
        steps: number of denoising steps, ``greedy`` only. Default: ``gen_length``.
        threshold: confidence threshold tau of ``soar`` and ``adaptive_parallel``.
            Default: 0.95 for LLaDA, 0.90 for Dream; 0.9 / -0.1 for the
            ``margin`` / ``neg_entropy`` metrics.
        beam_size: maximum beam size K of ``soar``, ``pbs`` and ``pbs_parallel``.
        metric: confidence of a prediction: ``prob``, ``margin`` or ``neg_entropy``.
        trace: optional list; SOAR/PBS append one dict per step to it.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    if metric not in ("prob", *METRIC_THRESHOLDS):
        raise ValueError(f"Unknown metric {metric!r}")
    if input_ids.shape[0] != 1:
        raise ValueError("generate() decodes one prompt at a time (batch size 1)")

    family = model_family(model)
    spec = SPECS[family]
    predictor = Predictor(model, spec, metric)
    prompt_len = input_ids.shape[1]
    block_length = block_length or gen_length
    if gen_length % block_length:
        raise ValueError("gen_length must be a multiple of block_length")
    seq = F.pad(input_ids, (0, gen_length), value=spec.mask_id)

    if method == "greedy":
        blocks, steps = gen_length // block_length, steps or gen_length
        if steps % blocks:
            raise ValueError("steps must be a multiple of the number of blocks")
        for b in range(blocks):
            start = prompt_len + b * block_length
            _greedy_block(predictor, seq, start, start + block_length, steps // blocks, family == "dream")
        return DecodeResult(seq, steps, predictor.nfe)

    if threshold is None:
        threshold = METRIC_THRESHOLDS.get(metric, spec.threshold)
    seq, steps = _beam_decode(
        predictor, seq, prompt_len, block_length,
        beam_size=1 if method == "adaptive_parallel" else beam_size,
        tokens_per_step=2 if method == "pbs_parallel" else 1,
        threshold=threshold if method in ("soar", "adaptive_parallel") else None,
        trace=trace,
    )
    return DecodeResult(seq, steps, predictor.nfe)
