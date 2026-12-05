from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ored.data.tokenizer import END_OF_TEXT, Tokenizer


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    ids: torch.Tensor,
    max_new_tokens: int,
    block_size: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    greedy: bool = False,
    stop_ids: list[int] | None = None,
    banned_ids: list[int] | None = None,
) -> torch.Tensor:
    if ids.dim() != 2 or ids.size(0) != 1:
        raise ValueError(f"expected ids of shape (1, T), got {tuple(ids.shape)}")
    for name, value, minimum in (
        ("max_new_tokens", max_new_tokens, 0),
        ("block_size", block_size, 1),
        ("top_k", top_k, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            "temperature must be finite and > 0 (use greedy=True for argmax)"
        )
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 <= top_p <= 1
    ):
        raise ValueError("top_p must be finite and in [0, 1]")
    if greedy not in (True, False) or type(greedy) is not bool:
        raise ValueError("greedy must be a boolean")
    if ids.size(1) == 0 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("ids must be nonempty integer token ids")
    if block_size > getattr(model, "block_size", block_size):
        raise ValueError("block_size exceeds the model context length")
    for name, values in (("stop_ids", stop_ids), ("banned_ids", banned_ids)):
        if any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in values or []
        ):
            raise ValueError(f"{name} must contain nonnegative integer token ids")

    model.eval()
    stop = set(stop_ids or [])

    for _ in range(max_new_tokens):
        context = ids[:, -block_size:]

        logits = model(context)

        logits = logits[:, -1, :].float()
        for name, values in (("stop_ids", stop_ids), ("banned_ids", banned_ids)):
            if any(i >= logits.size(-1) for i in values or []):
                raise ValueError(f"{name} contains an id outside the vocabulary")
        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError("model logits contain NaN or positive infinity")
        if banned_ids:
            logits = logits.clone()
            logits[:, banned_ids] = float("-inf")

        if not torch.isfinite(logits).any(dim=-1).all():
            raise ValueError("no finite logits remain in the sampling distribution")

        if greedy:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = (
                (logits.double() - logits.double().max(dim=-1, keepdim=True).values)
                / temperature
            ).float()

            if top_k and top_k > 0:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            if top_p and 0.0 < top_p < 1.0:
                ordered, order = torch.sort(logits, descending=True, dim=-1)
                cumulative = torch.softmax(ordered, dim=-1).cumsum(dim=-1)
                remove = cumulative > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                ordered = ordered.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(
                    1, order, ordered
                )

            probabilities = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)

        ids = torch.cat([ids, next_id], dim=1)

        if int(next_id) in stop:
            break

    return ids


def newline_ids(tokenizer: Tokenizer) -> list[int]:
    return [i for i in range(tokenizer.vocab_size) if "\n" in tokenizer.decode([i])]


def generate_text(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    block_size: int,
    device: torch.device,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.0,
    greedy: bool = False,
    stop_on_newline: bool = False,
    continuation_only: bool = False,
) -> str:
    text = prompt if prompt else "\n"
    ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long, device=device)

    stop_ids = newline_ids(tokenizer) if stop_on_newline else []
    eos = getattr(tokenizer, "special_ids", {}).get(END_OF_TEXT)
    if eos is not None:
        stop_ids.append(eos)

    out = generate_tokens(
        model=model,
        ids=ids,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        stop_ids=stop_ids,
        banned_ids=[
            i
            for i in range(tokenizer.vocab_size)
            if i != eos and not tokenizer.is_known(i)
        ],
    )
    if continuation_only:
        return tokenizer.decode(out[0, ids.size(1) :].tolist())
    return tokenizer.decode(out[0].tolist())


def complete(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    block_size: int,
    device: torch.device,
    max_new_tokens: int = 8,
) -> str:
    text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        device=device,
        greedy=True,
        stop_on_newline=True,
        continuation_only=True,
    )
    return text.split("\n")[0].strip()
