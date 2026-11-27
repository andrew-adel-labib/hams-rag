"""Fact-aware batching for contrastive training.

With in-batch negatives (MultipleNegativesRankingLoss), every other passage in a batch is a
negative for a query. If two queries in a batch ask about the same fact, each one's positive
becomes the other's "negative": a false negative that actively teaches the wrong thing.
This sampler builds batches in which no two rows share a conflict key (fact id or positive
chunk id). ``conflict_free_batches`` is pure Python (unit-tested on CPU); ``FactAwareBatchSampler``
wraps it for PyTorch / sentence-transformers.
"""
from __future__ import annotations

import random
from collections.abc import Iterable, Iterator


def conflict_free_batches(keys: list[Iterable[str]], batch_size: int, seed: int = 0,
                          drop_last: bool = False) -> list[list[int]]:
    order = list(range(len(keys)))
    random.Random(seed).shuffle(order)
    key_sets = [set(k) for k in keys]
    batches: list[list[int]] = []
    open_batches: list[tuple[list[int], set[str]]] = []
    for idx in order:
        placed = False
        for members, used in open_batches:
            if not (key_sets[idx] & used):
                members.append(idx)
                used |= key_sets[idx]
                placed = True
                break
        if not placed:
            open_batches.append(([idx], set(key_sets[idx])))
        full = [b for b in open_batches if len(b[0]) >= batch_size]
        for b in full:
            batches.append(b[0])
            open_batches.remove(b)
        # bound the number of partially-filled batches (memory and shuffling quality)
        if len(open_batches) > 64:
            members, _ = open_batches.pop(0)
            batches.append(members)
    for members, _ in open_batches:
        if not drop_last or len(members) == batch_size:
            batches.append(members)
    return batches


try:
    from torch.utils.data import BatchSampler

    class FactAwareBatchSampler(BatchSampler):
        def __init__(self, keys: list[Iterable[str]], batch_size: int, drop_last: bool = False, seed: int = 0):
            self.keys, self.batch_size, self.drop_last, self.seed = list(keys), batch_size, drop_last, seed
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __iter__(self) -> Iterator[list[int]]:
            yield from conflict_free_batches(self.keys, self.batch_size, self.seed + self.epoch, self.drop_last)
            self.epoch += 1

        def __len__(self) -> int:
            n = len(self.keys) // self.batch_size
            return n if self.drop_last else n + (1 if len(self.keys) % self.batch_size else 0)
except ImportError:  # CPU-only environments without torch
    FactAwareBatchSampler = None  # type: ignore
