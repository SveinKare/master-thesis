"""Selection methods for evolve.py.

A method gets the population's fitness sorted best-first and returns which individuals survive and
which individuals parent each of the generation's children. All indices refer to that sorted order.

Every method here keeps the top n_survivors (elitism: the best agents keep training and are never
lost to chance) and differs in how parents are chosen. Parents are drawn from the whole population,
with replacement, so a non-surviving individual can still have a child and one individual can have
several.

  proportional  P(parent i) proportional to fitness_i - min(fitness) (returns can be negative); the
                worst individual gets 0; uniform if all fitnesses are equal
  rank          linear ranking: P proportional to N - rank (best N, worst 1); ignores the scale of
                the returns
  tournament    per child: sample `tournament_size` individuals without replacement, take the best
  truncation    parents = the survivors, round-robin (deterministic; the original behaviour)

To add a method: write a function with the signature of `_proportional` and add it to METHODS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Selection:
    survivors: list[int]                   # indices (best-first order) that survive
    parents: list[int]                     # one index per child
    probabilities: list[float] | None = None  # per-individual parent probability, if defined


def _sample(p: np.ndarray, n: int, rng: np.random.Generator) -> list[int]:
    return [int(i) for i in rng.choice(len(p), size=n, replace=True, p=p)]


def _proportional(fitness, n_survivors, n_children, rng, **_) -> Selection:
    shifted = fitness - fitness.min()
    total = shifted.sum()
    p = shifted / total if total > 0 else np.full(len(fitness), 1 / len(fitness))
    return Selection(list(range(n_survivors)), _sample(p, n_children, rng), p.tolist())


def _rank(fitness, n_survivors, n_children, rng, **_) -> Selection:
    n = len(fitness)
    w = np.arange(n, 0, -1, dtype=float)  # best-first order: best gets n, worst 1
    p = w / w.sum()
    return Selection(list(range(n_survivors)), _sample(p, n_children, rng), p.tolist())


def _tournament(fitness, n_survivors, n_children, rng, tournament_size: int = 3, **_) -> Selection:
    n = len(fitness)
    k = min(tournament_size, n)
    # best-first order, so the smallest sampled index is the tournament winner
    parents = [int(rng.choice(n, size=k, replace=False).min()) for _ in range(n_children)]
    return Selection(list(range(n_survivors)), parents)


def _truncation(fitness, n_survivors, n_children, rng, **_) -> Selection:
    return Selection(list(range(n_survivors)), [j % n_survivors for j in range(n_children)])


METHODS = {"proportional": _proportional, "rank": _rank, "tournament": _tournament,
           "truncation": _truncation}


def select(method: str, fitness_best_first, n_survivors: int, n_children: int,
           rng: np.random.Generator, **options) -> Selection:
    fitness = np.asarray(fitness_best_first, dtype=float)
    if np.any(np.diff(fitness) > 0):
        raise ValueError("fitness must be sorted best-first")
    return METHODS[method](fitness, n_survivors, n_children, rng, **options)
