"""Process pool with one linear-algebra thread per worker and ordered results."""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from src import config


def _single_thread() -> None:
    threadpool_limits(1)


def run_tasks(func: Callable, tasks: Sequence[tuple],
              workers: int = config.N_WORKERS) -> list:
    """``[func(*task) for task in tasks]`` evaluated in ``workers`` processes."""
    if workers <= 1:
        return [func(*task) for task in tasks]
    with ProcessPoolExecutor(workers, initializer=_single_thread) as pool:
        futures = [pool.submit(func, *task) for task in tasks]
        return [future.result() for future in futures]


def split_reps(reps: int, pieces: int) -> list[int]:
    """Split ``reps`` replications into at most ``pieces`` near-equal positive parts."""
    assert reps > 0 and pieces > 0
    return [len(part) for part in np.array_split(np.arange(reps), min(pieces, reps))]


def stream(*key: int) -> np.random.Generator:
    """Independent reproducible generator for a task identified by integer keys."""
    return np.random.default_rng([config.SEED, *key])
