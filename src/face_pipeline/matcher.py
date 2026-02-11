from __future__ import annotations

import numpy as np


def match(embedding: np.ndarray, target_embedding: np.ndarray) -> float:
    return float(np.dot(embedding.ravel(), target_embedding.ravel()))


def is_target(
    sim_history: list[float],
    threshold: float,
    window: int = 5,
) -> bool:
    if not sim_history:
        return False
    n = min(window, len(sim_history))
    return float(np.median(sim_history[-n:])) > threshold
