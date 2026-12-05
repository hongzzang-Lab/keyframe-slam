from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Frame:
    """One input frame. ``depth`` (metres) and ``gt_T_wc`` are optional and only
    used by the GT-depth backend and for evaluation, never by tracking itself."""
    idx: int
    timestamp: float
    image: np.ndarray | None = None
    depth: np.ndarray | None = None
    gt_T_wc: np.ndarray | None = None
    extra: dict = field(default_factory=dict)
