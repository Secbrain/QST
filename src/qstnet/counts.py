from __future__ import annotations
from dataclasses import dataclass, field
from collections import Counter
from typing import Dict, Tuple, Iterable, List
import numpy as np

Setting = Tuple[str, ...]

@dataclass
class MeasurementData:
    n: int
    settings: List[Setting]
    counts: Dict[Setting, Counter] = field(default_factory=dict)
    shots: Dict[Setting, int] = field(default_factory=dict)

    def __post_init__(self):
        self.counts = {s: Counter() for s in self.settings}
        self.shots = {s: 0 for s in self.settings}

    def add(self, setting: Setting, outcomes: Iterable[Tuple[int, ...]]):
        c = self.counts[setting]
        n_add = 0
        for b in outcomes:
            c[b] += 1
            n_add += 1
        self.shots[setting] += n_add

    def total_shots(self) -> int:
        return int(sum(self.shots.values()))
