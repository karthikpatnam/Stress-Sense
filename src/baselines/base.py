"""Base class and common abstractions for selection algorithms in StressSense.

All algorithms implement the BaseSelector interface:
- Label-blind: decisions are made strictly using multi-spectral imagery and sensor validity.
- Deterministic: reproducible results with explicit random seeds.
- Budget-constrained: selects at most B valid regions per patch.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set
import numpy as np

from src.adaptive.grid_generator import GridRegion
from src.adaptive.stress_scorer import RegionStressScore


@dataclass
class BaselineDecision:
    """Represents a selection decision for a single grid region."""

    region_id: str
    row: int
    col: int
    is_selected: bool
    selection_score: float
    is_valid: bool
    selection_reason: str = "baseline"


@dataclass
class BaseSelectionResult:
    """Represents the aggregate selection result for a patch."""

    algorithm_name: str
    total_regions: int
    valid_regions: int
    budget: int
    selected_count: int
    selected_region_ids: Set[str]
    decisions: List[BaselineDecision]
    metadata: Dict[str, Any]


BaselineSelectionResult = BaseSelectionResult


class BaseSelector(ABC):
    """Abstract base class for all region selection algorithms."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaselineSelectionResult:
        """Select up to `budget` regions from the patch.

        CRITICAL INTEGRITY RULE:
        This method must NOT accept or access ground-truth anomaly masks.
        Selection must be strictly label-blind.
        """
        pass
