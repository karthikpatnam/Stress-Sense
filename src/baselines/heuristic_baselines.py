"""Heuristic spectral-based selection baselines for crop monitoring."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from src.adaptive.stress_scorer import RegionStressScore
from src.baselines.base import BaseSelectionResult, BaseSelector, BaselineDecision


class NdviThresholdSelector(BaseSelector):
    """Selects cells with mean NDVI below a threshold, lowest-NDVI first (Baseline 3).

    The threshold is calibrated exclusively on the TRAIN split (e.g. median = 0.2725).
    """

    def __init__(self, ndvi_cutoff: float = 0.2725) -> None:
        """Initialize NdviThresholdSelector.

        Args:
            ndvi_cutoff: Maximum mean NDVI to qualify as stressed.
                         Default 0.2725 is the empirical median across 5,120 valid
                         canopy cells in the Agriculture-Vision TRAIN split.
        """
        super().__init__(name="ndvi_threshold")
        self.ndvi_cutoff = float(ndvi_cutoff)

    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int = 6,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaseSelectionResult:
        """Select up to budget valid cells whose mean NDVI is below cutoff."""
        valid_scores = [s for s in scores if s.is_valid]
        n_valid = len(valid_scores)

        # Filter candidates below threshold
        qualifying = [s for s in valid_scores if s.mean_ndvi <= self.ndvi_cutoff]

        # Rank lowest-NDVI first (most stressed first), tie-break by spatial coordinates
        qualifying.sort(key=lambda s: (s.mean_ndvi, s.row, s.col))

        # Truncate to budget
        k = min(budget, len(qualifying))
        chosen_scores = qualifying[:k]
        chosen_ids = {s.region_id for s in chosen_scores}

        decisions: List[BaselineDecision] = []
        for s in scores:
            if not s.is_valid:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=False,
                        selection_reason="invalid_excluded",
                    )
                )
            elif s.region_id in chosen_ids:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=True,
                        selection_score=float(s.mean_ndvi),
                        is_valid=True,
                        selection_reason="ndvi_below_threshold",
                    )
                )
            else:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=float(s.mean_ndvi),
                        is_valid=True,
                        selection_reason="ndvi_above_threshold_or_truncated",
                    )
                )

        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scores),
            valid_regions=n_valid,
            budget=budget,
            selected_count=len(chosen_ids),
            selected_region_ids=chosen_ids,
            decisions=decisions,
            metadata={
                "ndvi_cutoff": self.ndvi_cutoff,
                "qualifying_count": len(qualifying),
                "requested_budget": budget,
            },
        )


class SingleThresholdRsdiSelector(BaseSelector):
    """Selects cells with RSDI stress score >= threshold (default 0.40), no tier precedence (Baseline 4).

    Ranked by stress score descending (or deficit descending), truncated to budget B.
    """

    def __init__(self, score_threshold: float = 0.40) -> None:
        """Initialize SingleThresholdRsdiSelector.

        Args:
            score_threshold: Minimum combined stress score to qualify.
                             Default 0.40 matches StressScorer tau_high.
        """
        super().__init__(name="single_threshold_rsdi")
        self.score_threshold = float(score_threshold)

    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int = 6,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaseSelectionResult:
        """Select up to budget valid cells whose RSDI score meets threshold."""
        valid_scores = [s for s in scores if s.is_valid]
        n_valid = len(valid_scores)

        # Filter candidates meeting threshold
        qualifying = [s for s in valid_scores if s.combined_stress_score >= self.score_threshold]

        # Rank highest stress score descending, tie-break by row, col
        qualifying.sort(key=lambda s: (-s.combined_stress_score, s.row, s.col))

        # Truncate to budget
        k = min(budget, len(qualifying))
        chosen_scores = qualifying[:k]
        chosen_ids = {s.region_id for s in chosen_scores}

        decisions: List[BaselineDecision] = []
        for s in scores:
            if not s.is_valid:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=False,
                        selection_reason="invalid_excluded",
                    )
                )
            elif s.region_id in chosen_ids:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=True,
                        selection_score=float(s.combined_stress_score),
                        is_valid=True,
                        selection_reason="rsdi_above_threshold",
                    )
                )
            else:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=float(s.combined_stress_score),
                        is_valid=True,
                        selection_reason="rsdi_below_threshold_or_truncated",
                    )
                )

        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scores),
            valid_regions=n_valid,
            budget=budget,
            selected_count=len(chosen_ids),
            selected_region_ids=chosen_ids,
            decisions=decisions,
            metadata={
                "score_threshold": self.score_threshold,
                "qualifying_count": len(qualifying),
                "requested_budget": budget,
            },
        )


class UnconstrainedScoreSortSelector(BaseSelector):
    """Selects top-B highest-stress RSDI cells without tier precedence or threshold cutoffs (Baseline 5)."""

    def __init__(self) -> None:
        super().__init__(name="unconstrained_score_sort")

    def select(
        self,
        scores: Sequence[RegionStressScore],
        budget: int = 6,
        rgb: Optional[np.ndarray] = None,
        nir: Optional[np.ndarray] = None,
        validity_mask: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> BaseSelectionResult:
        """Select exactly min(budget, valid_regions) ranked purely by RSDI score descending."""
        valid_scores = [s for s in scores if s.is_valid]
        n_valid = len(valid_scores)

        # Rank all valid cells purely by score descending, tie-break by row, col
        sorted_scores = sorted(valid_scores, key=lambda s: (-s.combined_stress_score, s.row, s.col))

        k = min(budget, n_valid)
        chosen_scores = sorted_scores[:k]
        chosen_ids = {s.region_id for s in chosen_scores}

        decisions: List[BaselineDecision] = []
        for s in scores:
            if not s.is_valid:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=0.0,
                        is_valid=False,
                        selection_reason="invalid_excluded",
                    )
                )
            elif s.region_id in chosen_ids:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=True,
                        selection_score=float(s.combined_stress_score),
                        is_valid=True,
                        selection_reason="top_score_selected",
                    )
                )
            else:
                decisions.append(
                    BaselineDecision(
                        region_id=s.region_id,
                        row=s.row,
                        col=s.col,
                        is_selected=False,
                        selection_score=float(s.combined_stress_score),
                        is_valid=True,
                        selection_reason="below_budget_rank",
                    )
                )

        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scores),
            valid_regions=n_valid,
            budget=budget,
            selected_count=len(chosen_ids),
            selected_region_ids=chosen_ids,
            decisions=decisions,
            metadata={"requested_budget": budget},
        )
