"""Unit tests for baseline selection algorithms in src/baselines."""

import numpy as np
import pytest
import torch

from src.adaptive.grid_generator import GridRegion
from src.adaptive.stress_scorer import RegionStressScore, StressCategory
from src.baselines import (
    BaseSelector,
    EdgeCNN,
    EdgeCnnSelector,
    FullUniformSelector,
    NdviThresholdSelector,
    RandomEqualBudgetSelector,
    SingleThresholdRsdiSelector,
    UnconstrainedScoreSortSelector,
)


def create_dummy_scores(n_valid: int = 16, n_invalid: int = 0) -> list[RegionStressScore]:
    """Helper to generate dummy scored regions for testing."""
    scores = []
    idx = 0
    for r in range(4):
        for c in range(4):
            is_valid = idx < n_valid
            score_val = 0.10 + 0.05 * idx  # Range 0.10 to 0.85
            ndvi_val = 0.40 - 0.03 * idx  # Lower NDVI = higher stress
            tier = StressCategory.HIGH_STRESS if score_val >= 0.40 else (
                StressCategory.MODERATE_STRESS if score_val >= 0.25 else StressCategory.HEALTHY
            )
            scores.append(
                RegionStressScore(
                    region_id=f"region_r{r:02d}_c{c:02d}",
                    row=r,
                    col=c,
                    mean_ndvi=ndvi_val,
                    std_ndvi=0.02,
                    deficit_score=score_val,
                    heterogeneity_score=0.05,
                    combined_stress_score=score_val,
                    stress_category=tier if is_valid else StressCategory.INVALID,
                    valid_pixel_count=1024 if is_valid else 0,
                    total_pixel_count=1024,
                    valid_fraction=1.0 if is_valid else 0.0,
                    is_valid=is_valid,
                )
            )
            idx += 1
    return scores


class TestBaselineSelectors:
    """Tests for rule adherence, budget compliance, and determinism."""

    def test_full_uniform_selection(self):
        scores = create_dummy_scores(n_valid=12, n_invalid=4)
        selector = FullUniformSelector()
        result = selector.select(scores, budget=6)
        assert result.selected_count == 12
        assert len(result.selected_region_ids) == 12
        # Verify no invalid region was selected
        for d in result.decisions:
            if not d.is_valid:
                assert not d.is_selected

    def test_random_equal_budget_adherence_and_determinism(self):
        scores = create_dummy_scores(n_valid=16)
        selector = RandomEqualBudgetSelector()

        # Test budget cap
        res6 = selector.select(scores, budget=6, seed=42)
        assert res6.selected_count == 6

        # Test determinism across runs with same seed
        res6_again = selector.select(scores, budget=6, seed=42)
        assert res6.selected_region_ids == res6_again.selected_region_ids

        # Test different seed produces different selection
        res6_diff = selector.select(scores, budget=6, seed=99)
        assert res6.selected_region_ids != res6_diff.selected_region_ids

    def test_ndvi_threshold_selection(self):
        scores = create_dummy_scores(n_valid=16)
        selector = NdviThresholdSelector(ndvi_cutoff=0.20)
        res = selector.select(scores, budget=4)
        assert res.selected_count <= 4
        # Verify all selected regions have NDVI <= cutoff
        score_map = {s.region_id: s for s in scores}
        for rid in res.selected_region_ids:
            assert score_map[rid].mean_ndvi <= 0.20

    def test_single_threshold_rsdi_selection(self):
        scores = create_dummy_scores(n_valid=16)
        selector = SingleThresholdRsdiSelector(score_threshold=0.40)
        res = selector.select(scores, budget=5)
        assert res.selected_count <= 5
        score_map = {s.region_id: s for s in scores}
        for rid in res.selected_region_ids:
            assert score_map[rid].combined_stress_score >= 0.40

    def test_unconstrained_score_sort_selection(self):
        scores = create_dummy_scores(n_valid=16)
        selector = UnconstrainedScoreSortSelector()
        res = selector.select(scores, budget=6)
        assert res.selected_count == 6
        # Top 6 highest scores should be selected
        sorted_valid = sorted([s for s in scores if s.is_valid], key=lambda x: -x.combined_stress_score)
        expected_ids = {s.region_id for s in sorted_valid[:6]}
        assert res.selected_region_ids == expected_ids

    def test_edge_cnn_architecture_and_forward(self):
        model = EdgeCNN(in_channels=4, num_classes=1)
        param_count = model.count_parameters()
        assert param_count < 100_000
        assert param_count > 10_000

        macs, flops = model.estimate_flops_and_macs()
        assert macs > 0
        assert flops == 2 * macs

        dummy_input = torch.randn(16, 4, 32, 32)
        out = model(dummy_input)
        assert out.shape == (16, 1)

    def test_edge_cnn_selector_budget_and_validity(self):
        model = EdgeCNN(in_channels=4, num_classes=1)
        selector = EdgeCnnSelector(model=model, device=torch.device("cpu"))

        rgb = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        nir = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        val_mask = np.ones((128, 128), dtype=np.uint8)
        # Mark bottom row invalid
        val_mask[96:, :] = 0

        scores = create_dummy_scores(n_valid=12, n_invalid=4)
        res = selector.select(scores, budget=6, rgb=rgb, nir=nir, validity_mask=val_mask)
        assert res.selected_count <= 6
        assert len(res.selected_region_ids) <= 6

        # Check no invalid cell in row 3 is selected
        for rid in res.selected_region_ids:
            assert not rid.startswith("region_r03")
