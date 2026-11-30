"""Edge CNN baseline for multi-spectral crop stress triage.

Implements a lightweight 3-layer Convolutional Neural Network (<100k parameters)
operating on 4-channel (RGB + NIR) 32x32 spatial cells to predict anomaly probability.
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.adaptive.grid_generator import GridRegion
from src.adaptive.stress_scorer import RegionStressScore
from src.baselines.base import BaseSelectionResult, BaseSelector, BaselineDecision


class EdgeCNN(nn.Module):
    """Compact 3-layer CNN for 4-channel (RGB + NIR) 32x32 aerial cell triage."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1) -> None:
        super().__init__()
        # Layer 1: 4 -> 16 channels, downsample to 16x16
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer 2: 16 -> 32 channels, downsample to 8x8
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer 3: 32 -> 64 channels, spatial average pool to 1x1
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input shape: (B, 4, 32, 32), output shape: (B, 1)."""
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_flops_and_macs(self) -> Tuple[int, int]:
        """Estimate Multiply-Accumulate operations (MACs) and FLOPs for 1 cell (4, 32, 32)."""
        macs = 0
        # Conv1: 4 in, 16 out, 3x3 kernel, 32x32 output map
        macs += 32 * 32 * (4 * 3 * 3 * 16)
        # Conv2: 16 in, 32 out, 3x3 kernel, 16x16 output map
        macs += 16 * 16 * (16 * 3 * 3 * 32)
        # Conv3: 32 in, 64 out, 3x3 kernel, 8x8 output map
        macs += 8 * 8 * (32 * 3 * 3 * 64)
        # Linear1: 64 in, 32 out
        macs += 64 * 32
        # Linear2: 32 in, 1 out
        macs += 32 * 1

        flops = 2 * macs
        return macs, flops


class CellDataset(Dataset):
    """PyTorch Dataset yielding 4-channel 32x32 cells with binary anomaly labels."""

    def __init__(self, cells: List[np.ndarray], labels: List[float]) -> None:
        self.cells = [torch.from_numpy(c).float() for c in cells]
        self.labels = [torch.tensor(lbl, dtype=torch.float32) for lbl in labels]

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cells[idx], self.labels[idx]


def extract_patch_cells(
    rgb: np.ndarray,
    nir: np.ndarray,
    validity_mask: np.ndarray,
    boundary_mask: np.ndarray,
    grid_size: int = 32,
) -> List[Tuple[str, int, int, np.ndarray, bool]]:
    """Extract 16 4-channel cells from a 128x128 patch.

    Returns:
        List of (region_id, row, col, cell_array_chw_float, is_valid).
    """
    cells = []
    # Normalize RGB and NIR to [0, 1]
    rgb_norm = rgb.astype(np.float32) / 255.0
    nir_norm = (nir.astype(np.float32) / 255.0)[:, :, np.newaxis]
    four_channel = np.concatenate([rgb_norm, nir_norm], axis=2)  # (128, 128, 4)

    for r in range(4):
        for c in range(4):
            y0, y1 = r * grid_size, (r + 1) * grid_size
            x0, x1 = c * grid_size, (c + 1) * grid_size

            v_sub = validity_mask[y0:y1, x0:x1] > 0
            b_sub = boundary_mask[y0:y1, x0:x1] > 0
            valid_pixels = np.count_nonzero(v_sub & b_sub)
            is_valid = (valid_pixels / (grid_size * grid_size)) >= 0.50

            cell_hwc = four_channel[y0:y1, x0:x1]  # (32, 32, 4)
            cell_chw = np.transpose(cell_hwc, (2, 0, 1))  # (4, 32, 32)
            region_id = f"region_r{r:02d}_c{c:02d}"

            cells.append((region_id, r, c, cell_chw, is_valid))

    return cells


class EdgeCnnSelector(BaseSelector):
    """Selects B cells using predicted anomaly probability from a trained EdgeCNN (Baseline 6)."""

    def __init__(self, model: EdgeCNN, device: Optional[torch.device] = None) -> None:
        super().__init__(name="edge_cnn")
        self.device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.model.eval()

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
        """Run label-blind CNN forward pass on all cells and select top-B valid cells."""
        if rgb is None or nir is None:
            raise ValueError("EdgeCnnSelector requires rgb and nir image arrays for inference.")

        v_mask = validity_mask if validity_mask is not None else np.ones(rgb.shape[:2], dtype=np.uint8)
        b_mask = boundary_mask if boundary_mask is not None else np.ones(rgb.shape[:2], dtype=np.uint8)

        cells_meta = extract_patch_cells(rgb, nir, v_mask, b_mask, grid_size=32)

        # Batch all 16 cells for inference
        cell_tensors = torch.stack([torch.from_numpy(c[3]).float() for c in cells_meta]).to(self.device)

        with torch.no_grad():
            logits = self.model(cell_tensors).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()

        scored_cells = []
        for (reg_id, row, col, _, is_valid), prob in zip(cells_meta, probs):
            scored_cells.append({
                "region_id": reg_id,
                "row": row,
                "col": col,
                "prob": float(prob),
                "is_valid": is_valid,
            })

        valid_candidates = [c for c in scored_cells if c["is_valid"]]
        n_valid = len(valid_candidates)

        # Rank by CNN predicted anomaly probability descending, tie-break by row, col
        valid_candidates.sort(key=lambda x: (-x["prob"], x["row"], x["col"]))

        k = min(budget, n_valid)
        chosen = valid_candidates[:k]
        chosen_ids = {c["region_id"] for c in chosen}

        decisions: List[BaselineDecision] = []
        for c in scored_cells:
            is_sel = c["region_id"] in chosen_ids
            decisions.append(
                BaselineDecision(
                    region_id=c["region_id"],
                    row=c["row"],
                    col=c["col"],
                    is_selected=is_sel,
                    selection_score=c["prob"],
                    is_valid=c["is_valid"],
                    selection_reason="cnn_high_prob" if is_sel else "cnn_lower_prob",
                )
            )

        return BaseSelectionResult(
            algorithm_name=self.name,
            total_regions=len(scored_cells),
            valid_regions=n_valid,
            budget=budget,
            selected_count=len(chosen_ids),
            selected_region_ids=chosen_ids,
            decisions=decisions,
            metadata={
                "requested_budget": budget,
                "device": str(self.device),
            },
        )
