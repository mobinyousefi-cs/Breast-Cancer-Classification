#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Central configuration definitions (paths, data, model, and training hyperparameters).

Usage:
python -m breast_cancer_idc.train [options]

Notes:
- Adjust the default DATA_DIR if you keep the dataset in a different location.
- See README.md for dataset download link and details.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# --------------------------------------------------------------------------------------
# Path configuration
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class PathsConfig:
    """Holds project path configuration.

    Attributes
    ----------
    project_root:
        Root directory of the project (repository root).
    data_dir:
        Root directory of the IDC_regular dataset (must contain `0/` and `1/`).
    artifacts_dir:
        Directory where models, reports, and intermediate artifacts are saved.
    """

    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = project_root / "data" / "IDC_regular_ps50_idx5"
    artifacts_dir: Path = project_root / "artifacts"

    def ensure_directories(self) -> None:
        """Create artifact sub-directories if they do not exist."""

        (self.artifacts_dir / "models").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "history").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "reports").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "splits").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "figures").mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Data configuration
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class DataConfig:
    """Configuration for data loading and preprocessing."""

    image_size: int = 50
    channels: int = 3
    num_classes: int = 2

    test_size: float = 0.1
    val_size: float = 0.1
    random_seed: int = 42

    batch_size: int = 64
    shuffle_buffer_multiplier: int = 10
    augment: bool = True


# --------------------------------------------------------------------------------------
# Model configuration
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class ModelConfig:
    """Configuration for the CancerNet model architecture and compilation."""

    dropout_rate: float = 0.5
    learning_rate: float = 1e-3


# --------------------------------------------------------------------------------------
# Training configuration
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class TrainingConfig:
    """Configuration for training loop and callbacks."""

    epochs: int = 20
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    monitor_metric: str = "val_auc"
    monitor_mode: str = "max"


# --------------------------------------------------------------------------------------
# Aggregate config
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class ProjectConfig:
    """Aggregate configuration class used throughout the project."""

    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()


DEFAULT_CONFIG = ProjectConfig()
