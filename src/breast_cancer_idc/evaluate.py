#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: evaluate.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Standalone evaluation script that loads a trained CancerNet IDC model and
computes metrics and confusion matrix on the saved test split.

Usage:
python -m breast_cancer_idc.evaluate --data-dir PATH/TO/IDC_regular_ps50_idx5 --artifacts-dir artifacts

Notes:
- Assumes that `train.py` has already been run and that CSV splits and a model
  file exist in the artifacts directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from .config import DEFAULT_CONFIG, ProjectConfig
from .data import make_tf_dataset, set_seed
from .utils import get_logger
from .visualize import plot_confusion_matrix


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CancerNet IDC model on the test split.",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=False,
        default=None,
        help="Path to IDC_regular_ps50_idx5 dataset root.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        required=False,
        default=None,
        help="Artifacts directory created during training (contains splits and model).",
    )

    return parser.parse_args()


def _override_config_from_args(config: ProjectConfig, args: argparse.Namespace) -> None:
    if args.data_dir is not None:
        config.paths.data_dir = Path(args.data_dir).expanduser().resolve()
    if args.artifacts_dir is not None:
        config.paths.artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()


def main() -> None:
    args = parse_args()

    config = DEFAULT_CONFIG
    _override_config_from_args(config, args)

    set_seed(config.data.random_seed)

    splits_dir = config.paths.artifacts_dir / "splits"
    model_path = config.paths.artifacts_dir / "models" / "cancernet_idc.h5"

    if not splits_dir.exists():  # pragma: no cover - runtime check
        raise FileNotFoundError(
            f"Splits directory '{splits_dir}' not found. Run train.py first."
        )
    if not model_path.exists():  # pragma: no cover - runtime check
        raise FileNotFoundError(f"Model file '{model_path}' not found. Run train.py first.")

    # Load test split
    test_df_path = splits_dir / "test.csv"
    if not test_df_path.exists():  # pragma: no cover - runtime check
        raise FileNotFoundError(f"Test CSV '{test_df_path}' not found. Run train.py first.")

    test_df = pd.read_csv(test_df_path)

    logger.info("Loaded test split with %d samples", len(test_df))

    # Build dataset
    test_ds = make_tf_dataset(test_df, config.data, shuffle=False, augment=False)

    # Load model
    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(model_path)

    logger.info("Evaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    logger.info("Test results: %s", dict(zip(model.metrics_names, test_results)))

    # Predictions and confusion matrix
    y_true = test_df["label"].values.astype("int32")
    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Benign", "IDC"])

    reports_dir = config.paths.artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    with (reports_dir / "classification_report_eval.txt").open("w", encoding="utf-8") as f:
        f.write(report)

    np.save(reports_dir / "confusion_matrix_eval.npy", cm)

    logger.info("Classification report (evaluation):\n%s", report)

    figures_dir = config.paths.artifacts_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        cm,
        figures_dir / "confusion_matrix_eval.png",
        class_names=["Benign", "IDC"],
    )

    logger.info("Evaluation complete. Results written to %s", reports_dir)


if __name__ == "__main__":  # pragma: no cover
    main()
