#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: train.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Entry point for training the CancerNet IDC classifier on the IDC_regular
histopathology dataset using Keras.

Usage:
python -m breast_cancer_idc.train --data-dir PATH/TO/IDC_regular_ps50_idx5 --output-dir artifacts

Notes:
- Expects the Kaggle IDC dataset extracted so that the root directory contains
  `0/` and `1/` subfolders.
- Saves models, history, data splits, and reports under the output artifacts
  directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .config import DEFAULT_CONFIG, ProjectConfig
from .data import (
    count_steps,
    load_idc_dataframe,
    make_tf_dataset,
    set_seed,
    train_val_test_split,
)
from .model import build_cancernet, compile_cancernet
from .utils import get_logger
from .visualize import plot_training_curves, plot_confusion_matrix


logger = get_logger(__name__)


# --------------------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CancerNet IDC on the IDC_regular histopathology dataset.",
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=False,
        default=None,
        help="Path to IDC_regular_ps50_idx5 dataset root (containing 0/ and 1/).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=False,
        default=None,
        help="Directory where artifacts (models, history, reports) will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=False,
        default=None,
        help="Number of training epochs (overrides config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        required=False,
        default=None,
        help="Mini-batch size (overrides config).",
    )

    return parser.parse_args()


# --------------------------------------------------------------------------------------
# Training logic
# --------------------------------------------------------------------------------------


def _override_config_from_args(config: ProjectConfig, args: argparse.Namespace) -> None:
    """Apply CLI overrides to the default configuration in-place."""

    if args.data_dir is not None:
        config.paths.data_dir = Path(args.data_dir).expanduser().resolve()
    if args.output_dir is not None:
        config.paths.artifacts_dir = Path(args.output_dir).expanduser().resolve()
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.batch_size is not None:
        config.data.batch_size = args.batch_size


def _save_splits(
    artifacts_dir: Path,
    train_df,
    val_df,
    test_df,
) -> None:
    splits_dir = artifacts_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)


def _save_history(artifacts_dir: Path, history_dict: Dict[str, Any]) -> None:
    history_dir = artifacts_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    history_path = history_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)


def _evaluate_on_test(
    model,
    test_ds,
    y_true: np.ndarray,
    artifacts_dir: Path,
    class_names: Tuple[str, str] = ("Benign", "IDC"),
) -> None:
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Evaluating on test set...")
    test_results = model.evaluate(test_ds, verbose=1)
    logger.info("Test results: %s", dict(zip(model.metrics_names, test_results)))

    # Predictions for confusion matrix
    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names)

    # Save report and confusion matrix
    with (reports_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report)

    np.save(reports_dir / "confusion_matrix.npy", cm)

    logger.info("Classification report:\n%s", report)

    # Plot confusion matrix
    figures_dir = artifacts_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        cm,
        figures_dir / "confusion_matrix.png",
        class_names=class_names,
    )


def main() -> None:
    args = parse_args()

    config = DEFAULT_CONFIG
    _override_config_from_args(config, args)

    # Ensure artifact directories exist
    config.paths.ensure_directories()

    logger.info("Using data directory: %s", config.paths.data_dir)
    logger.info("Using artifacts directory: %s", config.paths.artifacts_dir)

    # Reproducibility
    set_seed(config.data.random_seed)

    # Load and split data
    df = load_idc_dataframe(config.paths.data_dir)
    logger.info("Loaded %d image patches", len(df))

    df_train, df_val, df_test = train_val_test_split(
        df,
        test_size=config.data.test_size,
        val_size=config.data.val_size,
        random_state=config.data.random_seed,
    )

    logger.info(
        "Train/Val/Test sizes: %d / %d / %d",
        len(df_train),
        len(df_val),
        len(df_test),
    )

    _save_splits(config.paths.artifacts_dir, df_train, df_val, df_test)

    # Build tf.data datasets
    train_ds = make_tf_dataset(
        df_train,
        config.data,
        shuffle=True,
        augment=config.data.augment,
    )
    val_ds = make_tf_dataset(df_val, config.data, shuffle=False, augment=False)
    test_ds = make_tf_dataset(df_test, config.data, shuffle=False, augment=False)

    # Model
    model = build_cancernet(config.data, config.model)
    model = compile_cancernet(model, config.model)

    logger.info("Model summary:\n%s", model.summary())

    # Callbacks
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    checkpoint_path = config.paths.artifacts_dir / "models" / "cancernet_idc.h5"

    early_stopping = EarlyStopping(
        monitor=config.training.monitor_metric,
        mode=config.training.monitor_mode,
        patience=config.training.early_stopping_patience,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor=config.training.monitor_metric,
        mode=config.training.monitor_mode,
        factor=config.training.reduce_lr_factor,
        patience=config.training.reduce_lr_patience,
        verbose=1,
    )

    model_checkpoint = ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor=config.training.monitor_metric,
        mode=config.training.monitor_mode,
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    steps_per_epoch = count_steps(len(df_train), config.data.batch_size)
    validation_steps = count_steps(len(df_val), config.data.batch_size)

    logger.info("Starting training for up to %d epochs", config.training.epochs)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.training.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=[early_stopping, reduce_lr, model_checkpoint],
        verbose=1,
    )

    # Save history
    history_dict: Dict[str, Any] = history.history
    _save_history(config.paths.artifacts_dir, history_dict)

    # Plot training curves
    plot_training_curves(
        history_dict,
        config.paths.artifacts_dir / "figures" / "training_curves.png",
    )

    # Evaluate on test set
    y_true = df_test["label"].values.astype("int32")
    _evaluate_on_test(
        model,
        test_ds,
        y_true,
        config.paths.artifacts_dir,
        class_names=("Benign", "IDC"),
    )

    logger.info("Training complete. Best model saved to %s", checkpoint_path)


if __name__ == "__main__":  # pragma: no cover
    main()
