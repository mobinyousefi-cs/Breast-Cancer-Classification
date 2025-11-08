#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: visualize.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Visualization helpers for plotting training curves and confusion matrices.

Usage:
python -m breast_cancer_idc.train [options]

Notes:
- Uses matplotlib only (no seaborn) for portability and fewer dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .utils import get_logger


logger = get_logger(__name__)


def plot_training_curves(history: Dict[str, Sequence[float]], output_path: Path) -> None:
    """Plot loss and metric curves from a training history.

    Parameters
    ----------
    history:
        A history dictionary as returned by Keras `History.history`.
    output_path:
        Path to the PNG file where the figure will be saved.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("loss", [])) + 1)

    plt.figure(figsize=(10, 4))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.get("loss", []), label="Train")
    if "val_loss" in history:
        plt.plot(epochs, history["val_loss"], label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    # Accuracy
    plt.subplot(1, 2, 2)
    if "accuracy" in history:
        plt.plot(epochs, history.get("accuracy", []), label="Train")
    if "val_accuracy" in history:
        plt.plot(epochs, history.get("val_accuracy", []), label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    logger.info("Saved training curves to %s", output_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    class_names: Iterable[str] | None = None,
) -> None:
    """Plot a confusion matrix as an image.

    Parameters
    ----------
    cm:
        2D confusion matrix array.
    output_path:
        Output PNG path.
    class_names:
        Optional class names for axis labels.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(im, ax=ax)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]
    class_names_list: List[str] = list(class_names)

    ax.set(
        xticks=np.arange(len(class_names_list)),
        yticks=np.arange(len(class_names_list)),
        xticklabels=class_names_list,
        yticklabels=class_names_list,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)

    logger.info("Saved confusion matrix figure to %s", output_path)
