#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: data.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Utilities for loading the IDC_regular breast histopathology dataset, splitting it
into train/validation/test sets, and building efficient tf.data pipelines with
optional on-the-fly data augmentation.

Usage:
python -m breast_cancer_idc.train [options]

Notes:
- The dataset directory must contain the subfolders `0/` and `1/` as in the
  original Kaggle IDC_regular dataset.
- Images are expected to be PNG files of size 50x50 pixels (RGB or grayscale).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import DataConfig


AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------------------
# Reproducibility helpers
# --------------------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set seeds for Python, NumPy, and TensorFlow to improve reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# --------------------------------------------------------------------------------------
# DataFrame construction and splitting
# --------------------------------------------------------------------------------------


def _collect_image_paths(root: Path) -> pd.DataFrame:
    """Collect all PNG image paths under `root`/0 and `root`/1.

    Parameters
    ----------
    root:
        Root directory of the IDC_regular dataset.

    Returns
    -------
    pd.DataFrame
        Dataframe with two columns: `filepath` (str) and `label` (int).
    """

    filepaths: list[str] = []
    labels: list[int] = []

    for label_str in ("0", "1"):
        class_dir = root / label_str
        if not class_dir.exists():  # pragma: no cover - runtime check
            raise FileNotFoundError(
                f"Expected class directory '{class_dir}' not found. "
                "Ensure your data directory contains '0' and '1' subfolders."
            )

        for path in class_dir.rglob("*.png"):
            filepaths.append(str(path.resolve()))
            labels.append(int(label_str))

    df = pd.DataFrame({"filepath": filepaths, "label": labels})
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def load_idc_dataframe(data_dir: Path) -> pd.DataFrame:
    """Public wrapper around `_collect_image_paths` for clarity."""

    return _collect_image_paths(data_dir)


def train_val_test_split(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train/validation/test partitions.

    Notes
    -----
    The `val_size` is interpreted as a fraction of the *remaining* data after
    removing the test set.
    """

    df_train_val, df_test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=random_state,
    )

    df_train, df_val = train_test_split(
        df_train_val,
        test_size=val_size,
        stratify=df_train_val["label"],
        random_state=random_state,
    )

    return df_train.reset_index(drop=True), df_val.reset_index(drop=True), df_test.reset_index(
        drop=True
    )


# --------------------------------------------------------------------------------------
# tf.data pipelines
# --------------------------------------------------------------------------------------


def _decode_and_resize(
    filepath: tf.Tensor,
    label: tf.Tensor,
    image_size: int,
    channels: int,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read an image from disk, decode it, resize it and normalize to [0, 1]."""

    image_bytes = tf.io.read_file(filepath)
    # IDC dataset uses PNG; enforce channels for consistency
    image = tf.io.decode_png(image_bytes, channels=channels)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def _augment_image(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Apply simple data augmentation to an image."""

    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    return image, label


def make_tf_dataset(
    df: pd.DataFrame,
    config: DataConfig,
    shuffle: bool,
    augment: bool,
) -> tf.data.Dataset:
    """Create a `tf.data.Dataset` from a dataframe.

    Parameters
    ----------
    df:
        Dataframe with columns `filepath` (str) and `label` (int).
    config:
        DataConfig instance controlling image size, batch size, etc.
    shuffle:
        Whether to shuffle the dataset.
    augment:
        Whether to apply augmentation (typically only for the training set).
    """

    filepaths = df["filepath"].values
    labels = df["label"].values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    if shuffle:
        buffer_size = config.batch_size * config.shuffle_buffer_multiplier
        ds = ds.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)

    ds = ds.map(
        lambda f, y: _decode_and_resize(
            f, y, image_size=config.image_size, channels=config.channels
        ),
        num_parallel_calls=AUTOTUNE,
    )

    if augment:
        ds = ds.map(_augment_image, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(config.batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def count_steps(num_samples: int, batch_size: int) -> int:
    """Return the number of steps per epoch for a given dataset size."""

    return int(np.ceil(num_samples / batch_size))
