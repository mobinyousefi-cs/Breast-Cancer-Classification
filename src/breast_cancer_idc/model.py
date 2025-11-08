#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: model.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Definition of the CancerNet CNN architecture used for IDC histopathology image
classification, along with a convenience function to compile the model.

Usage:
python -m breast_cancer_idc.train [options]

Notes:
- The model is intentionally compact for easier experimentation and faster
  training on limited hardware.
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics

from .config import DataConfig, ModelConfig


def build_cancernet(
    data_config: DataConfig,
    model_config: ModelConfig,
) -> tf.keras.Model:
    """Build the CancerNet CNN architecture.

    Parameters
    ----------
    data_config:
        DataConfig instance providing input shape and number of classes.
    model_config:
        ModelConfig instance providing model-level hyperparameters.
    """

    input_shape: Tuple[int, int, int] = (
        data_config.image_size,
        data_config.image_size,
        data_config.channels,
    )

    inputs = layers.Input(shape=input_shape, name="input_image")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = layers.Dropout(model_config.dropout_rate)(x)

    # Global pooling + dense classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(model_config.dropout_rate)(x)

    outputs = layers.Dense(data_config.num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CancerNet_IDC")
    return model


def compile_cancernet(
    model: tf.keras.Model,
    model_config: ModelConfig,
) -> tf.keras.Model:
    """Compile the CancerNet model with appropriate loss and metrics."""

    optimizer = optimizers.Adam(learning_rate=model_config.learning_rate)
    loss = losses.SparseCategoricalCrossentropy()
    metric_list = [
        metrics.SparseCategoricalAccuracy(name="accuracy"),
        metrics.AUC(name="auc"),
    ]

    model.compile(optimizer=optimizer, loss=loss, metrics=metric_list)
    return model
