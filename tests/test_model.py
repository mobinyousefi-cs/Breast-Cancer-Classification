#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: test_model.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Basic unit tests for the CancerNet model definition.

Usage:
pytest tests/test_model.py
"""

from __future__ import annotations

import numpy as np

from breast_cancer_idc.config import DataConfig, ModelConfig
from breast_cancer_idc.model import build_cancernet, compile_cancernet


def test_build_cancernet_output_shape() -> None:
    data_config = DataConfig(image_size=50, channels=3, num_classes=2)
    model_config = ModelConfig()

    model = build_cancernet(data_config, model_config)
    assert model.output_shape[-1] == data_config.num_classes


def test_cancernet_forward_pass() -> None:
    data_config = DataConfig(image_size=50, channels=3, num_classes=2)
    model_config = ModelConfig()

    model = build_cancernet(data_config, model_config)
    model = compile_cancernet(model, model_config)

    dummy_input = np.random.rand(4, 50, 50, 3).astype("float32")
    outputs = model.predict(dummy_input, verbose=0)

    assert outputs.shape == (4, data_config.num_classes)
    # Softmax outputs should sum to 1 along last axis
    np.testing.assert_allclose(outputs.sum(axis=1), np.ones(4), rtol=1e-5, atol=1e-5)
