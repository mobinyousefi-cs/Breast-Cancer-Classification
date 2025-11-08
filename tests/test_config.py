#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: test_config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Basic unit tests for the configuration module.

Usage:
pytest tests/test_config.py
"""

from __future__ import annotations

from breast_cancer_idc.config import DEFAULT_CONFIG, ProjectConfig


def test_default_config_types() -> None:
    config = DEFAULT_CONFIG
    assert isinstance(config, ProjectConfig)
    assert config.data.image_size > 0
    assert config.data.num_classes == 2
    assert config.training.epochs > 0


def test_paths_ensure_directories(tmp_path) -> None:
    config = ProjectConfig()
    config.paths.artifacts_dir = tmp_path / "artifacts"

    config.paths.ensure_directories()

    assert (config.paths.artifacts_dir / "models").exists()
    assert (config.paths.artifacts_dir / "history").exists()
    assert (config.paths.artifacts_dir / "reports").exists()
    assert (config.paths.artifacts_dir / "splits").exists()
    assert (config.paths.artifacts_dir / "figures").exists()
