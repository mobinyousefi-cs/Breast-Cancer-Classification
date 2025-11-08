#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package initializer for the breast_cancer_idc project.

Usage:
This file allows Python to treat the directory as a package.

Notes:
- See README.md for full project description and usage details.
"""

from importlib.metadata import version, PackageNotFoundError

__all__ = ["__version__"]

try:  # pragma: no cover
    __version__ = version("breast-cancer-idc-classification")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"
