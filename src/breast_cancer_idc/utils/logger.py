#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Breast Cancer Classification with Deep Learning (CancerNet IDC)
File: logger.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Simple logging utility for consistent logging configuration across the project.

Usage:
from breast_cancer_idc.utils import get_logger
logger = get_logger(__name__)
"""

from __future__ import annotations

import logging
from typing import Optional


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger instance with a standard configuration.

    If logging has not been configured yet, configure a basic formatter.
    """

    logger = logging.getLogger(name if name is not None else __name__)

    if not logging.getLogger().handlers:
        # Root logger configuration
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    return logger
