#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Agent PPO Algorithm Module.
Agent PPO 算法模块。

Exports:
    - AlgorithmPPO: flat PPO
    - AlgorithmLBC: teacher-student MSE distillation
导出：
    - AlgorithmPPO：flat PPO
    - AlgorithmLBC：教师-学生 MSE 蒸馏
"""

def __getattr__(name):
    if name == "AlgorithmPPO":
        from .algorithm_ppo import AlgorithmPPO

        return AlgorithmPPO
    if name == "AlgorithmLBC":
        from .algorithm_lbc import AlgorithmLBC

        return AlgorithmLBC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AlgorithmPPO",
    "AlgorithmLBC",
]
