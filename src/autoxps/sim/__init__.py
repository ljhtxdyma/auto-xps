"""autoxps.sim —— 仿真引擎。"""
from autoxps.sim.augment import AugmentConfig, augment_random
from autoxps.sim.combine import combine, sample_fractions

__all__ = ["AugmentConfig", "augment_random", "combine", "sample_fractions"]
