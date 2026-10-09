"""Function-preserving architecture mutations (network morphisms) for RL agents.

morph.ops has no SB3 dependency; morph.sb3_sac adapts it to stable-baselines3 SAC.
"""
from morph.ops import (MODES, OPS, ResidualBlock, add_residual, apply, deepen, describe,
                       n_params, valid_ops, widen, widen_residual)
