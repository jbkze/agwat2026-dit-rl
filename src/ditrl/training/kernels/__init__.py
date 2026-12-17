"""The compiled numerics of the batched PPO trainer.

    fused         network passes, PPO update and actions of ppo.Agents
    blas          matrix products in a fixed summation order, without calling BLAS
"""
