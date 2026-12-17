"""The compiled numerics of the batched PPO trainer.

    fused         network passes, PPO update and actions of ppo.Agents
    blas          matrix products with the bits of numba's np.dot, without calling BLAS
    fastmath      float32 tanh, exp and log with the bits of the C library (fastmath.cl for OpenCL)
    gpu           the PPO update on an OpenCL GPU (ppo_update.cl)
"""
