"""DRL training: the environments, the batched PPO trainer and the stable-baselines3 trainer.

    spec          what an environment is: EnvSpec, budget handlings, rewards, profit
    observations  the observation features and their sets
    env           IrrigationEnv, the gymnasium environment on the AquaCrop fork (DRL jobs, rules)
    sb3           training and evaluation of single agents with stable-baselines3 (`ditrl run`)
    batch_env     BatchEnv, many environments at once on the compiled crop model
    ppo           PPO settings and the agents of a group: parameters, actions, update
    rollout       the steps of a rollout as one compiled loop
    train         training a group of agents side by side on one BatchEnv
    run           `ditrl batch run`: the DRL jobs of the plan, trained in groups
    check         `ditrl batch check`: BatchEnv against IrrigationEnv, step by step
    regress       `ditrl batch regress`: recorded short trainings of the batched trainer
    kernels       the compiled numerics of the batched trainer
"""
