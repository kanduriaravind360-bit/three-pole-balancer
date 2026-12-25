import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback

from three_pole_env import ThreePoleEnv

RUN = "runs/three_pole"
TOTAL_STEPS = 10_000_000
N_ENVS = max(1, (os.cpu_count() or 2) - 2)
SEED = 0

if __name__ == "__main__":
    env = make_vec_env(ThreePoleEnv, n_envs=N_ENVS, seed=SEED,
                       vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="fork"))
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    n_steps = 1024
    model = PPO(
        "MlpPolicy", env,
        n_steps=n_steps,
        batch_size=(n_steps * N_ENVS) // 8,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        tensorboard_log=RUN,
        device="cpu",
        seed=SEED,
        verbose=1,
    )
    print(f"training with {N_ENVS} workers")

    checkpoints = CheckpointCallback(save_freq=max(1, 250_000 // N_ENVS), save_path=f"{RUN}/checkpoints",
                                     name_prefix="model", save_vecnormalize=True)
    model.learn(total_timesteps=TOTAL_STEPS, callback=checkpoints)

    model.save(f"{RUN}/final_model")
    env.save(f"{RUN}/final_vecnormalize.pkl")
    print("saved to", RUN)
