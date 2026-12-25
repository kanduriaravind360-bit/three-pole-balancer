import sys
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from three_pole_env import ThreePoleEnv

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/three_pole"

env = ThreePoleEnv(render_mode="human")
env.max_steps = 10**9
venv = VecNormalize.load(f"{RUN}/final_vecnormalize.pkl", DummyVecEnv([lambda: env]))
venv.training = False
venv.norm_reward = False
model = PPO.load(f"{RUN}/final_model", device="cpu")

obs = venv.reset()
steps = 0
while True:
    start = time.time()
    action, _ = model.predict(obs, deterministic=True)
    obs, _, done, _ = venv.step(action)
    steps += 1
    if done[0]:
        print(f"fell after {steps} steps ({steps * env.dt:.1f} s)")
        steps = 0
    time.sleep(max(0.0, env.dt - (time.time() - start)))
