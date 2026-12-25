import sys
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from three_pole_env import ThreePoleEnv

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/three_pole"
EPISODES = 10
TEST_SECONDS = 300
PUSH_N = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

env = ThreePoleEnv()
env.max_steps = int(TEST_SECONDS / env.dt)
norm = VecNormalize.load(f"{RUN}/final_vecnormalize.pkl", DummyVecEnv([lambda: ThreePoleEnv()]))
norm.training = False
model = PPO.load(f"{RUN}/final_model", device="cpu")
top = env.model.body("pole3").id
push_every = int(5.0 / env.dt)
push_len = int(0.1 / env.dt)

print(f"testing {RUN}: {EPISODES} episodes of up to {TEST_SECONDS} s, push = {PUSH_N} N\n")
times = []
for ep in range(EPISODES):
    obs, _ = env.reset(seed=ep)
    worst_x, worst_angle = 0.0, 0.0
    for t in range(env.max_steps):
        pushing = PUSH_N > 0 and t > 0 and t % push_every < push_len
        env.data.xfrc_applied[top, 0] = PUSH_N if pushing else 0.0
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        x = env.data.qpos[0]
        angles, _ = env._pole_angles()
        worst_x = max(worst_x, abs(x))
        worst_angle = max(worst_angle, np.degrees(np.max(np.abs(angles))))
        if terminated or truncated:
            break
    seconds = (t + 1) * env.dt
    times.append(seconds)
    if truncated:
        why = "survived the whole test"
    elif abs(x) > 2.3:
        why = f"cart reached the end of the rail (x = {x:+.2f} m)"
    else:
        why = f"a pole fell (angles from vertical: {np.round(np.degrees(angles), 1)} deg)"
    print(f"episode {ep + 1:2d}: {seconds:6.1f} s   worst |x| {worst_x:4.2f} m   worst angle {worst_angle:4.1f} deg   -> {why}")

print(f"\naverage: {np.mean(times):.1f} s   shortest: {np.min(times):.1f} s   survived all {TEST_SECONDS} s: "
      f"{sum(t >= TEST_SECONDS - env.dt for t in times)}/{EPISODES}")
