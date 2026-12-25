import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from three_pole_model import N_POLES, MAX_SPEED, make_xml

REWARD = dict(
    alive=1.0,
    center=0.1,
    angle=1.0,
    upright_bonus=1.0,
    upright_tol=np.deg2rad(2.0),
)


class ThreePoleEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_string(make_xml())
        self.data = mujoco.MjData(self.model)
        self.max_speed = MAX_SPEED
        self.max_accel = 15.0
        self.frame_skip = 5
        self.dt = self.model.opt.timestep * self.frame_skip
        self.max_steps = 6000
        self.init_noise = 0.02
        self.fall_angle = np.deg2rad(30)

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2 + 2 * N_POLES + 1,), dtype=np.float32)

        self.render_mode = render_mode
        self.viewer = None

    def _pole_angles(self):
        return np.cumsum(self.data.qpos[1:]), np.cumsum(self.data.qvel[1:])

    def _obs(self):
        angles, speeds = self._pole_angles()
        obs = [self.data.qpos[0], self.data.qvel[0]]
        for a, w in zip(angles, speeds):
            obs += [a, w]
        obs.append(self.prev_action)
        return np.array(obs, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[1:] = self.np_random.uniform(-self.init_noise, self.init_noise, size=N_POLES)
        mujoco.mj_forward(self.model, self.data)
        self.speed_cmd = 0.0
        self.prev_action = 0.0
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        direction = 1.0 if action == 1 else -1.0
        self.speed_cmd = float(np.clip(self.speed_cmd + direction * self.max_accel * self.dt,
                                       -self.max_speed, self.max_speed))
        self.data.ctrl[0] = self.speed_cmd
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.prev_action = direction
        self.steps += 1

        x = self.data.qpos[0]
        angles, _ = self._pole_angles()
        reward = (REWARD["alive"]
                  - REWARD["center"] * abs(x)
                  - REWARD["angle"] * np.sum(np.abs(angles))
                  + REWARD["upright_bonus"] * float(np.all(np.abs(angles) < REWARD["upright_tol"])))

        terminated = bool(np.any(np.abs(angles) > self.fall_angle) or abs(x) > 2.3)
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, {}

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
