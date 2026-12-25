# Three-Pole Balancer

A cart on a rail balances **three poles stacked on top of each other**, using a policy trained with reinforcement learning (PPO) in MuJoCo.

<!-- Add a GIF here: ![three poles balancing](results/three_pole.gif) -->

## The system

| Part | Value |
|---|---|
| Cart | 1.0 kg, travels ±2.4 m on a rail |
| Drive | belt drive following a speed command: max 2 m/s, max 15 m/s², force limit 60 N |
| Poles | 3 free hinges in series, each 0.5 m long and 0.1 kg |
| Control | one decision every 10 ms (100 Hz) |
| Actions | 2: accelerate left or accelerate right |

**Observation (9 numbers):** cart position and speed, the angle and angular velocity of each pole measured from vertical, and the previous action.

**Reward per step:**

```
r = 1 − 0.1·|x| − (|φ1| + |φ2| + |φ3|) + 1·[all poles within ±2° of vertical]
```

where x is the cart position (m) and φi is pole i's angle from vertical (rad). The constant +1 keeps the reward positive while the poles are up, so falling early never pays.

An episode ends when any pole tilts past 30°, the cart passes ±2.3 m, or after 60 s.

## Results

| Version | Training episode length | Training steps | Balance time in testing |
|---|---|---|---|
| v1 | 20 s | 10M | falls after ~52 s |
| v2 | 60 s | 10M | _fill in from `test_policy.py`_ |

**Finding:** the policy only learned to stay stable for as long as its training episodes lasted. With 20 s episodes it slowly drifted and fell after ~52 s; training on longer episodes _(fill in what changed)_.

## Run it

```bash
pip install -r requirements.txt
python train.py                      
python play.py                      
python test_policy.py                  
python test_policy.py runs/three_pole 2  
tensorboard --logdir runs              
```

## Files

| File | What it does |
|---|---|
| `three_pole_model.py` | builds the MuJoCo model (cart, rail, three poles, drive) |
| `three_pole_env.py` | the Gymnasium environment: observation, actions, reward, termination |
| `train.py` | PPO training with parallel workers, checkpoints and TensorBoard logs |
| `play.py` | watch a trained policy |
| `test_policy.py` | measure a trained policy without a window, optionally with pushes |
