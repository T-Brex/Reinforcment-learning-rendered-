# Reward Hunter — Reinforcement Learning Playground

A side-view platform environment where an agent learns to intercept a moving
reward while crossing procedurally generated obstacles. The agent can move
left/right, jump with variable strength, and crouch. Obstacles include low and
tall barriers, overhead bars, gaps, and spiked balls. Each spiked-ball hit costs
one of the three health points. A fixed, elevated treasure is also available
once per episode and awards +25, compared with +10 for catching the moving target.
It compares two approaches:

- **DQN**: selects one of 12 combinations of left/neutral/right and full/partial jump, neutral, or crouch.
- **PPO**: outputs horizontal movement and jump/crouch commands in `[-1, 1]`.

The curriculum progressively increases the target's speed and the chance that
it changes direction.

## 1. Requirements

Recommended: Python 3.10–3.12. A CUDA-enabled PyTorch install is optional;
the project automatically uses CUDA when available and otherwise CPU.

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## 2. Train both algorithms

### Scegliere la difficolta

La rete usa la stessa forma degli input in tutti i livelli, quindi puoi continuare
lo stesso addestramento con `--resume` passando al livello successivo.

- Livello 1: solo il bersaglio mobile da intercettare.
- Livello 2: bersaglio mobile, ostacoli e tesoro in una posizione elevata sfidante.
- Livello 3: tutti gli elementi dei livelli precedenti, più le palle spinate.

Allenamento iniziale nel livello 1:

```bash
python train.py --algo dqn --difficulty 1 --episodes 1200
```

Prosegui nel livello 2 caricando gli stessi pesi della rete, senza modificare
la struttura della rete:

```bash
python train.py --algo dqn --difficulty 2 --episodes 1200 --resume runs/dqn_latest.pt --output runs_level2
```

Livello 3:

```bash
python train.py --algo dqn --difficulty 3 --episodes 1200 --resume runs_level2/dqn_latest.pt --output runs_level3
```

```bash
python train.py --algo both --episodes 1200
```

Or train one:

```bash
python train.py --algo dqn --episodes 1200
python train.py --algo ppo --episodes 1200
```

Continue an existing model while saving the fine-tuned checkpoint separately:

```bash
python train.py --algo dqn --episodes 1200 --resume runs/dqn_latest.pt --output runs_finetune --render
```

When resuming older checkpoints, the observation inputs for the treasure are
initialized to zero and existing ray/health weights are remapped, preserving
the previously learned inputs. Older DQN checkpoints also retain their learned
actions, with the added partial-jump outputs initialized for further training.
Use a different `--output` directory to keep the source checkpoint unchanged.

Training outputs are saved in `runs/`:
- `dqn_latest.pt`, `ppo_latest.pt`: model checkpoints
- `*_training.csv`: episode metrics
- `*_reward_curve.png`: moving-average reward
- `*_caught_curve.png`: moving-average number of rewards collected

For a quick smoke test, start with `--episodes 20`. This is not enough for
meaningful learning, but it checks that the pipeline runs.

## 3. Watch a trained agent

```bash
python play.py --algo dqn --model runs/dqn_latest.pt
python play.py --algo ppo --model runs/ppo_latest.pt
```

The game opens fullscreen at the current display resolution and adapts the
playfield and inspection panel to the available space. Press `ESC` to close.
Hover a neuron to inspect it, click to select it, then use the mouse wheel to
scroll its incoming weights. Press `V` to switch between all values in the
selected layer and the selected neuron's weights. With PPO, press `TAB` to
switch between the policy and value networks.

## 4. How the environment works

Observation (25 values with the default seven rays): agent and target
position/velocity, nearest obstacle distance/size/type, grounded/crouching
state, relative treasure position and availability, one distance per forward
vision ray, and health. The ray-angle configuration also determines the network
input size automatically. Rays are numbered in the game and use the same IDs in
the input-neuron list. Red rays hit an obstacle and pale rays are clear.

Positions are normalized to `[0, 1]`; velocities are normalized to roughly
`[-1, 1]`.

Reward:
- small positive/negative shaping based on whether distance to the target shrinks
- `+10` when the agent catches the target
- small per-step cost to encourage efficient interception

The target moves within the side-view play area while the treasure remains at a
fixed elevated position. The agent has horizontal inertia, gravity, and a
maximum speed; PPO's jump command controls jump strength. Solid blocks stop or
support the agent instead of restarting the episode. Falling into a gap returns
the agent to its nearest edge without costing health. Only spiked balls remove
one of three health points; the agent is knocked away after a hit, and the
episode restarts from the left only after the third hit. Episodes are limited
to 880 steps (about 15 seconds at 60 FPS).

Checkpoints from earlier observation sizes can be fine-tuned with `--resume`;
the new inputs start with zero weights and can be learned during training.

## 5. Fair comparison notes

Both agents share the same state, physics, reward function, and curriculum.
DQN has 12 movement/jump/crouch commands; PPO controls horizontal movement and
jump/crouch intensity continuously. Compare the CSV files and reward/capture curves, preferably over
multiple random seeds. A single run is not a scientific benchmark.

## 6. Important limitations / next experiments

This is a deliberately compact educational baseline, not a production RL
benchmark. The DQN and PPO implementations use standard simplified training
loops. In particular, PPO uses a clipped Gaussian action distribution; actions
are clipped to the environment bounds. For more rigorous experiments, consider
a tanh-squashed Gaussian policy with corrected log-probabilities, multiple
independent seeds, periodic deterministic evaluation, and checkpoint selection
by evaluation score.

Good next extensions:
1. Add more obstacle layouts and multi-stage levels.
2. Add multiple rewards and let the agent choose which to intercept.
3. Add a prediction trail showing where the moving target may travel.
4. Extend the live neuron-activation panel with training statistics.
5. Compare against a simple hand-coded pursuit baseline.

## Live training (watch and control the agent)

Start a visible fullscreen training session:

```bash
python train.py --algo dqn --episodes 1200 --render
```

Choose `--algo ppo` for PPO or `--algo both` to train DQN and then PPO sequentially.
Use `--speed 60` to set the initial rendering speed in FPS. While the window is open:

- `SPACE`: pause / resume
- `+` / `-`: increase / decrease rendering speed
- `ESC`: stop training and save the current checkpoint and episode log

The display adapts to the current monitor. The right panel shows the live
activations for every input and hidden/output neuron. Input neurons are named
for their state feature and explain its normalization; select an input to see
its outgoing weights to the first hidden layer, or select a hidden neuron to
inspect its incoming weights and contributions. Every output neuron is listed
alongside the action it controls. `V` toggles values and weights, the mouse
wheel scrolls, and `TAB` switches between PPO's policy and value networks. The
training dashboard plots episode reward, target captures, and loss live. The
`runs/` folder receives checkpoints and CSV logs as training progresses.

For a faster headless run, omit `--render`.
