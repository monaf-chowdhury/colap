<div align="center">

<h1>CoLaP</h1>
<h3>Contingency Planning with Latent World Models under Irreversible Outcomes</h3>

</div>

CoLaP plans on top of a frozen [LeWM](https://github.com/galilai-group/stable-worldmodel) world model. It samples several futures per plan, scores them with a learned asymmetric time-to-goal, and lets the plan branch on what the agent will observe. This repository reproduces Table 1 of the paper: nine stochastic tasks and ten methods.

## Installation

Python 3.10 and a CUDA GPU are required.

```bash
pip install -r requirements.txt
```

Datasets and checkpoints are written to `$STABLEWM_HOME` (default `~/.stable_worldmodel`). The two PushT tasks replay the LeWM PushT expert data, so `pusht_expert_train.h5` must be in `$STABLEWM_HOME/datasets`.

## Usage

The whole pipeline of one task (data, world model, components, baselines, evaluation):

```bash
bash run.sh tworoom_trap
```

Tasks: `tworoom_trap`, `tworoom_bridge`, `tworoom_slip`, `tworoom_lockeddoor`, `reacher_thin`, `reacher_hazard`, `pusht_pit`, `pusht_pusher`, `cube_drop`.

Each step can also be run on its own:

```bash
python -m scripts.collect --task tworoom_trap --split train      # and --split heldout
python -m scripts.train_lewm --task tworoom_trap                 # frozen afterwards
python -m scripts.train_time_to_goal --task tworoom_trap         # asymmetric time-to-goal (QRL)
python -m scripts.train_sampler --task tworoom_trap              # future sampler, on held-out episodes
python -m scripts.train_tempo --task tworoom_trap                # TEMPO baseline
python -m scripts.train_gcrl --task tworoom_trap --algo gciql --seed 0
python -m scripts.eval --task tworoom_trap --method colap --seed 0
python -m scripts.table                                          # Table 1 from all results
```

Methods: `lewm`, `one_future`, `mc_dropout`, `tempo`, `sampler`, `cvar`, `gcbc`, `gcivl`, `gciql`, `colap`. Every method that samples futures uses 8.

<!-- The planner is in [colap/planner.py](colap/planner.py), the sampler and the time-to-goal are in [colap/models.py](colap/models.py), and the task-specific settings are in [colap/config.py](colap/config.py). -->

## Reproducing the paper

Each method is evaluated on four seeds (0, 1, 2, 42) with 50 test episodes per seed.

## Acknowledgments

This code builds on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and stable-pretraining.
