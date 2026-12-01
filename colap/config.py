import os
from pathlib import Path

HOME = Path(os.environ.get('STABLEWM_HOME', Path.home() / '.stable_worldmodel')).expanduser()
CHECKPOINTS = HOME / 'checkpoints'
HELDOUT = HOME / 'heldout'

SEEDS = (0, 1, 2, 42)
NUM_EVAL = 50
FUTURES = 8

TASKS = {
    'tworoom_trap': dict(
        dataset='tworoom_trap_p0.5.lance', lewm_data='tworoom',
        lewm_epochs=100, lewm_epoch=78, budget=50, horizon=5,
        ttg_steps=60000, sampler_fallback=False),
    'tworoom_bridge': dict(
        dataset='tworoom_bridge_p0.5.lance', lewm_data='tworoom',
        lewm_epochs=30, lewm_epoch=30, budget=200, horizon=5,
        ttg_steps=120000, sampler_fallback=False),
    'tworoom_slip': dict(
        dataset='tworoom_slip_p0.3.lance', lewm_data='tworoom',
        lewm_epochs=30, lewm_epoch=30, budget=50, horizon=5,
        ttg_steps=60000, sampler_fallback=False),
    'tworoom_lockeddoor': dict(
        dataset='tworoom_lockeddoor.lance', lewm_data='tworoom',
        lewm_epochs=100, lewm_epoch=100, budget=130, horizon=10,
        ttg_steps=60000, sampler_fallback=True),
    'reacher_thin': dict(
        dataset='reacher_hazard_thin_p0.5.lance', lewm_data='reacher',
        lewm_epochs=30, lewm_epoch=30, budget=200, horizon=5,
        ttg_steps=120000, sampler_fallback=False),
    'reacher_hazard': dict(
        dataset='reacher_hazard_p0.5.lance', lewm_data='reacher',
        lewm_epochs=30, lewm_epoch=30, budget=200, horizon=5,
        ttg_steps=120000, sampler_fallback=False),
    'pusht_pit': dict(
        dataset='pusht_pit_p0.5.lance', lewm_data='pusht',
        lewm_epochs=30, lewm_epoch=30, budget=50, horizon=5,
        ttg_steps=60000, sampler_fallback=False),
    'pusht_pusher': dict(
        dataset='pusht_pusher_pit_p0.5.lance', lewm_data='pusht',
        lewm_epochs=30, lewm_epoch=30, budget=200, horizon=5,
        ttg_steps=60000, sampler_fallback=False),
    'cube_drop': dict(
        dataset='cube_drop_p0.5.lance', lewm_data='cube',
        lewm_epochs=30, lewm_epoch=30, budget=50, horizon=5,
        ttg_steps=60000, sampler_fallback=True),
}


def run_dir(task):
    return CHECKPOINTS / f'lewm_{task}'


def lewm_path(task):
    return f'lewm_{task}/weights_epoch_{TASKS[task]["lewm_epoch"]}.pt'


def component_path(task, name):
    return run_dir(task) / f'{name}.pt'
