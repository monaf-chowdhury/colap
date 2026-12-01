from copy import deepcopy
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch
from torchvision.transforms import v2 as transforms

import stable_worldmodel as swm

import colap.envs
from colap.envs.tworoom import TwoRoomLockedDoorEnv

TEST_TASKS = Path(__file__).with_name('test_tasks.npz')
TWOROOM_KEYS = ('action', 'proprio')
PUSHT_KEYS = ('action', 'proprio', 'state')


def img_transform(img_size=224):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=img_size),
    ])


def _unwrapped(world):
    return [world.envs.envs[i].unwrapped for i in range(world.num_envs)]


class Task:
    goal_keys = ('goal',)

    def __init__(self, name, env_name, keys_to_cache, **env_kwargs):
        self.name, self.env_name, self.keys_to_cache = name, env_name, list(keys_to_cache)
        self._env_kwargs = env_kwargs

    def make_world(self, num_envs, budget):
        return swm.World(env_name=self.env_name, num_envs=num_envs,
                         max_episode_steps=2 * budget, image_shape=(224, 224), **self._env_kwargs)

    def make_tasks(self, n, seed):
        with np.load(TEST_TASKS) as d:
            return d[f'{self.name}_{seed}_start'][:n], d[f'{self.name}_{seed}_goal'][:n]

    def evaluate(self, world, starts, goals, budget, reset_seed):
        envs, snapshot = self._reset(world, starts, goals, reset_seed)
        success = np.zeros(len(envs), dtype=bool)
        failure, track = self._failure(envs)

        def on_step(world, mask):
            world.infos.update(deepcopy(snapshot))
            success[:] |= world.terminateds
            track()

        world._run(max_steps=budget, mode='wait', on_step=on_step)
        return {'success': success, 'failure': failure}

    def _reset(self, world, starts, goals, reset_seed):
        options = [{'state': starts[i], 'goal_state': goals[i]} for i in range(world.num_envs)]
        world.reset(seed=reset_seed, options=options)
        keys = [k for k in ('goal', 'goal_state', 'goal_proprio') if k in world.infos]
        return _unwrapped(world), {k: world.infos[k].copy() for k in keys}

    def _failure(self, envs):
        fell = np.zeros(len(envs), dtype=bool)

        def track():
            for i, e in enumerate(envs):
                fell[i] |= bool(e.fallen)

        return fell, track


class TwoRoomTask(Task):
    def _goal_images(self, envs):
        return [np.stack([e._target_img.permute(1, 2, 0).cpu().numpy() for e in envs])]

    def _reset(self, world, starts, goals, reset_seed):
        options = [{'state': starts[i], 'target_state': goals[i]} for i in range(world.num_envs)]
        world.reset(seed=reset_seed, options=options)
        envs = _unwrapped(world)
        prefix = world.infos['pixels'].shape[:2]
        for k, imgs in zip(self.goal_keys, self._goal_images(envs)):
            world.infos[k] = np.broadcast_to(imgs[:, None], prefix + imgs.shape[1:]).copy()
        world.infos['goal_proprio'] = np.broadcast_to(goals[:, None], prefix + goals.shape[1:]).copy()
        return envs, {k: world.infos[k].copy() for k in (*self.goal_keys, 'goal_proprio')}


class SlipTask(TwoRoomTask):
    def _failure(self, envs):
        return np.zeros(len(envs), dtype=bool), lambda: None


class LockedDoorTask(TwoRoomTask):
    goal_keys = ('goal', 'goal_v1', 'goal_v2')

    def _goal_images(self, envs):
        variants = [e.goal_variants() for e in envs]
        return [np.stack([v[j] for v in variants]) for j in range(len(self.goal_keys))]

    def _failure(self, envs):
        door = TwoRoomLockedDoorEnv
        wrong_first = np.zeros(len(envs), dtype=bool)
        revealed = np.array([bool(e.revealed) for e in envs])

        def track():
            for i, e in enumerate(envs):
                if e.revealed and not revealed[i]:
                    x, y = (float(v) for v in e.agent_position)
                    sx, sy = door.SWITCH_XY
                    ly = float(door.DOOR_Y[e.locked])
                    at_switch = (x - sx) ** 2 + (y - sy) ** 2 < door.SWITCH_R ** 2
                    at_locked = (x - door.WALL_CENTER) ** 2 + (y - ly) ** 2 < door.DOOR_R ** 2
                    wrong_first[i] = not at_switch and at_locked
                    revealed[i] = True

        return wrong_first, track


CUBE_WORLD = dict(env_type='single', ob_type='states', multiview=False, width=224, height=224,
                  visualize_info=False, terminate_at_goal=True)

TASKS = {t.name: t for t in (
    TwoRoomTask('tworoom_trap', 'swm/TwoRoomTrap-v0', TWOROOM_KEYS, fall_prob=0.5),
    TwoRoomTask('tworoom_bridge', 'swm/TwoRoomBridge-v0', TWOROOM_KEYS, fall_prob=0.5),
    SlipTask('tworoom_slip', 'swm/TwoRoomSlip-v0', TWOROOM_KEYS, slip_prob=0.3),
    LockedDoorTask('tworoom_lockeddoor', 'swm/TwoRoomLockedDoor-v0', TWOROOM_KEYS),
    Task('reacher_thin', 'swm/ReacherHazardThin-v0', ('action',), task='qpos_match', fall_prob=0.5),
    Task('reacher_hazard', 'swm/ReacherHazard-v0', ('action',), task='qpos_match', fall_prob=0.5),
    Task('pusht_pit', 'swm/PushTPit-v0', PUSHT_KEYS, fall_prob=0.5),
    Task('pusht_pusher', 'swm/PushTPusherPit-v0', PUSHT_KEYS, fall_prob=0.5),
    Task('cube_drop', 'swm/OGBCubeDrop-v0', ('action',), **CUBE_WORLD, fall_prob=0.5),
)}
