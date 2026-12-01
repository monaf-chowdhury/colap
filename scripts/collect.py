import argparse
import queue
import threading

import h5py
import hdf5plugin
import numpy as np

import stable_worldmodel as swm
from stable_worldmodel.data.formats.lance import LanceWriter
from stable_worldmodel.envs.two_room import ExpertPolicy

from colap import config
from colap.envs.cube import CubeDropEnv
from colap.envs.pusht import PushTPit, PushTPusherPit
from colap.envs.reacher import ReacherHazard, ReacherHazardThin
from colap.envs.tworoom import LockedDoorExpert

WORLD = {
    'tworoom_trap': ('swm/TwoRoomTrap-v0', 100, {'fall_prob': 0.5},
                     {'train': (10000, 3072), 'heldout': (5000, 2026)}),
    'tworoom_bridge': ('swm/TwoRoomBridge-v0', 100, {'fall_prob': 0.5},
                       {'train': (10000, 3072), 'heldout': (5000, 4048)}),
    'tworoom_slip': ('swm/TwoRoomSlip-v0', 100, {'slip_prob': 0.3},
                     {'train': (10000, 3072), 'heldout': (5000, 4048)}),
    'tworoom_lockeddoor': ('swm/TwoRoomLockedDoor-v0', 200, {},
                           {'train': (6000, 3072), 'heldout': (5000, 2026)}),
}
REPLAY = {'pusht_pit': PushTPit, 'pusht_pusher': PushTPusherPit}
IDS = {'train': (0, 10000), 'heldout': (10000, 15000)}
PUSHT_IDS = {'train': (0, 12685), 'heldout': (12685, 17685)}
PUSHT_SOURCE = config.HOME / 'datasets' / 'pusht_expert_train.h5'


def write_lance(out, episodes):
    q = queue.Queue(maxsize=25)

    def produce():
        try:
            for ep in episodes:
                q.put(ep)
        except BaseException as ex:
            q.put(ex)
        q.put(None)

    def consume():
        while (item := q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item

    th = threading.Thread(target=produce, daemon=True)
    th.start()
    with LanceWriter(out, mode='error') as w:
        w.write_episodes(consume())
    th.join()


def collect_world(task, split, out):
    env_id, steps, hazard, runs = WORLD[task]
    episodes, seed = runs[split]
    world = swm.World(env_id, num_envs=10, image_shape=(224, 224), max_episode_steps=steps, **hazard)
    if task == 'tworoom_lockeddoor':
        policy = LockedDoorExpert(action_noise=1.0, action_repeat_prob=0.05, p_switch=0.5, seed=seed,
                                  p_stubborn=1.0, stub_min=50, stub_max=80)
    else:
        policy = ExpertPolicy(action_noise=2.0, action_repeat_prob=0.05)
    world.set_policy(policy)
    world.collect(out, episodes=episodes, seed=np.random.default_rng(seed).integers(0, 1_000_000).item())


def replay(cls, src, off, ln, ids):
    env = cls(fall_prob=0.5)
    for e in ids:
        o, n = int(off[e]), int(ln[e])
        s = src['state'][o:o + n].astype(np.float64)
        a = src['action'][o:o + n]
        env.reset(seed=int(e), options={'state': s[0], 'goal_state': s[-1]})
        obs = env._get_obs()
        pix, st, fl = [], [], []
        for t in range(n):
            pix.append(env.render())
            st.append(obs)
            fl.append(env.fallen)
            if t < n - 1:
                obs = env.step(a[t])[0]['state']
        st = np.asarray(st, np.float32)
        yield {'pixels': pix, 'action': list(np.asarray(a, np.float32)), 'state': list(st),
               'proprio': list(np.concatenate([st[:, :2], st[:, -2:]], 1)),
               'fallen': list(np.asarray(fl, np.float32)[:, None])}


def collect_replay(task, split, out):
    with h5py.File(PUSHT_SOURCE, 'r') as src:
        off, ln = src['ep_offset'][:], src['ep_len'][:]
        perm = np.random.default_rng(0).permutation(len(ln))
        a, b = PUSHT_IDS[split]
        write_lance(out, replay(REPLAY[task], src, off, ln, perm[a:b]))


def reacher(cls, ids):
    env = cls(fall_prob=0.5, draw_patch=True, seed=0)
    for e in ids:
        rng = np.random.default_rng([int(e), 1])
        obs = env.reset(seed=int(e))[0]
        ph = env.env.physics
        rec = {k: [] for k in ('pixels', 'action', 'observation', 'qpos', 'qvel', 'finger_pos', 'fallen')}
        for t in range(201):
            rec['pixels'].append(env.render().copy())
            rec['observation'].append(np.asarray(obs, np.float32))
            rec['qpos'].append(ph.data.qpos.astype(np.float64).copy())
            rec['qvel'].append(ph.data.qvel.astype(np.float64).copy())
            rec['finger_pos'].append(env.finger_xy().astype(np.float32))
            rec['fallen'].append(np.array([float(env.fallen)], np.float32))
            if t == 200:
                rec['action'].append(np.full(2, np.nan, np.float32))
                break
            action = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            rec['action'].append(action)
            obs = env.step(action)[0]
        yield rec


def cube(cls, ids):
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

    env = cls(fall_prob=0.5, env_type='single', ob_type='states', multiview=False, width=224, height=224,
              visualize_info=False, terminate_at_goal=False, mode='data_collection')
    oracle = CubeMarkovOracle(env=env, min_norm=0.4)
    for e in ids:
        np.random.seed(int(e))
        rng = np.random.default_rng(int(e))
        ob, info = env.reset(seed=int(e))
        xi = rng.uniform(0, 0.1)
        oracle.reset(None, info)
        rec = {k: [] for k in ('pixels', 'action', 'observation', 'qpos', 'qvel', 'cube_pos', 'fallen')}
        for t in range(100):
            rec['pixels'].append(env.render().copy())
            rec['observation'].append(np.asarray(ob, np.float32))
            rec['qpos'].append(info['qpos'].astype(np.float64))
            rec['qvel'].append(info['qvel'].astype(np.float64))
            rec['cube_pos'].append(env.cube_pos().astype(np.float32))
            rec['fallen'].append(np.array([float(env.fallen)], np.float32))
            if t == 99:
                rec['action'].append(np.full(5, np.nan, np.float32))
                break
            action = np.array(oracle.select_action(None, info))
            action = np.clip(action + rng.normal(0, [xi, xi, xi, xi * 3, xi * 10], action.shape), -1, 1)
            if oracle.done:
                oracle.reset(*env.set_new_target(p_stack=0.0))
            rec['action'].append(action.astype(np.float32))
            ob, _, _, _, info = env.step(action)
        yield rec


STATES = {
    'reacher_hazard': (reacher, ReacherHazard),
    'reacher_thin': (reacher, ReacherHazardThin),
    'cube_drop': (cube, CubeDropEnv),
}


def collect_states(task, split, out):
    run, cls = STATES[task]
    write_lance(out, run(cls, np.arange(*IDS[split])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    p.add_argument('--split', required=True, choices=('train', 'heldout'))
    args = p.parse_args()
    root = config.HOME if args.split == 'train' else config.HELDOUT
    out = root / 'datasets' / config.TASKS[args.task]['dataset']
    if out.exists():
        raise SystemExit(f'{out} exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    collect = collect_world if args.task in WORLD else collect_replay if args.task in REPLAY else collect_states
    collect(args.task, args.split, out)
    print(f'{args.task} {args.split} -> {out}')


if __name__ == '__main__':
    main()
