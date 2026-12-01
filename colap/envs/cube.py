import gymnasium as gym
import mujoco
import numpy as np
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv


class CubeDropEnv(CubeEnv):
    HOLE = (0.385, -0.04, 0.465, 0.04)
    HOLE_RGBA = (0.02, 0.02, 0.02, 1.0)
    CROSSING_STEPS = 4
    CLEAR = 0.02
    FALLEN_Z = 0.0
    FALLEN_SHADE = 0.5

    def __init__(self, fall_prob=0.5, hole=None, **kwargs):
        kwargs.setdefault('env_type', 'single')
        if kwargs['env_type'] != 'single':
            raise ValueError('Cube-Drop has one cube (env_type single)')
        if not 0.0 <= fall_prob <= 1.0:
            raise ValueError(f'fall_prob must be in [0, 1], got {fall_prob}')
        self.fall_prob = float(fall_prob)
        self.hazard = 1.0 - (1.0 - self.fall_prob) ** (1.0 / self.CROSSING_STEPS)
        self.hole = tuple(float(v) for v in (hole or self.HOLE))
        self.fallen = False
        self._in_step = False
        self._initializing = False
        self._goal_img = None
        self._fall_rng = np.random.default_rng(0)
        super().__init__(**kwargs)

    def over_hole(self, xy, clear=0.0):
        x0, y0, x1, y1 = self.hole
        x, y = float(xy[0]), float(xy[1])
        return (x0 - clear <= x < x1 + clear) and (y0 - clear <= y < y1 + clear)

    def cube_pos(self):
        return self._data.joint('object_joint_0').qpos[:3].copy()

    def add_objects(self, arena_mjcf):
        super().add_objects(arena_mjcf)
        x0, y0, x1, y1 = self.hole
        arena_mjcf.worldbody.add(
            'geom', name='hole', type='box',
            size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.0005],
            pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0005],
            rgba=list(self.HOLE_RGBA), contype=0, conaffinity=0, group=1)

    def post_compilation_objects(self):
        super().post_compilation_objects()
        gids = self._cube_geom_ids_list[0]
        self._cube_contype = self._model.geom_contype[gids].copy()
        self._cube_conaffinity = self._model.geom_conaffinity[gids].copy()
        self._cube_body_id = self._model.body('object_0').id

    def reset(self, seed=None, options=None, *args, **kwargs):
        options = dict(options or {})
        goal_state = options.pop('goal_state', None)
        if seed is not None:
            gym.Env.reset(self, seed=seed)
        self.fallen = False
        self._in_step = False
        self._goal_img = None
        ob, info = super().reset(seed=seed, options=options, *args, **kwargs)
        self._fall_rng = np.random.default_rng(
            int(self.np_random.integers(2 ** 62)))
        if goal_state is not None:
            nq = self._model.nq
            start = self._data.qpos.copy(), self._data.qvel.copy()
            g = np.asarray(goal_state, dtype=np.float64)
            self.set_state(g[:nq], g[nq:])
            self._goal_img = self.render().copy()
            goal_cube = self._data.joint('object_joint_0').qpos.copy()
            self.set_state(*start)
            self.set_target_pos(0, goal_cube[:3], goal_cube[3:7])
            self.pre_step()
            self.post_step()
            ob = self.compute_observation()
            info = self.get_reset_info()
        return ob, info

    def initialize_episode(self):
        self._restore_cube()
        if self._mode == 'data_collection':
            cube = self.variation_space['cube']
            for key, (lo, hi) in (
                    ('start_position', self._object_sampling_bounds),
                    ('goal_position', self._target_sampling_bounds)):
                while True:
                    xy = self.np_random.uniform(lo, hi)
                    if not self.over_hole(xy, self.CLEAR):
                        break
                cube[key].set_value(xy[None].astype(np.float64))
            for key in ('start_yaw', 'goal_yaw'):
                cube[key].set_value(
                    np.array([self.np_random.uniform(0.0, 2 * np.pi)]))
        self._initializing = True
        try:
            super().initialize_episode()
        finally:
            self._initializing = False
        self.fallen = False

    def _restore_cube(self):
        gids = self._cube_geom_ids_list[0]
        self._model.geom_contype[gids] = self._cube_contype
        self._model.geom_conaffinity[gids] = self._cube_conaffinity
        self._model.body_gravcomp[self._cube_body_id] = 0.0

    def step(self, action):
        self._in_step = True
        try:
            return super().step(action)
        finally:
            self._in_step = False

    def post_step(self):
        if (self._in_step and not self._initializing and not self.fallen
                and self.hazard > 0.0 and self.over_hole(self.cube_pos())):
            if self._fall_rng.random() < self.hazard:
                self._fall()
        if self.fallen:
            self._hold()
        super().post_step()
        if self.fallen:
            self._success = False

    def _fall(self):
        self.fallen = True
        x0, y0, x1, y1 = self.hole
        h = float(self.variation_space['cube']['size'].value[0])
        p = self.cube_pos()
        self._fallen_qpos = np.r_[
            np.clip(p[0], x0 + h, x1 - h), np.clip(p[1], y0 + h, y1 - h),
            self.FALLEN_Z,
            self._data.joint('object_joint_0').qpos[3:7]]
        gids = self._cube_geom_ids_list[0]
        self._model.geom_contype[gids] = 0
        self._model.geom_conaffinity[gids] = 0
        self._model.body_gravcomp[self._cube_body_id] = 1.0
        for gid in gids:
            self._model.geom(gid).rgba[:3] *= self.FALLEN_SHADE
        self._hold()
        mujoco.mj_kinematics(self._model, self._data)

    def _hold(self):
        j = self._data.joint('object_joint_0')
        j.qpos[:] = self._fallen_qpos
        j.qvel[:] = 0.0

    def get_reset_info(self):
        info = super().get_reset_info()
        info['fallen'] = np.array(self.fallen)
        if self._goal_img is not None:
            info['goal'] = self._goal_img
        return info

    def get_step_info(self):
        info = super().get_step_info()
        info['fallen'] = np.array(self.fallen)
        if self._goal_img is not None:
            info['goal'] = self._goal_img
        return info
