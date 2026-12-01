import numpy as np
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper


class ReacherHazard(ReacherDMControlWrapper):
    PATCH = (0.18, 0.25, -0.05, 0.05)
    PATCH_RGBA = (0.68, 0.85, 0.90, 1.0)
    FALLEN_RGBA = (0.08, 0.08, 0.08, 1.0)
    CROSSING_STEPS = 8

    def __init__(self, fall_prob=0.5, draw_patch=True, patch=None,
                 crossing_steps=None, task='qpos_match', seed=None,
                 environment_kwargs=None, render_mode=None):
        if not 0.0 <= fall_prob <= 1.0:
            raise ValueError(f'fall_prob must be in [0, 1], got {fall_prob}')
        self.fall_prob = float(fall_prob)
        self.crossing_steps = int(crossing_steps or self.CROSSING_STEPS)
        self.hazard = 1.0 - (1.0 - self.fall_prob) ** (1.0 / self.crossing_steps)
        self.patch = tuple(float(v) for v in (patch or self.PATCH))
        self.draw_patch = bool(draw_patch)
        self.fallen = False
        self._frozen = None
        self._goal = None
        self._goal_state = None
        self._self_rgba = None
        self._fall_rng = np.random.default_rng(seed)
        super().__init__(task=task, seed=seed,
                         environment_kwargs=environment_kwargs,
                         render_mode=render_mode)

    def finger_xy(self):
        return self.env.physics.named.data.geom_xpos['finger', :2].copy()

    def on_patch(self, xy):
        x0, x1, y0, y1 = self.patch
        return bool(x0 <= xy[0] < x1 and y0 <= xy[1] < y1)

    def modify_mjcf_model(self, mjcf_model):
        mjcf_model = super().modify_mjcf_model(mjcf_model)
        if self.draw_patch and mjcf_model.find('geom', 'hazard_patch') is None:
            x0, x1, y0, y1 = self.patch
            mjcf_model.worldbody.add(
                'geom', name='hazard_patch', type='box',
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0005],
                size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.0005],
                rgba=list(self.PATCH_RGBA), contype=0, conaffinity=0)
            self.mark_dirty()
        return mjcf_model

    def _self_mat(self):
        return self.env.physics.model.name2id('self', 'material')

    def reset(self, seed=None, options=None):
        if self._self_rgba is not None:
            self.env.physics.model.mat_rgba[self._self_mat()] = self._self_rgba
        self.fallen = False
        self._frozen = None
        self._goal = None
        self._goal_state = None
        if seed is not None:
            self._fall_rng = np.random.default_rng(seed)
        options = dict(options or {})
        goal_state = options.pop('goal_state', None)
        obs, info = super().reset(seed=seed, options=options)
        ph = self.env.physics
        self._self_rgba = ph.model.mat_rgba[self._self_mat()].copy()
        if goal_state is not None:
            nq = ph.model.nq
            goal_state = np.asarray(goal_state, dtype=np.float64)
            q0, v0 = ph.data.qpos.copy(), ph.data.qvel.copy()
            self.set_state(goal_state[:nq], goal_state[nq:])
            self._goal = self.render()
            self._goal_state = goal_state.copy()
            self.set_state(q0, v0)
            if self._task_name == 'qpos_match':
                self.env.task.target_qpos = goal_state[:nq].copy()
            obs = self._obs_to_array(self.env.task.get_observation(ph))
        return obs, self.info

    def step(self, action):
        if self.fallen:
            action = np.zeros_like(np.asarray(action))
        obs, reward, terminated, truncated, info = super().step(action)
        ph = self.env.physics
        if self.fallen:
            ph.data.qpos[:] = self._frozen
            ph.data.qvel[:] = 0.0
            ph.forward()
        elif self.hazard > 0.0 and self.on_patch(self.finger_xy()):
            if self._fall_rng.random() < self.hazard:
                self._fall()
        if self.fallen:
            terminated = False
        return obs, reward, terminated, truncated, self.info

    def _fall(self):
        ph = self.env.physics
        self.fallen = True
        self._frozen = ph.data.qpos.copy()
        ph.data.qvel[:] = 0.0
        ph.forward()
        ph.model.mat_rgba[self._self_mat()] = np.asarray(
            self.FALLEN_RGBA, dtype=ph.model.mat_rgba.dtype)

    @property
    def info(self):
        info = super().info
        info['fallen'] = np.array(self.fallen)
        info['on_patch'] = np.array(self.on_patch(self.finger_xy()))
        if self._goal is not None:
            info['goal'] = self._goal
            info['goal_state'] = self._goal_state
        return info


class ReacherHazardThin(ReacherHazard):
    PATCH = (0.21, 0.25, -0.05, 0.05)
