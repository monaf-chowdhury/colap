import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv
from stable_worldmodel.policy import BasePolicy

_ANG = np.arange(8) * (np.pi / 4)
DIRS = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1).astype(np.float32)
DOOR_OFFSET = 20.0
REACH_TOL = 6.0


def _door_init(kwargs, positions, sizes):
    init = {
        'door.number': 2,
        'door.position': np.array(positions),
        'door.size': np.array(sizes),
    }
    init.update(kwargs.pop('init_value', None) or {})
    return init


def _paint(img, mask, rgb):
    img[0, mask] = int(rgb[0])
    img[1, mask] = int(rgb[1])
    img[2, mask] = int(rgb[2])


def _in_rect(pos_xy, xs, ys):
    x, y = float(pos_xy[0]), float(pos_xy[1])
    return xs[0] <= x < xs[1] and ys[0] <= y < ys[1]


class _OverlayTwoRoom(TwoRoomEnv):
    def _agent_color(self):
        return self.variation_space['agent']['color'].value

    def _render_frame(self, agent_pos):
        H = W = self.IMG_SIZE
        bg = self.variation_space['background']['color'].value
        img = torch.empty((3, H, W), dtype=torch.uint8)
        img[0].fill_(int(bg[0]))
        img[1].fill_(int(bg[1]))
        img[2].fill_(int(bg[2]))

        wall_mask, door_mask = self._wall_and_door_masks()
        door_color = self.variation_space['door']['color'].value
        if door_mask.any():
            _paint(img, door_mask, door_color)
        wall_color = self.variation_space['wall']['color'].value
        if wall_mask.any():
            _paint(img, wall_mask, wall_color)
        self._draw_overlay(img, wall_mask)

        if (
            bool(self.variation_space['rendering']['render_target'].value)
            or self.render_target_flag
        ):
            tgt_color = self.variation_space['target']['color'].value
            tgt_r = float(self.variation_space['target']['radius'].value.item())
            tgt_dot = self._gaussian_dot(self.target_position, tgt_r)
            img = self._alpha_blend(img, tgt_dot, tgt_color)

        agent_color = self._agent_color()
        agent_r = float(self.variation_space['agent']['radius'].value.item())
        agent_dot = self._gaussian_dot(agent_pos, agent_r)
        return self._alpha_blend(img, agent_dot, agent_color)


class _HazardTwoRoom(_OverlayTwoRoom):
    FALLEN_COLOR = np.array([0, 0, 0], dtype=np.uint8)
    CROSSING_STEPS = 8

    def __init__(self, fall_prob, crossing_steps, **kwargs):
        super().__init__(**kwargs)
        if not 0.0 <= fall_prob <= 1.0:
            raise ValueError(f'fall_prob must be in [0, 1], got {fall_prob}')
        self.fall_prob = float(fall_prob)
        self.crossing_steps = int(crossing_steps or self.CROSSING_STEPS)
        self.hazard = 1.0 - (1.0 - self.fall_prob) ** (1.0 / self.crossing_steps)
        self.fallen = False

    def _rect_mask(self, xs, ys):
        return (
            (self.grid_x >= xs[0])
            & (self.grid_x < xs[1])
            & (self.grid_y >= ys[0])
            & (self.grid_y < ys[1])
        )

    def reset(self, seed=None, options=None):
        self.fallen = False
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.fallen:
            obs = self._get_obs()
            info = self._get_info()
            info['distance_to_target'] = float(
                torch.norm(self.agent_position - self.target_position)
            )
            return obs, 0.0, False, False, info

        obs, reward, terminated, truncated, info = super().step(action)
        if self.hazard > 0.0 and self._on_hazard(self.agent_position):
            if self.np_random.random() < self.hazard:
                self.fallen = True
                terminated = False
        info['fallen'] = np.array(self.fallen)
        return obs, reward, terminated, truncated, info

    def _get_info(self):
        info = super()._get_info()
        info['fallen'] = np.array(self.fallen)
        return info

    def _agent_color(self):
        return self.FALLEN_COLOR if self.fallen else super()._agent_color()


class TwoRoomTrapEnv(_HazardTwoRoom):
    ICE_X = (40, 80)
    ICE_Y = (100, 140)
    ICE_COLOR = (173, 216, 230)

    def __init__(self, fall_prob=0.5, **kwargs):
        super().__init__(fall_prob, None, **kwargs)
        self.ice_mask = self._rect_mask(self.ICE_X, self.ICE_Y)

    def on_ice(self, pos_xy):
        return _in_rect(pos_xy, self.ICE_X, self.ICE_Y)

    def _on_hazard(self, pos_xy):
        return self.on_ice(pos_xy)

    def _draw_overlay(self, img, wall_mask):
        _paint(img, self.ice_mask, self.ICE_COLOR)


class TwoRoomBridgeEnv(_HazardTwoRoom):
    DOOR_Y = (98, 134)
    DOOR_HALF = 14
    PATCH_X = (92, 132)
    PATCH_Y = (82, 114)
    PATCH_COLOR = (173, 216, 230)

    def __init__(self, fall_prob=0.5, draw_patch=True, crossing_steps=None,
                 **kwargs):
        init = _door_init(kwargs, [*self.DOOR_Y, 49], [self.DOOR_HALF] * 3)
        super().__init__(fall_prob, crossing_steps, init_value=init, **kwargs)
        self.draw_patch = bool(draw_patch)
        self.patch_mask = self._rect_mask(self.PATCH_X, self.PATCH_Y)

    def on_patch(self, pos_xy):
        return _in_rect(pos_xy, self.PATCH_X, self.PATCH_Y)

    def _on_hazard(self, pos_xy):
        return self.on_patch(pos_xy)

    def _draw_overlay(self, img, wall_mask):
        if self.draw_patch:
            _paint(img, self.patch_mask & ~wall_mask, self.PATCH_COLOR)


class TwoRoomSlipEnv(TwoRoomEnv):
    NARROW_Y, NARROW_HALF = 112, 9
    WIDE_Y, WIDE_HALF = 40, 21
    SLIP_PX = 5.0

    def __init__(self, slip_prob=0.3, **kwargs):
        if not 0.0 <= slip_prob <= 1.0:
            raise ValueError(f'slip_prob must be in [0, 1], got {slip_prob}')
        init = _door_init(
            kwargs,
            [self.NARROW_Y, self.WIDE_Y, 49],
            [self.NARROW_HALF, self.WIDE_HALF, 14],
        )
        super().__init__(init_value=init, **kwargs)
        self.slip_prob = float(slip_prob)
        self.pushes = np.float32(self.SLIP_PX) * DIRS

    def step(self, action):
        u, v = self.np_random.random(), self.np_random.random()
        action_t = torch.as_tensor(action, dtype=torch.float32)
        action_t = torch.clamp(action_t, -1.0, 1.0)

        speed = float(self.variation_space['agent']['speed'].value.item())
        pos_next = self.agent_position + action_t * speed
        if u < self.slip_prob:
            pos_next = pos_next + torch.from_numpy(
                self.pushes[min(int(v * 8), 7)].copy()
            )
        self.agent_position = self._apply_collisions(self.agent_position, pos_next)

        dist = float(torch.norm(self.agent_position - self.target_position))
        obs = self._get_obs()
        info = self._get_info()
        info['distance_to_target'] = dist
        info['slipped'] = np.array(u < self.slip_prob)
        return obs, 0.0, dist < 16.0, False, info


class TwoRoomLockedDoorEnv(_OverlayTwoRoom):
    DOOR_Y = (30, 194)
    DOOR_HALF = 14
    SWITCH_XY = (40.0, 112.0)
    SWITCH_R = 12.0
    SWITCH_HALF = 5
    DOOR_R = 20.0
    SWITCH_COLOR = (255, 200, 0)
    LAMP_DY = 14
    LAMP_HALF = 3
    LAMP_UNKNOWN = (128, 128, 128)
    LAMP_LOCKED = (220, 0, 0)
    LAMP_OPEN = (0, 170, 0)

    def __init__(self, **kwargs):
        init = _door_init(kwargs, [*self.DOOR_Y, 49], [self.DOOR_HALF] * 3)
        super().__init__(init_value=init, **kwargs)
        self.locked = 0
        self.revealed = False
        sx, sy = self.SWITCH_XY
        self.switch_mask = self._square_mask(sx, sy, self.SWITCH_HALF)
        self.lamp_masks = [
            self._square_mask(sx, ly, self.LAMP_HALF)
            for ly in (sy - self.LAMP_DY, sy + self.LAMP_DY)
        ]

    def _square_mask(self, cx, cy, h):
        return (
            (self.grid_x >= cx - h)
            & (self.grid_x <= cx + h)
            & (self.grid_y >= cy - h)
            & (self.grid_y <= cy + h)
        )

    def reveal_check(self, pos_xy):
        x, y = float(pos_xy[0]), float(pos_xy[1])
        sx, sy = self.SWITCH_XY
        if (x - sx) ** 2 + (y - sy) ** 2 < self.SWITCH_R ** 2:
            return True
        c = float(self.WALL_CENTER)
        return any(
            (x - c) ** 2 + (y - float(d)) ** 2 < self.DOOR_R ** 2
            for d in self.DOOR_Y
        )

    def goal_variants(self):
        saved = (self.revealed, self.locked)
        out = []
        for revealed, locked in ((False, 0), (True, 0), (True, 1)):
            self.revealed, self.locked = revealed, locked
            img = self._render_frame(agent_pos=self.target_position)
            out.append(img.permute(1, 2, 0).cpu().numpy())
        self.revealed, self.locked = saved
        return out

    def reset(self, seed=None, options=None):
        self.revealed = False
        obs, info = super().reset(seed=seed, options=options)
        self.locked = int(self.np_random.integers(2))
        self.revealed = self.reveal_check(self.agent_position)
        info.update(self._lock_info())
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if not self.revealed and self.reveal_check(self.agent_position):
            self.revealed = True
        info.update(self._lock_info())
        return obs, reward, terminated, truncated, info

    def _lock_info(self):
        return {
            'locked': np.array(self.locked),
            'revealed': np.array(self.revealed),
        }

    def _get_info(self):
        info = super()._get_info()
        info.update(self._lock_info())
        return info

    def _in_any_door_1d(self, coord_1d, margin):
        for i in range(self.num_doors):
            if i == self.locked:
                continue
            c = float(self.door_positions[i])
            s = float(self.door_sizes[i])
            if (c - s - margin) <= coord_1d <= (c + s + margin):
                return True
        return False

    def _draw_overlay(self, img, wall_mask):
        _paint(img, self.switch_mask, self.SWITCH_COLOR)
        for i, mask in enumerate(self.lamp_masks):
            if not self.revealed:
                lamp = self.LAMP_UNKNOWN
            elif i == self.locked:
                lamp = self.LAMP_LOCKED
            else:
                lamp = self.LAMP_OPEN
            _paint(img, mask, lamp)


def _go_before(pos, before, dy):
    return np.linalg.norm(before - pos) > REACH_TOL and abs(pos[1] - dy) > 4.0


class LockedDoorExpert(BasePolicy):
    def __init__(self, action_noise=1.0, action_repeat_prob=0.05, p_switch=0.5,
                 seed=None, p_stubborn=1.0, stub_min=50, stub_max=80,
                 **kwargs):
        super().__init__(**kwargs)
        self.type = 'expert'
        self.action_noise = float(action_noise)
        self.action_repeat_prob = float(action_repeat_prob)
        self.p_switch = float(p_switch)
        self.p_stubborn = float(p_stubborn)
        self.stub_min, self.stub_max = int(stub_min), int(stub_max)
        self.set_seed(seed)

    def set_seed(self, seed):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._goal = {}
        self._mode = {}
        self._last = {}
        self._stub = {}

    def _set_seed(self, seed):
        self.set_seed(seed)

    def waypoint(self, pos, goal, revealed, locked, mode, guess):
        c = float(TwoRoomLockedDoorEnv.WALL_CENTER)
        side = -1.0 if pos[0] < c else 1.0
        if (goal[0] < c) == (pos[0] < c):
            return goal
        if revealed:
            door = 1 - int(locked)
        elif mode == 'switch' and side < 0:
            return np.asarray(TwoRoomLockedDoorEnv.SWITCH_XY, dtype=np.float64)
        else:
            door = guess
        dy = float(TwoRoomLockedDoorEnv.DOOR_Y[door])
        before = np.array([c + side * DOOR_OFFSET, dy])
        if _go_before(pos, before, dy):
            return before
        return np.array([c - side * DOOR_OFFSET, dy])

    def get_action(self, info_dict, **kwargs):
        n = int(np.asarray(info_dict['state']).shape[0])
        actions = np.zeros((n, 2), dtype=np.float32)
        c = float(TwoRoomLockedDoorEnv.WALL_CENTER)
        for i in range(n):
            pos = np.asarray(info_dict['state'][i], np.float64).reshape(-1)[:2]
            goal = np.asarray(
                info_dict['goal_state'][i], np.float64
            ).reshape(-1)[:2]
            revealed = bool(np.asarray(info_dict['revealed'][i]).reshape(-1)[0])
            locked = (
                int(np.asarray(info_dict['locked'][i]).reshape(-1)[0])
                if revealed else None
            )
            if i not in self._goal or not np.allclose(self._goal[i], goal):
                self._goal[i] = goal.copy()
                mode = 'switch' if self.rng.uniform() < self.p_switch else 'guess'
                self._mode[i] = (mode, int(self.rng.integers(2)))
                self._last.pop(i, None)
                self._stub[i] = [0, 0]
                if self.p_stubborn > 0 and self.rng.uniform() < self.p_stubborn:
                    door = (
                        self._mode[i][1] if mode == 'guess'
                        else int(self.rng.integers(2))
                    )
                    k = int(self.rng.integers(self.stub_min, self.stub_max + 1))
                    self._stub[i] = [door, k]
            mode, guess = self._mode[i]
            wp = self.waypoint(pos, goal, revealed, locked, mode, guess)
            door, left = self._stub[i]
            if (left > 0 and revealed and door == locked
                    and (goal[0] < c) != (pos[0] < c)):
                side = -1.0 if pos[0] < c else 1.0
                dy = float(TwoRoomLockedDoorEnv.DOOR_Y[door])
                before = np.array([c + side * DOOR_OFFSET, dy])
                if _go_before(pos, before, dy):
                    wp = before
                else:
                    wp = np.array([c - side * DOOR_OFFSET, dy])
                    self._stub[i][1] = left - 1
            d = wp - pos
            norm = float(np.linalg.norm(d))
            a = d / norm if norm > 1e-8 else np.zeros(2)
            a = a + self.rng.normal(0.0, self.action_noise, 2)
            if i in self._last and self.rng.uniform() < self.action_repeat_prob:
                a = self._last[i]
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
            self._last[i] = a
            actions[i] = a
        return actions
