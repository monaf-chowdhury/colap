import cv2
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from stable_worldmodel.envs.pusht.env import PushT
from stable_worldmodel.envs.utils import DrawOptions


class _HazardPushT(PushT):
    PATCH_COLOR = (173, 216, 230)
    FALLEN_COLOR = (0, 0, 0)

    def __init__(self, fall_prob=0.5, patch=None, draw_patch=True,
                 crossing_steps=None, **kwargs):
        super().__init__(**kwargs)
        if not 0.0 <= fall_prob <= 1.0:
            raise ValueError(f'fall_prob must be in [0, 1], got {fall_prob}')
        self.fall_prob = float(fall_prob)
        self.crossing_steps = int(crossing_steps or self.CROSSING_STEPS)
        self.hazard = 1.0 - (1.0 - self.fall_prob) ** (1.0 / self.crossing_steps)
        self.patch = tuple(float(v) for v in (patch or self.PATCH))
        self.draw_patch = bool(draw_patch)
        self.fallen = False

    def on_patch(self, pos_xy):
        x, y = float(pos_xy[0]), float(pos_xy[1])
        x0, y0, x1, y1 = self.patch
        return x0 <= x < x1 and y0 <= y < y1

    def reset(self, seed=None, options=None):
        self.fallen = False
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if (not self.fallen and self.hazard > 0.0
                and self.on_patch(self._hazard_xy())):
            if self.np_random.random() < self.hazard:
                self._fall()
        if self.fallen:
            terminated = False
        info['fallen'] = np.array(self.fallen)
        return obs, reward, terminated, truncated, info

    def eval_state(self, goal_state, cur_state):
        success, dist = super().eval_state(goal_state, cur_state)
        return success and not self.fallen, dist

    def _get_info(self):
        info = super()._get_info()
        info['fallen'] = np.array(self.fallen)
        return info

    def _render_frame(self, mode):
        if self.window is None and mode == 'human':
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and mode == 'human':
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill(self.variation_space['background']['color'].value)
        if self.draw_patch:
            x0, y0, x1, y1 = self.patch
            pygame.draw.rect(
                canvas, self.PATCH_COLOR, pygame.Rect(x0, y0, x1 - x0, y1 - y0)
            )
        self.screen = canvas
        draw_options = DrawOptions(canvas)

        if (
            bool(self.variation_space['rendering']['render_goal'].value)
            and self.with_target
        ):
            goal_body = self._get_goal_pose_body(self.goal_pose)
            for shape in self.block.shapes:
                if isinstance(shape, pymunk.Circle):
                    center_pg = pymunk.pygame_util.to_pygame(
                        goal_body.local_to_world(shape.offset),
                        draw_options.surface,
                    )
                    pygame.draw.circle(
                        canvas,
                        self.variation_space['goal']['color'].value,
                        (int(center_pg[0]), int(center_pg[1])),
                        int(shape.radius),
                    )
                else:
                    goal_points = [
                        pymunk.pygame_util.to_pygame(
                            goal_body.local_to_world(v), draw_options.surface
                        )
                        for v in shape.get_vertices()
                    ]
                    goal_points += [goal_points[0]]
                    pygame.draw.polygon(
                        canvas,
                        self.variation_space['goal']['color'].value,
                        goal_points,
                    )

        for name in ('agent', 'block'):
            if self.fallen and name == self._FALLING_BODY:
                color = list(self.FALLEN_COLOR)
            else:
                color = self.variation_space[name]['color'].value.tolist()
            self._set_body_color(getattr(self, name), color)
        self.space.debug_draw(draw_options)

        if mode == 'human':
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

        img = np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
        )
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action and self.latest_action is not None:
            action = np.array(self.latest_action)
            coord = (action / 512 * 96).astype(np.int32)
            cv2.drawMarker(
                img,
                coord,
                color=(255, 0, 0),
                markerType=cv2.MARKER_CROSS,
                markerSize=int(8 / 96 * self.render_size),
                thickness=int(1 / 96 * self.render_size),
            )
        return img


class PushTPit(_HazardPushT):
    PATCH = (272.0, 336.0, 336.0, 400.0)
    CROSSING_STEPS = 7
    _FALLING_BODY = 'block'

    def __init__(self, fall_prob=0.5, patch=None, **kwargs):
        super().__init__(fall_prob, patch, True, None, **kwargs)

    def block_center_of_mass(self):
        p = self.block.local_to_world(self.block.center_of_gravity)
        return float(p.x), float(p.y)

    def _hazard_xy(self):
        return self.block_center_of_mass()

    def _fall(self):
        self.fallen = True
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        for s in self.block.shapes:
            s.filter = pymunk.ShapeFilter(categories=0, mask=0)
        self.block.body_type = pymunk.Body.STATIC
        self.space.reindex_shapes_for_body(self.block)


class PushTPusherPit(_HazardPushT):
    PATCH = (320.0, 256.0, 368.0, 304.0)
    CROSSING_STEPS = 4
    _FALLING_BODY = 'agent'

    def pusher_xy(self):
        p = self.agent.position
        return float(p.x), float(p.y)

    def _hazard_xy(self):
        return self.pusher_xy()

    def step(self, action):
        if self.fallen:
            self.agent.velocity = (0.0, 0.0)
            action = (
                np.zeros(2) if self.relative
                else np.array(self.agent.position, dtype=np.float64)
            )
        return super().step(action)

    def _fall(self):
        self.fallen = True
        self.agent.velocity = (0.0, 0.0)
        for s in self.agent.shapes:
            s.filter = pymunk.ShapeFilter(categories=0, mask=0)
        self.space.reindex_shapes_for_body(self.agent)
