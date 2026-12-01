from collections import deque

import numpy as np
import torch
from torch import nn

import stable_worldmodel as swm

from colap import config
from colap.tasks import img_transform

HIST = 3
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(i, o, hidden):
    layers = []
    for _ in range(3):
        layers += [nn.Linear(i, hidden), nn.LayerNorm(hidden), nn.GELU()]
        i = hidden
    return nn.Sequential(*layers, nn.Linear(i, o))


class Actor(nn.Module):
    def __init__(self, dim, adim, hidden):
        super().__init__()
        self.net = mlp(HIST * dim + dim, adim, hidden)
        self.log_stds = nn.Parameter(torch.zeros(adim))

    def forward(self, s, g):
        return self.net(torch.cat([s, g], -1))

    def nll(self, s, g, a):
        ls = self.log_stds.clamp(LOG_STD_MIN, LOG_STD_MAX)
        return (ls + 0.5 * (a - self(s, g)) ** 2 / torch.exp(2 * ls)).sum(-1)


class GCRLPolicy(swm.policy.BasePolicy):
    def __init__(self, model, actor, mu, sd, process):
        super().__init__()
        self.model, self.actor, self.mu, self.sd = model, actor, mu, sd
        self.process = process
        self.transform = {'pixels': img_transform(), 'goal': img_transform()}
        self.frames = None

    def set_env(self, env):
        self.env = env
        self.frames = [deque(maxlen=HIST) for _ in range(getattr(env, 'num_envs', 1))]

    def encode(self, px):
        z = self.model.encode({'pixels': px[:, None].cuda()})['emb'][:, 0]
        return (z.float() - self.mu) / self.sd

    @torch.no_grad()
    def get_action(self, info_dict, **kwargs):
        n = self.env.num_envs
        flush = info_dict.pop('_needs_flush', None)
        if flush is not None:
            for i in range(n):
                if flush[i]:
                    self.frames[i].clear()
        info = self._prepare_info(info_dict)
        terminated = info.get('terminated')
        dead = (np.asarray(terminated, dtype=bool).reshape(n)
                if terminated is not None else np.zeros(n, dtype=bool))
        px, gx = info['pixels'], info['goal']
        if px.ndim == 5:
            px, gx = px[:, -1], gx[:, -1]
        z, zg = self.encode(px), self.encode(gx)
        states = []
        for i in range(n):
            self.frames[i].append(z[i])
            fr = list(self.frames[i])
            states.append(torch.cat([fr[0]] * (HIST - len(fr)) + fr))
        a = self.actor(torch.stack(states), zg).cpu().numpy()
        a[dead] = np.nan
        a = a.reshape(*self.env.action_space.shape)
        return self.process['action'].inverse_transform(a)


def make_policy(task, algo, seed, model, process):
    ck = torch.load(config.component_path(task, f'{algo}_seed{seed}'),
                    map_location='cpu', weights_only=False)
    actor = Actor(ck['dim'], ck['adim'], ck['hidden'])
    actor.load_state_dict(ck['actor'])
    actor = actor.cuda().eval().requires_grad_(False)
    return GCRLPolicy(model, actor, ck['z_mean'].cuda(), ck['z_std'].cuda(), process)
