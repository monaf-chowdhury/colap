import argparse
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torch import nn

import stable_worldmodel as swm

from colap import config
from colap.embeddings import load_embeddings
from colap.gcrl import HIST, Actor, mlp

STEPS, BATCH, LR, HIDDEN = 1_000_000, 1024, 3e-4, 512
DISCOUNT, EXPECTILE, EMA, GOAL_GAMMA, AWR_CLIP = 0.99, 0.9, 0.995, 0.99, 100.0
AWR_ALPHA = {'gcivl': 3.0, 'gciql': 10.0}
VALUE_GOALS = (0.3, 0.5, 0.0, 0.2)
ACTOR_GOALS = {'gcbc': (0.0, 0.0, 1.0, 0.0), 'gcivl': (0.5, 0.0, 0.5, 0.0),
               'gciql': (0.5, 0.0, 0.5, 0.0)}
FUTURE_GOALS = (0.0, 0.0, 1.0, 0.0)
DEV = 'cuda'


def build_pack(task, path):
    z, ep = load_embeddings(task)
    data = swm.data.load_dataset(config.TASKS[task]['dataset'], keys_to_cache=['action'])
    col = np.asarray(data.get_col_data('action'), np.float64)
    assert len(col) == len(ep) == len(z)
    bad = np.isnan(col).any(1)
    scaler = preprocessing.StandardScaler().fit(col[~bad])
    act = scaler.transform(np.nan_to_num(col)).astype(np.float32)
    act[bad] = np.nan
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    torch.save({'z': z.half(), 'ep': np.asarray(ep, np.int32), 'act': act}, tmp)
    tmp.replace(path)


class Data:
    def __init__(self, pack, seed):
        z = pack['z'].float()
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-6
        self.z = ((z - self.mu) / self.sd).to(DEV)
        self.zraw = pack['z'].to(DEV)
        ep = np.asarray(pack['ep'], np.int64)
        act = np.asarray(pack['act'], np.float32)
        self.n = n = len(ep)
        start = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1]
        lens = np.diff(np.r_[start, n])
        self.first = torch.as_tensor(np.repeat(start, lens), device=DEV)
        self.last = torch.as_tensor(np.repeat(start + lens - 1, lens), device=DEV)
        val_ep = np.random.default_rng(seed).random(ep.max() + 1) < 0.1
        i = np.arange(n - 1)
        ok = (ep[i] == ep[i + 1]) & ~np.isnan(act[i]).any(1)
        self.train = torch.as_tensor(i[ok & ~val_ep[ep[i]]], device=DEV)
        self.val = torch.as_tensor(i[ok & val_ep[ep[i]]], device=DEV)
        self.act = torch.as_tensor(np.nan_to_num(act), device=DEV)
        self.gen = torch.Generator(device=DEV).manual_seed(seed)

    def state(self, i):
        idx = torch.stack([torch.maximum(i - k, self.first[i])
                           for k in range(HIST - 1, -1, -1)], 1)
        return self.z[idx].flatten(1)

    def goals(self, i, probs):
        b = len(i)
        u = torch.rand(b, device=DEV, generator=self.gen)
        c = torch.as_tensor(np.cumsum(probs), device=DEV)
        kind = (u[:, None] >= c[None, :-1]).sum(1)
        g = torch.randint(0, self.n, (b,), device=DEV, generator=self.gen)
        geo = torch.distributions.Geometric(
            torch.tensor(1 - GOAL_GAMMA, device=DEV)).sample((b,))
        g = torch.where(kind == 1, torch.minimum(i + 1 + geo.long(), self.last[i]), g)
        span = (self.last[i] - i).clamp(min=1)
        uni = i + 1 + (torch.rand(b, device=DEV, generator=self.gen)
                       * span).long().clamp(max=span - 1)
        g = torch.where(kind == 2, torch.minimum(uni, self.last[i]), g)
        return torch.where(kind == 3, i, g)

    def batch(self, pool, size, probs):
        i = pool[torch.randint(len(pool), (size,), device=DEV, generator=self.gen)]
        g = self.goals(i, probs)
        same = (self.zraw[g] == self.zraw[i]).all(-1)
        return {'s': self.state(i), 's2': self.state(i + 1), 'a': self.act[i],
                'g': self.z[g], 'r': -(~same).float(), 'm': (~same).float()}


class Value(nn.Module):
    def __init__(self, dim, hidden, adim=0):
        super().__init__()
        self.net = mlp(HIST * dim + dim + adim, 1, hidden)

    def forward(self, s, g, a=None):
        return self.net(torch.cat([s, g] if a is None else [s, g, a], -1)).squeeze(-1)


def expectile_loss(pred, target):
    d = target - pred
    return (torch.abs(EXPECTILE - (d < 0).float()) * d ** 2).mean()


def ema_update(target, online):
    with torch.no_grad():
        for t, o in zip(target.parameters(), online.parameters()):
            t.mul_(EMA).add_(o, alpha=1 - EMA)


def logged(step):
    return step == 1 or step % (STEPS // 10) == 0


def train_value(D, algo, dim, adim):
    value = Value(dim, HIDDEN).to(DEV)
    value_t = copy.deepcopy(value).requires_grad_(False)
    params = list(value.parameters())
    if algo == 'gciql':
        critic = Value(dim, HIDDEN, adim).to(DEV)
        critic_t = copy.deepcopy(critic).requires_grad_(False)
        params += list(critic.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    for step in range(1, STEPS + 1):
        b = D.batch(D.train, BATCH, VALUE_GOALS)
        with torch.no_grad():
            target = b['r'] + DISCOUNT * b['m'] * value_t(b['s2'], b['g'])
        if algo == 'gcivl':
            loss = expectile_loss(value(b['s'], b['g']), target)
        else:
            with torch.no_grad():
                q_t = critic_t(b['s'], b['g'], b['a'])
            loss = (expectile_loss(value(b['s'], b['g']), q_t)
                    + F.mse_loss(critic(b['s'], b['g'], b['a']), target))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema_update(value_t, value)
        if algo == 'gciql':
            ema_update(critic_t, critic)
        if logged(step):
            with torch.no_grad():
                vb = D.batch(D.val, 4096, FUTURE_GOALS)
                v = value(vb['s'], vb['g']).mean().item()
            print(f'{algo} value {step}: loss {loss.item():.4f}, held-out V {v:.2f}',
                  flush=True)
    return value.eval().requires_grad_(False)


def train_actor(D, algo, dim, adim, value):
    actor = Actor(dim, adim, HIDDEN).to(DEV)
    opt = torch.optim.Adam(actor.parameters(), lr=LR)
    for step in range(1, STEPS + 1):
        b = D.batch(D.train, BATCH, ACTOR_GOALS[algo])
        nll = actor.nll(b['s'], b['g'], b['a'])
        if value is None:
            loss = nll.mean()
        else:
            with torch.no_grad():
                adv = value(b['s2'], b['g']) - value(b['s'], b['g'])
                w = torch.exp(adv * AWR_ALPHA[algo]).clamp(max=AWR_CLIP)
            loss = (w * nll).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if logged(step):
            with torch.no_grad():
                vb = D.batch(D.val, 4096, FUTURE_GOALS)
                mse = F.mse_loss(actor(vb['s'], vb['g']), vb['a']).item()
            print(f'{algo} actor {step}: loss {loss.item():.4f}, held-out action MSE '
                  f'{mse:.3f}', flush=True)
    return actor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=sorted(config.TASKS))
    p.add_argument('--algo', required=True, choices=('gcbc', 'gcivl', 'gciql'))
    p.add_argument('--seed', required=True, type=int)
    args = p.parse_args()
    path = config.component_path(args.task, 'gcrl_pack')
    if not path.exists():
        build_pack(args.task, path)
    torch.manual_seed(args.seed)
    D = Data(torch.load(path, map_location='cpu', weights_only=False), args.seed)
    dim, adim = D.z.shape[1], D.act.shape[1]
    value = None if args.algo == 'gcbc' else train_value(D, args.algo, dim, adim)
    actor = train_actor(D, args.algo, dim, adim, value)
    torch.save({'actor': actor.state_dict(), 'dim': dim, 'adim': adim, 'hidden': HIDDEN,
                'z_mean': D.mu, 'z_std': D.sd},
               config.component_path(args.task, f'{args.algo}_seed{args.seed}'))


if __name__ == '__main__':
    main()
