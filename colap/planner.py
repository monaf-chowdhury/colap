import math

import torch
import torch.nn.functional as F
from torch import nn

from stable_worldmodel.planning.evaluator import flat_goal_encode
from stable_worldmodel.planning.solver.cem import CEMSolver


def kmeans_labels(x, k, iters=6):
    n = x.shape[-2]
    idx = torch.tensor([i * n // k for i in range(k)], device=x.device)
    cen = x[..., idx, :].clone()

    def nearest(c):
        return torch.cdist(x.reshape(-1, n, x.shape[-1]),
                           c.reshape(-1, k, x.shape[-1])).argmin(-1).view(*x.shape[:-1])

    for _ in range(iters):
        oh = F.one_hot(nearest(cen), k).to(x.dtype)
        cnt = oh.sum(-2)
        new = (oh.transpose(-1, -2) @ x) / cnt.clamp_min(1)[..., None]
        cen = torch.where(cnt[..., None] > 0, new, cen)
    return nearest(cen)


def cvar(costs, alpha):
    k = max(1, math.ceil(alpha * costs.size(-1) - 1e-9))
    return costs.topk(k, dim=-1).values.mean(-1)


class PlanCost(nn.Module):
    def __init__(self, model, score='ttg', distance=None, sampler=None, futures=1,
                 dropout=False, alternatives=0, branches=(1, 2), groups=2,
                 alpha=None, seed=0, goal_keys=('goal',)):
        super().__init__()
        assert score in ('ttg', 'latent', 'tempo')
        assert (score == 'latent') == (distance is None)
        self.model, self.sampler, self.distance = model, sampler, distance
        self.score, self.futures, self.dropout = score, int(futures), bool(dropout)
        self.alternatives, self.branches, self.groups = int(alternatives), tuple(branches), int(groups)
        self.alpha, self.seed, self.goal_keys = alpha, int(seed), tuple(goal_keys)
        self.gen = None

    def _continue(self, frames, act_emb, eps, H, t0, T):
        model = self.model
        HS = getattr(model.predictor, 'num_frames', 3)
        frames, new = list(frames), []
        for t in range(t0, T):
            lo = max(0, H + t - HS)
            z = model.predict(torch.stack(frames[lo:], dim=1), act_emb[:, lo:H + t])[:, -1]
            if self.sampler is not None:
                z = self.sampler(z, eps[:, t])
            frames.append(z)
            new.append(z)
        return frames, new

    def get_cost(self, info_dict, action_candidates):
        if not self.dropout:
            return self._cost(info_dict, action_candidates)
        self.model.predictor.train()
        try:
            return self._cost(info_dict, action_candidates)
        finally:
            self.model.predictor.eval()

    @torch.no_grad()
    def _cost(self, info_dict, action_candidates):
        model = self.model
        info = dict(info_dict)
        goal = flat_goal_encode(model, info)[:, -1]

        H = info['pixels'].size(2)
        B, S, Ttot, A = action_candidates.shape
        G, K = self.alternatives, self.futures
        T = Ttot // (1 + G)
        cand = action_candidates.view(B, S, 1 + G, T, A)
        act_past = info.get('action_history')
        if act_past is None:
            act_past = action_candidates.new_zeros(B, S, 0, A)
        P = act_past.size(2)
        emb0 = model.encode({'pixels': info['pixels'][:, 0]})['emb'].detach()
        D = emb0.size(-1)
        N = B * S * K
        emb_init = emb0[:, None, None].expand(B, S, K, H, D).reshape(N, H, D)

        def act_emb(blocks):
            acts = torch.cat([act_past, blocks], dim=2)
            acts = acts[:, :, None].expand(B, S, K, *acts.shape[2:]).reshape(N, *acts.shape[2:])
            return model.action_encoder(acts)

        eps = None
        if self.sampler is not None:
            if self.gen is None or self.gen.device != emb0.device:
                self.gen = torch.Generator(device=emb0.device).manual_seed(self.seed)
            nd = self.sampler.noise_dim
            eps = torch.randn(B, 1, K, T, nd, generator=self.gen, device=emb0.device, dtype=emb0.dtype)
            eps = eps.expand(B, S, K, T, nd).reshape(N, T, nd)

        goals = [goal] + [model.encode({'pixels': info[k][:, 0]})['emb'][:, -1] for k in self.goal_keys[1:]]
        V = len(goals)
        gl = torch.stack(goals, dim=1)[:, None, None, None]

        def block_costs(zs):
            z = torch.stack(zs, dim=1).view(B, S, K, len(zs), 1, D)
            if self.distance is not None:
                zv = z.float().expand(B, S, K, len(zs), V, D)
                return self.distance(zv, gl.float().expand_as(zv)).amin(-1)
            return ((z - gl) ** 2).sum(-1).amin(-1)

        def total(c):
            if self.score == 'ttg':
                return c.clamp(max=1.0).sum(-1) + c[..., -1]
            return c[..., -1]

        root_act = act_emb(cand[:, :, 0])
        frames, z_root = self._continue(emb_init.unbind(1), root_act, eps, H, 0, T)
        c_root = block_costs(z_root)
        if self.alpha is not None:
            return cvar(total(c_root), self.alpha)
        best = total(c_root).mean(-1)
        if G == 0:
            return best

        alt_act = [act_emb(cand[:, :, m]) for m in range(1, 1 + G)]
        for b in self.branches:
            if not 0 < b < T:
                continue
            z_b = z_root[b - 1].view(B, S, K, D).float()
            keys = kmeans_labels(z_b, self.groups)
            opts = [total(c_root)]
            for a_act in alt_act:
                spliced = torch.cat([root_act[:, :P + b], a_act[:, P + b:]], 1)
                _, z_a = self._continue(frames[:H + b], spliced, eps, H, b, T)
                opts.append(total(torch.cat([c_root[..., :b], block_costs(z_a)], dim=-1)))
            O = torch.stack(opts, dim=-1)
            oh = F.one_hot(keys, self.groups).to(O.dtype)
            gmean = torch.einsum('bskn,bsko->bsno', oh, O) / oh.sum(2).clamp_min(1)[..., None]
            choice = gmean.argmin(-1).gather(2, keys)
            c_b = O.gather(-1, choice[..., None]).squeeze(-1)
            best = torch.minimum(best, c_b.mean(-1))
        return best


class ContingencyCEMSolver(CEMSolver):
    def __init__(self, cost, alternatives=1, **kwargs):
        super().__init__(cost, **kwargs)
        self.alternatives = int(alternatives)

    @property
    def horizon(self) -> int:
        return self._config.horizon * (1 + self.alternatives)

    def solve(self, info_dict, init_action=None):
        out = super().solve(info_dict, init_action)
        out['actions'] = out['actions'][:, :self._config.horizon]
        return out
