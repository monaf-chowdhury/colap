import math

import torch
from torch import nn

BLOCK = 5
TEMPO_KAPPA = 25.0


class FutureSampler(nn.Module):
    def __init__(self, dim, noise_dim=16, hidden=512):
        super().__init__()
        self.dim, self.noise_dim, self.hidden = dim, noise_dim, hidden
        self.net = nn.Sequential(
            nn.Linear(dim + noise_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, zhat, eps):
        return zhat + self.net(torch.cat([zhat, eps], dim=-1))


def energy_score(samples, target, tiny=1e-12):
    m = samples.shape[1]
    d_target = ((samples - target[:, None]) ** 2).sum(-1).add(tiny).sqrt()
    diff = samples[:, :, None] - samples[:, None]
    d_pair = (diff ** 2).sum(-1).add(tiny).sqrt()
    pair_mean = (d_pair.sum((1, 2)) - m * math.sqrt(tiny)) / (m * (m - 1))
    return (d_target.mean(1) - 0.5 * pair_mean).mean()


class TimeToGoal(nn.Module):
    def __init__(self, dim, hidden=512, emb=64):
        super().__init__()
        self.emb = emb
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * emb))
        self.register_buffer('mu', torch.zeros(dim))
        self.register_buffer('sd', torch.ones(dim))

    def forward(self, x, y):
        fx = self.net((x - self.mu) / self.sd)
        fy = self.net((y - self.mu) / self.sd)
        e = self.emb
        sym = ((fx[..., :e] - fy[..., :e]) ** 2).sum(-1).add(1e-8).sqrt()
        asym = (fx[..., e:] - fy[..., e:]).relu().amax(-1)
        return sym + asym


class TempoMap(nn.Module):
    def __init__(self, dim, hidden=256, emb=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, emb))
        self.register_buffer('mu', torch.zeros(dim))
        self.register_buffer('sd', torch.ones(dim))

    def forward(self, x, y):
        fx = self.net((x - self.mu) / self.sd)
        fy = self.net((y - self.mu) / self.sd)
        return ((fx - fy) ** 2).sum(-1).add(1e-8).sqrt()


class TempoCost(nn.Module):
    def __init__(self, tempo_map, dbar, w=0.5):
        super().__init__()
        self.map, self.dbar, self.w = tempo_map, float(dbar), float(w)

    def forward(self, x, y):
        latent = ((x - y) ** 2).sum(-1)
        return (1 - self.w) * latent + self.w * self.dbar ** 2 * self.map(x, y) ** 2


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def load_sampler(path):
    ck = _load(path)
    sampler = FutureSampler(ck['dim'], ck['noise_dim'], ck['hidden'])
    sampler.load_state_dict(ck['state_dict'])
    return sampler.cuda().eval().requires_grad_(False)


def load_time_to_goal(path):
    ck = _load(path)
    d = TimeToGoal(ck['dim'], ck['hidden'], ck['emb'])
    d.load_state_dict(ck['state_dict'])
    return d.cuda().eval().requires_grad_(False)


def load_tempo(path):
    ck = _load(path)
    tempo_map = TempoMap(ck['dim'])
    tempo_map.load_state_dict(ck['state_dict'])
    return TempoCost(tempo_map, ck['dbar'], ck['w']).cuda().eval().requires_grad_(False)
