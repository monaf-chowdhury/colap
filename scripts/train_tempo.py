import argparse

import numpy as np
import torch
import torch.nn.functional as F

from colap import config
from colap.embeddings import load_embeddings
from colap.models import TEMPO_KAPPA, TempoMap


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--w', type=float, default=0.5)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    z, ep = load_embeddings(args.task, args.workers)
    val_ep = rng.random(ep.max() + 1) < 0.1
    zg = z.cuda().float()
    tr_frames = np.flatnonzero(~val_ep[ep])
    tempo = TempoMap(z.shape[1]).cuda()
    tr = torch.as_tensor(tr_frames).cuda()
    tempo.mu.copy_(zg[tr].mean(0))
    tempo.sd.copy_(zg[tr].std(0) + 1e-6)
    opt = torch.optim.Adam(tempo.parameters(), lr=args.lr)

    def pairs(lo, hi):
        src = rng.choice(tr_frames, args.batch)
        k = rng.integers(lo, hi, args.batch)
        dst = src + k
        ok = (dst < len(ep)) & (ep[np.minimum(dst, len(ep) - 1)] == ep[src])
        return src[ok], dst[ok], k[ok]

    for step in range(1, args.steps + 1):
        src, dst, k = pairs(1, 76)
        target = torch.as_tensor(k / TEMPO_KAPPA, dtype=torch.float32, device='cuda')
        loss = F.smooth_l1_loss(tempo(zg[src], zg[dst]), target)
        src, dst, _ = pairs(76, 200)
        if len(src):
            loss = loss + 0.5 * (3 - tempo(zg[src], zg[dst])).relu().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tempo.parameters(), 10.0)
        opt.step()

    k = int(TEMPO_KAPPA)
    i = np.arange(len(ep) - k)
    i = i[(ep[i] == ep[i + k]) & ~val_ep[ep[i]]]
    zf = z.float()
    dbar = float((zf[i + k] - zf[i]).norm(dim=-1).median())
    torch.save({'state_dict': tempo.state_dict(), 'dim': z.shape[1], 'dbar': dbar, 'w': args.w},
               config.component_path(args.task, 'tempo'))


if __name__ == '__main__':
    main()
