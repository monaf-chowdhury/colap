import argparse

import numpy as np
import torch
import torch.nn.functional as F

import stable_worldmodel as swm

from colap import config
from colap.embeddings import load_embeddings
from colap.models import BLOCK, TimeToGoal


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    p.add_argument('--cap', type=float, default=50.0)
    p.add_argument('--eps', type=float, default=0.25)
    p.add_argument('--delta', type=float, default=0.5)
    p.add_argument('--sigma_max', type=float, default=0.2)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--lam_lr', type=float, default=1e-2)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--emb', type=int, default=64)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    steps = config.TASKS[args.task]['ttg_steps']
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = swm.wm.utils.load_pretrained(config.lewm_path(args.task)).cuda().eval()
    model.requires_grad_(False)
    z, ep = load_embeddings(args.task, args.workers, model)
    val_ep = rng.random(ep.max() + 1) < 0.1
    i = np.arange(len(ep) - BLOCK)
    i = i[ep[i] == ep[i + BLOCK]]
    tr_t = torch.as_tensor(i[~val_ep[ep[i]]]).cuda()
    zg = z.cuda().float()
    tr_frames = torch.as_tensor(np.flatnonzero(~val_ep[ep])).cuda()

    d = TimeToGoal(z.shape[1], args.hidden, args.emb).cuda()
    d.mu.copy_(zg[tr_frames].mean(0))
    d.sd.copy_(zg[tr_frames].std(0) + 1e-6)
    init = float(np.log(np.expm1(0.01)))
    lam_raw = torch.tensor(init, device='cuda', requires_grad=True)
    lamc_raw = torch.tensor(init, device='cuda', requires_grad=True)
    opt = torch.optim.Adam(d.parameters(), lr=args.lr)
    opt_lam = torch.optim.Adam([lam_raw, lamc_raw], lr=args.lam_lr)
    C = args.cap

    def draw(idx):
        return idx[torch.randint(len(idx), (args.batch,), device='cuda')]

    for step in range(1, steps + 1):
        a = draw(tr_t)
        d_tr = d(zg[a], zg[a + BLOCK])
        d_rand = d(zg[draw(tr_frames)], zg[draw(tr_frames)])
        viol = (d_tr - 1).relu().pow(2).mean()
        x0 = zg[draw(tr_frames)]
        sig = torch.rand(args.batch, 1, device='cuda') * args.sigma_max
        xn = x0 + sig * torch.randn_like(x0)
        viol_c = ((d(xn, x0) - args.delta).relu().pow(2) + (d(x0, xn) - args.delta).relu().pow(2)).mean()
        lam, lamc = F.softplus(lam_raw), F.softplus(lamc_raw)
        phi = -(C / 5) * F.softplus(5 - 5 * d_rand / C)
        loss = -phi.mean() + lam.detach() * viol + lamc.detach() * viol_c
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_lam = (-F.softplus(lam_raw) * (viol.detach() - args.eps ** 2)
                    - F.softplus(lamc_raw) * (viol_c.detach() - args.eps ** 2))
        opt_lam.zero_grad()
        loss_lam.backward()
        opt_lam.step()
        if step % 5000 == 0:
            print(f'step {step} random-pair d {float(d_rand.mean()):.2f} '
                  f'transition d {float(d_tr.mean()):.3f}', flush=True)

    torch.save({'state_dict': d.state_dict(), 'dim': z.shape[1], 'hidden': args.hidden,
                'emb': args.emb}, config.component_path(args.task, 'time_to_goal'))


if __name__ == '__main__':
    main()
