import argparse

import numpy as np
import stable_pretraining as spt
import torch

import stable_worldmodel as swm
from stable_worldmodel.data import column_normalizer

from colap import config
from colap.embeddings import img_preprocessor
from colap.envs.cube import CubeDropEnv
from colap.envs.pusht import PushTPit, PushTPusherPit
from colap.envs.reacher import ReacherHazard, ReacherHazardThin
from colap.envs.tworoom import TwoRoomBridgeEnv, TwoRoomLockedDoorEnv
from colap.models import FutureSampler, energy_score

BLOCK_COG = (0.0, 45.0)
WINDOWS = {'tworoom_slip': 200000}


def xy(s):
    return s[:, :2].float().clone()


def block_com(s):
    s = s[:, :5].double().numpy()
    c, n = np.cos(s[:, 4]), np.sin(s[:, 4])
    gx, gy = BLOCK_COG
    com = np.stack([s[:, 2] + c * gx - n * gy, s[:, 3] + n * gx + c * gy], 1)
    return torch.from_numpy(com).float()


def box(xs, ys, margin):
    def near(p):
        x, y = p[:, 0], p[:, 1]
        return ((x >= xs[0] - margin) & (x < xs[1] + margin)
                & (y >= ys[0] - margin) & (y < ys[1] + margin))
    return near


def reveal_zone(env, margin):
    def near(p):
        x, y = p[:, 0].double(), p[:, 1].double()
        sx, sy = env.SWITCH_XY
        out = (x - sx) ** 2 + (y - sy) ** 2 < (env.SWITCH_R + margin) ** 2
        for d in env.DOOR_Y:
            out |= ((x - float(env.WALL_CENTER)) ** 2 + (y - float(d)) ** 2
                    < (env.DOOR_R + margin) ** 2)
        return out
    return near


RISK = {
    'tworoom_trap': dict(event='fallen', column='state', pos=xy,
                         near=box((40.0, 80.0), (100.0, 140.0), 25.0)),
    'tworoom_bridge': dict(event='fallen', column='state', pos=xy,
                           near=box(TwoRoomBridgeEnv.PATCH_X, TwoRoomBridgeEnv.PATCH_Y, 34.0)),
    'tworoom_lockeddoor': dict(event='revealed', column='state', pos=xy,
                               near=reveal_zone(TwoRoomLockedDoorEnv, 40.0)),
    'reacher_thin': dict(event='fallen', column='finger_pos', pos=xy,
                         near=box(ReacherHazardThin.PATCH[:2], ReacherHazardThin.PATCH[2:], 0.13)),
    'reacher_hazard': dict(event='fallen', column='finger_pos', pos=xy,
                           near=box(ReacherHazard.PATCH[:2], ReacherHazard.PATCH[2:], 0.13)),
    'pusht_pit': dict(event='fallen', column='state', pos=block_com,
                      near=box(PushTPit.PATCH[0::2], PushTPit.PATCH[1::2], 80.0)),
    'pusht_pusher': dict(event='fallen', column='state', pos=xy,
                         near=box(PushTPusherPit.PATCH[0::2], PushTPusherPit.PATCH[1::2], 177.0)),
    'cube_drop': dict(event='fallen', column='cube_pos', pos=xy,
                      near=box(CubeDropEnv.HOLE[0::2], CubeDropEnv.HOLE[1::2], 0.15)),
}


@torch.no_grad()
def make_pairs(model, dataset, idx, risk, workers):
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, idx), batch_size=256,
                                         num_workers=workers, shuffle=False)
    zh, ys, flags, pos = [], [], [], []
    for b in loader:
        px = b['pixels'].cuda(non_blocking=True)
        act = torch.nan_to_num(b['action'], 0.0).cuda(non_blocking=True)
        out = model.encode({'pixels': px, 'action': act})
        emb, act_emb = out['emb'], out['act_emb']
        zh.append(model.predict(emb[:, :3], act_emb[:, :3])[:, -1].float().cpu())
        ys.append(emb[:, 3].float().cpu())
        if risk:
            flags.append(b[risk['event']].reshape(len(px), -1)[:, 2:4] > 0.5)
            pos.append(risk['pos'](b[risk['column']][:, 2]))
    zh, ys = torch.cat(zh), torch.cat(ys)
    if not risk:
        return zh, ys, None
    return zh, ys, risky_windows(torch.cat(flags), torch.cat(pos), risk['near'])


def risky_windows(flags, pos, near):
    before, after = flags[:, 0], flags[:, 1]
    risky = near(pos) & ~before
    event = after & ~before
    if float((event & risky).sum()) / max(int(event.sum()), 1) < 0.99:
        raise SystemExit('margin too small: events start outside the risky windows')
    return risky


def balanced_weights(risky):
    w = torch.ones(len(risky))
    w[risky] = float((~risky).sum()) / max(int(risky.sum()), 1)
    return w.cuda()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    settings, risk = config.TASKS[args.task], RISK.get(args.task)
    epochs, samples, noise_dim = (80, 16, 32) if settings['sampler_fallback'] else (20, 8, 16)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = swm.wm.utils.load_pretrained(config.lewm_path(args.task)).cuda().eval()
    model.requires_grad_(False)
    cols = ['action', risk['event'], risk['column']] if risk else ['action']
    dataset = swm.data.load_dataset(settings['dataset'], cache_dir=str(config.HELDOUT), num_steps=4,
                                    frameskip=5, keys_to_load=['pixels', *cols], keys_to_cache=cols)
    dataset.transform = spt.data.transforms.Compose(img_preprocessor(),
                                                    column_normalizer(dataset, 'action', 'action'))
    n = min(WINDOWS.get(args.task, len(dataset)), len(dataset))
    idx = rng.choice(len(dataset), size=n, replace=False)
    zh, ys, risky = make_pairs(model, dataset, idx, risk, args.workers)
    n_val = n // 10
    w = None if risky is None else balanced_weights(risky[n_val:])

    sampler = FutureSampler(zh.shape[1], noise_dim, args.hidden).cuda()
    opt = torch.optim.Adam(sampler.parameters(), lr=args.lr)
    ztr, ytr = zh[n_val:].cuda(), ys[n_val:].cuda()
    for epoch in range(epochs):
        perm = (torch.randperm(len(ztr), device='cuda') if w is None
                else torch.multinomial(w, len(ztr), replacement=True))
        total = 0.0
        for i in range(0, len(ztr), args.batch):
            j = perm[i:i + args.batch]
            eps = torch.randn(len(j), samples, noise_dim, device='cuda')
            x = sampler(ztr[j][:, None].expand(-1, samples, -1), eps)
            loss = energy_score(x, ytr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(j)
        print(f'epoch {epoch + 1}/{epochs} energy score {total / len(ztr):.4f}', flush=True)

    torch.save({'state_dict': sampler.state_dict(), 'dim': zh.shape[1], 'noise_dim': noise_dim,
                'hidden': args.hidden}, config.component_path(args.task, 'sampler'))


if __name__ == '__main__':
    main()
