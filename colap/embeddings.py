import numpy as np
import stable_pretraining as spt
import torch

import stable_worldmodel as swm

from colap import config


def img_preprocessor(img_size=224):
    dt = spt.data
    to_image = dt.transforms.ToImage(**dt.dataset_stats.ImageNet, source='pixels', target='pixels')
    resize = dt.transforms.Resize(img_size, source='pixels', target='pixels')
    return dt.transforms.Compose(to_image, resize)


@torch.no_grad()
def encode_frames(model, dataset, workers, batch=512):
    ds = swm.data.load_dataset(dataset, num_steps=1, frameskip=1, keys_to_load=['pixels'], keys_to_cache=[])
    ds.transform = img_preprocessor()
    lengths = np.asarray(ds.lengths)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    out = [model.encode({'pixels': b['pixels'].cuda(non_blocking=True)})['emb'][:, 0].half().cpu()
           for b in loader]
    return torch.cat(out), np.repeat(np.arange(len(lengths)), lengths)


def load_embeddings(task, workers=12, model=None):
    path = config.component_path(task, 'embeddings')
    if path.exists():
        c = torch.load(path, weights_only=False)
        return c['z'], c['ep']
    with torch.random.fork_rng(devices=[]):
        if model is None:
            model = swm.wm.utils.load_pretrained(config.lewm_path(task)).cuda().eval()
            model.requires_grad_(False)
        z, ep = encode_frames(model, config.TASKS[task]['dataset'], workers)
    torch.save({'z': z, 'ep': ep}, path)
    return z, ep
