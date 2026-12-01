import argparse
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import torch
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf, open_dict

import stable_worldmodel as swm
from stable_worldmodel.data import column_normalizer
from stable_worldmodel.wm.loss import SIGReg
from stable_worldmodel.wm.utils import save_pretrained

from colap import config
from colap.embeddings import img_preprocessor

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


class SaveEveryEpoch(Callback):
    def __init__(self, run_name, cfg):
        super().__init__()
        self.run_name, self.cfg = run_name, cfg

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if trainer.is_global_zero:
            save_pretrained(pl_module.model, run_name=self.run_name, config=self.cfg,
                            filename=f'weights_epoch_{trainer.current_epoch + 1}.pt')


def lejepa_forward(self, batch, stage, cfg):
    ctx_len, n_preds = cfg.wm.history_size, cfg.wm.num_preds
    batch['action'] = torch.nan_to_num(batch['action'], 0.0)
    output = self.model.encode(batch)
    emb, act_emb = output['emb'], output['act_emb']
    pred_emb = self.model.predict(emb[:, :ctx_len], act_emb[:, :ctx_len])
    output['pred_loss'] = (pred_emb - emb[:, n_preds:]).pow(2).mean()
    output['sigreg_loss'] = self.sigreg(emb.transpose(0, 1))
    output['loss'] = output['pred_loss'] + cfg.loss.sigreg.weight * output['sigreg_loss']
    self.log_dict({f'{stage}/{k}': v.detach() for k, v in output.items() if 'loss' in k},
                  on_step=True, sync_dist=True)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    args = p.parse_args()
    settings = config.TASKS[args.task]
    cfg = OmegaConf.load(CONFIGS / 'lewm.yaml')
    cfg.data = OmegaConf.load(CONFIGS / 'data' / f'{settings["lewm_data"]}.yaml')
    cfg.trainer.max_epochs = settings['lewm_epochs']
    run_name = f'lewm_{args.task}'

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset = swm.data.load_dataset(settings['dataset'], transform=None, **dataset_cfg)
    transforms = [img_preprocessor(cfg.img_size)]
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if not col.startswith('pixels'):
                transforms.append(column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim('action')
    dataset.transform = spt.data.transforms.Compose(*transforms)

    gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(dataset, lengths=[cfg.train_split, 1 - cfg.train_split],
                                               generator=gen)
    train = torch.utils.data.DataLoader(train_set, **cfg.loader, generator=gen)
    val = torch.utils.data.DataLoader(val_set, **{**cfg.loader, 'shuffle': False, 'drop_last': False})

    total_steps = cfg.trainer.max_epochs * len(train)
    optim = {'model_opt': {
        'modules': 'model',
        'optimizer': dict(cfg.optimizer),
        'scheduler': {'type': 'LinearWarmupCosineAnnealingLR',
                      'warmup_steps': max(1, int(0.01 * total_steps)), 'max_steps': total_steps},
        'interval': 'epoch'}}
    module = spt.Module(model=hydra.utils.instantiate(cfg.model), sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
                        forward=partial(lejepa_forward, cfg=cfg), optim=optim)

    out_dir = config.CHECKPOINTS / f'{run_name}_run'
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(**cfg.trainer, callbacks=[SaveEveryEpoch(run_name, cfg.model)],
                         num_sanity_val_steps=1, logger=None, enable_checkpointing=True)
    ckpt = out_dir / f'{run_name}_weights.ckpt'
    spt.Manager(trainer=trainer, module=module, data=spt.data.DataModule(train=train, val=val),
                ckpt_path=ckpt if ckpt.exists() else None)()


if __name__ == '__main__':
    main()
