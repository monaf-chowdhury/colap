import argparse

import numpy as np
import torch
from sklearn import preprocessing

import stable_worldmodel as swm

import colap.envs
from colap import config
from colap.models import load_sampler, load_tempo, load_time_to_goal
from colap.planner import ContingencyCEMSolver, PlanCost
from colap.tasks import TASKS, img_transform

PLANNERS = {
    'lewm': dict(score='latent'),
    'one_future': dict(score='ttg'),
    'mc_dropout': dict(score='ttg', futures=config.FUTURES, dropout=True),
    'tempo': dict(score='tempo'),
    'sampler': dict(score='ttg', futures=config.FUTURES, use_sampler=True),
    'cvar': dict(score='ttg', futures=config.FUTURES, use_sampler=True, alpha=0.25),
    'colap': dict(score='ttg', futures=config.FUTURES, use_sampler=True, alternatives=1),
}
GCRL = ('gcbc', 'gcivl', 'gciql')


def fit_process(task, dataset):
    data = swm.data.load_dataset(dataset, keys_to_cache=list(task.keys_to_cache))
    process = {}
    for col in task.keys_to_cache:
        values = data.get_col_data(col)
        values = values[~np.isnan(values).any(axis=1)]
        process[col] = preprocessing.StandardScaler().fit(values)
        if col != 'action':
            process[f'goal_{col}'] = process[col]
    return process


def make_planner(name, task_name, task, model, process, seed):
    spec = dict(PLANNERS[name])
    use_sampler = spec.pop('use_sampler', False)
    alternatives = spec.get('alternatives', 0)
    distance = None
    if spec['score'] == 'ttg':
        distance = load_time_to_goal(config.component_path(task_name, 'time_to_goal'))
    elif spec['score'] == 'tempo':
        distance = load_tempo(config.component_path(task_name, 'tempo'))
    sampler = load_sampler(config.component_path(task_name, 'sampler')) if use_sampler else None
    cost = PlanCost(model, distance=distance, sampler=sampler, seed=seed,
                    goal_keys=task.goal_keys, **spec)
    if spec.get('dropout'):
        torch.manual_seed(seed)
    lewm = name == 'lewm'
    iters = (30 if task_name.startswith('pusht') else 10) if lewm else 15
    kwargs = dict(batch_size=1, num_samples=300, var_scale=1.0, n_steps=iters,
                  topk=30, device='cuda', seed=seed)
    if alternatives:
        solver = ContingencyCEMSolver(cost=cost, alternatives=alternatives, **kwargs)
    else:
        solver = swm.planning.solver.CEMSolver(cost=cost, **kwargs)
    plan = swm.PlanConfig(horizon=config.TASKS[task_name]['horizon'],
                          receding_horizon=5 if lewm else 2, action_block=5)
    transform = {k: img_transform() for k in ('pixels', *task.goal_keys)}
    return swm.policy.WorldModelPolicy(solver=solver, config=plan, process=process,
                                       transform=transform)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=list(config.TASKS))
    p.add_argument('--method', required=True, choices=[*PLANNERS, *GCRL])
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--episodes', type=int, default=config.NUM_EVAL)
    args = p.parse_args()

    settings, task = config.TASKS[args.task], TASKS[args.task]
    world = task.make_world(args.episodes, settings['budget'])
    process = fit_process(task, settings['dataset'])
    model = swm.wm.utils.load_pretrained(config.lewm_path(args.task)).to('cuda').eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if args.method in GCRL:
        from colap.gcrl import make_policy
        policy = make_policy(args.task, args.method, args.seed, model, process)
    else:
        policy = make_planner(args.method, args.task, task, model, process, args.seed)
    world.set_policy(policy)

    starts, goals = task.make_tasks(args.episodes, args.seed)
    out = task.evaluate(world, starts, goals, settings['budget'], 1000 * args.seed)
    line = (f'task={args.task} method={args.method} seed={args.seed} '
            f'success={100 * out["success"].mean():.1f} '
            f'failure={100 * out["failure"].mean():.1f} n={len(starts)}')
    print(line)
    with open(config.run_dir(args.task) / 'results.txt', 'a') as f:
        f.write(line + '\n')


if __name__ == '__main__':
    main()
