from collections import defaultdict

import numpy as np

from colap import config

METHODS = ('lewm', 'one_future', 'mc_dropout', 'tempo', 'sampler', 'cvar', 'gcbc', 'gcivl', 'gciql', 'colap')


def main():
    scores = defaultdict(dict)
    for task in config.TASKS:
        path = config.run_dir(task) / 'results.txt'
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            f = dict(kv.split('=', 1) for kv in line.split())
            scores[(task, f['method'])][int(f['seed'])] = float(f['success'])
    print('task'.ljust(20) + ''.join(m.rjust(14) for m in METHODS))
    means = defaultdict(list)
    for task in config.TASKS:
        row = task.ljust(20)
        for m in METHODS:
            s = [scores[(task, m)][seed] for seed in config.SEEDS if seed in scores[(task, m)]]
            if len(s) == len(config.SEEDS):
                means[m].append(np.mean(s))
                row += f'{np.mean(s):8.1f} ±{np.std(s, ddof=1):4.1f}'
            else:
                row += '-'.rjust(14)
        print(row)
    print('average'.ljust(20) + ''.join(
        (f'{np.mean(means[m]):14.1f}' if len(means[m]) == len(config.TASKS) else '-'.rjust(14)) for m in METHODS))


if __name__ == '__main__':
    main()
