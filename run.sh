#!/bin/bash
set -e
TASK=$1

python -m scripts.collect --task $TASK --split train
python -m scripts.collect --task $TASK --split heldout

python -m scripts.train_lewm --task $TASK
python -m scripts.train_time_to_goal --task $TASK
python -m scripts.train_sampler --task $TASK
python -m scripts.train_tempo --task $TASK
for algo in gcbc gcivl gciql; do
  for seed in 0 1 2 42; do
    python -m scripts.train_gcrl --task $TASK --algo $algo --seed $seed
  done
done

for method in lewm one_future mc_dropout tempo sampler cvar colap gcbc gcivl gciql; do
  for seed in 0 1 2 42; do
    python -m scripts.eval --task $TASK --method $method --seed $seed
  done
done
