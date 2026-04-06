import os

files = [
    'verl/verl/trainer/ppo/ray_trainer.py',
    'verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py',
    'verl/verl/workers/actor/dp_actor.py',
    'verl/verl/trainer/ppo/core_algos.py'
]
patterns = ['def init_workers', 'def fit', 'def generate_sequences', 'def compute_log_prob', 'def update_policy', 'def kl_penalty']

for f in files:
    if os.path.exists(f):
        with open(f, encoding='utf-8') as file:
            for i, line in enumerate(file):
                for p in patterns:
                    if p in line:
                        print(f"{f}:{i+1}:{line.strip()}")
