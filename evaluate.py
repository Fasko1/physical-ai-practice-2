"""Evaluate one checkpoint with the common default reward and fixed success criterion."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import torch
from mujoco_playground import registry
from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import build_runner, rollout_single_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    checkpoint = args.checkpoint.resolve()
    output = args.output or checkpoint.parent / 'evaluation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    device = default_torch_device(args.device)
    torch.manual_seed(args.seed)
    runner = build_runner(str(checkpoint), device)
    policy = runner.get_inference_policy(device=device)
    cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    for episode in range(args.episodes):
        print(f'Starting episode {episode + 1}/{args.episodes}; first episode includes compilation', flush=True)
        trajectory, reward, grasped, success, distance = rollout_single_episode(
            env, policy, jax.random.PRNGKey(args.seed + episode), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        row = {'episode': episode + 1, 'reward': reward, 'grasped': bool(grasped),
               'success': bool(success), 'final_distance_m': distance}
        rows.append(row)
        print(json.dumps(row), flush=True)
        result = {'episodes': rows, 'successes': sum(r['success'] for r in rows), 'n': len(rows),
                  'threshold_m': .05, 'evaluation_seed': args.seed, 'evaluation_device': device,
                  'evaluation_reward': 'default environment'}
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
        temporary.replace(output)
        del trajectory
    print(f"SR = {result['successes']}/{result['n']}")


if __name__ == '__main__':
    main()
