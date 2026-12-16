"""CLI wrapper for the exact five Colab experiment conditions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PLAN = {
    'baseline': (1001, {}),
    'scale_half': (500, {}),
    'box_target_strong': (1001, {'box_target': 40.0}),
    'qpos_strong': (1001, {'robot_target_qpos': 30.0}),
    'box_target_4': (1001, {'box_target': 4.0}),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=PLAN, required=True)
    parser.add_argument('--resume', type=Path, help='Resume from a checkpoint of this experiment')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    iterations, overrides = PLAN[args.experiment]
    folder = root / 'logs' / args.experiment
    folder.mkdir(parents=True, exist_ok=True)
    settings = {'exp_name': args.experiment, 'num_envs': 4096, 'max_iters': iterations,
                'reward_overrides': overrides, 'seed': 1}
    settings_path = folder / 'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise RuntimeError('Existing experiment settings differ.')
    checkpoints = list(folder.glob('model_*.pt'))
    remaining = iterations
    resume_path = ''
    if args.resume:
        import torch
        checkpoint = args.resume.resolve()
        if checkpoint.parent != folder.resolve():
            raise ValueError('Use a checkpoint from logs/<selected experiment>.')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        remaining = iterations - int(saved['iter'])
        del saved
        if remaining <= 1:
            raise RuntimeError('Final iteration already reached; proceed to evaluation.')
        resume_path = str(checkpoint)
    elif checkpoints:
        raise RuntimeError('Checkpoints already exist. Use --resume or keep the existing result.')
    settings_path.write_text(json.dumps(settings, indent=2))
    environment = dict(os.environ, PANDA_EXP_NAME=args.experiment,
                       PANDA_NUM_ENVS='4096', PANDA_MAX_ITERS=str(remaining),
                       PANDA_REWARDS=json.dumps(overrides), PANDA_RESUME=resume_path,
                       MUJOCO_GL='egl', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    label = 'training_resume' if resume_path else 'training'
    with (folder / (label + '.txt')).open('a', encoding='utf-8') as output:
        process = subprocess.Popen([sys.executable, '-u', str(root / 'training_core.py')],
                                   cwd=root, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                print(line, end='')
                output.write(line)
                output.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise SystemExit(code)


if __name__ == '__main__':
    main()
