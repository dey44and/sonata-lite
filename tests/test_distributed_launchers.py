"""Exercise resource launcher routing and guards using isolated CPU-only mocks."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(tmp_path):
    root = tmp_path / 'workspace with spaces'
    storage = tmp_path / 'storage with spaces'
    for path in (root / '.venv/bin', root / 'configs', storage / 'runs', tmp_path / 'bin'):
        path.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / 'configs/nuscenes_ssl_litept_s_rgb_distributed_b16.json').read_text())
    source = root / 'configs/nuscenes_ssl_litept_s_rgb_distributed_b16.json'
    source.write_text(json.dumps(config))
    calls = tmp_path / 'calls.jsonl'
    python = root / '.venv/bin/python'
    python.write_text('#!' + sys.executable + '\n' + '''
import json, os, sys
from pathlib import Path
if sys.argv[1] == '-':
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
record={'args':sys.argv[1:], 'rank':os.environ.get('RANK'),
        'world_size':os.environ.get('WORLD_SIZE'), 'local_rank':os.environ.get('LOCAL_RANK'),
        'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'wandb_run_id':os.environ.get('WANDB_RUN_ID'), 'wandb_resume':os.environ.get('WANDB_RESUME'),
        'stop_file':os.environ.get('SONATA_STOP_FILE')}
with Path(os.environ['MOCK_CALLS']).open('a') as stream:
    stream.write(json.dumps(record)+'\\n')
sys.exit(int(os.environ.get('MOCK_TRAINING_EXIT','0')))
''')
    python.chmod(0o755)
    srun = tmp_path / 'bin/srun'
    srun.write_text('#!' + sys.executable + '\n' + '''
import os, subprocess, sys
arguments=sys.argv[1:]
count=1
while arguments and arguments[0].startswith('--'):
    option=arguments.pop(0)
    if option.startswith('--ntasks='): count=int(option.split('=',1)[1])
if '-c' in arguments and arguments[0].endswith('/python'):
    # GPU visibility preflight is intentionally not executed by this CPU mock.
    sys.exit(0)
if arguments[0] == 'bash':
    for rank in range(count):
        env=dict(os.environ,SLURM_PROCID=str(rank),SLURM_NTASKS=str(count),CUDA_VISIBLE_DEVICES=f'MIG-fixture-{rank}')
        status=subprocess.run(arguments,env=env).returncode
        if status: sys.exit(status)
    sys.exit(0)
sys.exit(subprocess.run(arguments).returncode)
''')
    srun.chmod(0o755)
    script = tmp_path / 'launcher.sh'
    script.write_text((ROOT / 'slurm/_distributed_launch.sh').read_text()
                      .replace('SONATA_ROOT=/home/andreii/work/sonata-lite', 'SONATA_ROOT=' + shlex.quote(str(root)))
                      .replace('STORAGE_ROOT=/projects/nedevschi/andreii/sonata-lite', 'STORAGE_ROOT=' + shlex.quote(str(storage))))
    env = dict(os.environ, PATH=str(tmp_path / 'bin')+os.pathsep+os.environ['PATH'],
               SONATA_DISTRIBUTED_KIND='h200', SONATA_NUM_GPUS='4', SLURM_JOB_ID='9000',
               SLURM_TMPDIR=str(tmp_path), MOCK_CALLS=str(calls), WANDB_RUN_ID='old-run', WANDB_RESUME='must')
    def run(*arguments, **options):
        calls.unlink(missing_ok=True)
        return subprocess.run(['bash', str(script), *arguments], env=dict(env, **options),
                              capture_output=True, text=True, timeout=30)
    return run, calls, root, storage, config


def test_full_gpu_launcher_routes_one_torchrun_parent_and_fresh_logging(launcher):
    run, calls, root, storage, _ = launcher
    result = run()
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(records) == 1
    record = records[0]
    args = record['args']
    assert args[:5] == ['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=4']
    assert args[5] == 'train.py'
    assert args[args.index('--config')+1] == str(root / 'configs/nuscenes_ssl_litept_s_rgb_distributed_b16.json')
    assert args[args.index('--output-dir')+1] == str(storage / 'runs/rgb-ddp-h200-9000')
    assert args[-2:] == ['--distributed-backend','nccl']
    assert record['wandb_run_id'] is None and record['wandb_resume'] is None
    assert not Path(record['stop_file']).parent.exists()


def test_mig_launcher_uses_distinct_tasks_with_one_visible_device_each(launcher):
    run, calls, *_ = launcher
    result = run(SONATA_DISTRIBUTED_KIND='mig71')
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(records) == 4
    assert {record['rank'] for record in records} == {'0','1','2','3'}
    assert len({record['visible_devices'] for record in records}) == 4
    for record in records:
        assert record['world_size'] == '4' and record['local_rank'] == '0'
        assert record['args'][:2] == ['-u','train.py']
        assert record['args'][-2:] == ['--distributed-backend','gloo']
        assert record['wandb_run_id'] is None and record['wandb_resume'] is None


def test_incompatible_global_batch_fails_before_gpu_launch(launcher):
    run, calls, *_ = launcher
    result = run(SONATA_NUM_GPUS='3')
    assert result.returncode != 0 and not calls.exists()
    assert 'Global batch 16 must be divisible by 3 ranks' in result.stderr


def test_existing_fresh_output_fails_before_gpu_launch(launcher):
    run, calls, _, storage, _ = launcher
    (storage / 'runs/rgb-ddp-h200-9000').mkdir()
    result = run()
    assert result.returncode == 2 and not calls.exists()


def test_resume_keeps_checkpoint_recipe_and_passes_topology_optin(launcher):
    run, calls, root, _, config = launcher
    checkpoint = root / 'last.pt'
    torch.save({'config':config}, checkpoint)
    result = run('resume', str(checkpoint), '--allow-world-size-change')
    assert result.returncode == 0, result.stderr
    args = json.loads(calls.read_text())['args']
    assert args[args.index('--resume')+1] == str(checkpoint)
    assert '--allow-world-size-change' in args
    assert '--config' not in args and '--output-dir' not in args and '--wandb-name' not in args


def test_training_failure_is_preserved(launcher):
    run, *_ = launcher
    result = run(MOCK_TRAINING_EXIT='7')
    assert result.returncode == 7


@pytest.mark.parametrize('kind', ['h200', 'mig71'])
def test_bounded_functional_check_preserves_full_schedule(launcher, kind):
    run, calls, root, _, config = launcher
    result = run(SONATA_DISTRIBUTED_KIND=kind, SONATA_STOP_AFTER='20')
    assert result.returncode == 0, result.stderr
    for record in map(json.loads, calls.read_text().splitlines()):
        args = record['args']
        assert args[args.index('--stop-after')+1] == '20'
        assert '--steps' not in args
    saved = json.loads((root / 'configs/nuscenes_ssl_litept_s_rgb_distributed_b16.json').read_text())
    assert saved['total_steps'] == config['total_steps'] == 140640


def test_invalid_stop_after_fails_before_gpu_launch(launcher):
    run, calls, *_ = launcher
    for value in ('0', '-1', 'invalid'):
        result = run(SONATA_STOP_AFTER=value)
        assert result.returncode == 2 and not calls.exists()
        assert 'SONATA_STOP_AFTER must be a positive integer' in result.stderr


@pytest.mark.parametrize('name', ['train_distributed_h200.sbatch','train_distributed_mig71.sbatch','_distributed_launch.sh'])
def test_launcher_bash_syntax(name):
    source = ROOT / 'slurm' / name
    result = subprocess.run(['bash','-n',str(source)], capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
