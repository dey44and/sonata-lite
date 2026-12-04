"""Recovery must retain training settings and independently preserve checkpoints."""

from copy import deepcopy
import errno
from pathlib import Path
import os

from scripts.resume_ssl_recovery import recovery_config, pin_checkpoint


def test_recovery_preserves_training_recipe_and_forks_only_logging_metadata():
    saved = {'total_steps': 140640, 'batch_size': 16, 'optimizer': {'lr': .004},
             'model': {'backbone': {'type': 'LitePT-v1'}}, 'num_workers': 8,
             'wandb': {'name': 'original', 'id': 'parent', 'project': 'sonata-lite'}}
    before = deepcopy(saved)
    lineage = {'global_step': 74500, 'parent_wandb_run_id': 'parent'}
    new = recovery_config(saved, Path('/runs/new'), Path('/checkpoints/new'), lineage)
    assert saved == before
    for key in ('total_steps', 'batch_size', 'optimizer', 'model', 'num_workers'):
        assert new[key] == saved[key]
    assert 'id' not in new['wandb'] and new['wandb']['project'] == saved['wandb']['project']
    assert new['recovery']['wandb_fork'] and new['wandb']['name'] != saved['wandb']['name']
    same = recovery_config(saved, Path('/runs/new'), Path('/checkpoints/new'), lineage,
                           same_wandb_run=True)
    assert same['wandb']['id'] == 'parent' and not same['recovery']['wandb_fork']


def test_mirror_preserves_latest_and_previous_after_logs_are_removed(tmp_path):
    logs, mirror = tmp_path / 'logs', tmp_path / 'checkpoints'
    logs.mkdir(); mirror.mkdir()
    source = logs / 'last.pt'
    source.write_bytes(b'first complete state')
    pin_checkpoint(source, mirror)
    temporary = logs / 'last.tmp'
    temporary.write_bytes(b'second complete state')
    temporary.replace(source)
    pin_checkpoint(source, mirror)
    source.unlink(); logs.rmdir()
    assert (mirror / 'last.pt').read_bytes() == b'second complete state'
    assert (mirror / 'previous.pt').read_bytes() == b'first complete state'


def test_initial_checkpoint_on_another_filesystem_is_copied(tmp_path, monkeypatch):
    source = tmp_path / 'restored.pt'
    source.write_bytes(b'complete state from backup')
    mirror = tmp_path / 'mirror'
    mirror.mkdir()

    def cross_device(*args):
        raise OSError(errno.EXDEV, 'different filesystem')

    monkeypatch.setattr(os, 'link', cross_device)
    pin_checkpoint(source, mirror)
    source.unlink()
    assert (mirror / 'last.pt').read_bytes() == b'complete state from backup'
