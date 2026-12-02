"""Checks for paired initialization, objectives, checkpointing and queue claims."""
import copy
import fcntl
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.extend_boundary_calibration import config_for, job_available, run_path, json_normalized, required_free_mib
from scripts.reviewer_components import CalibrationObjective, ObjectiveLoggingLoader, install_interior_grid
from scripts.reviewer_extension_metrics import evaluate_extended, boundary_diagnostics_extended
from scripts.paper_resume_training import fit_with_resume
from data_provider.scaler import StandardScaler
from engine.trainer import Trainer
from engine.checkpoint import load_checkpoint
from utils.model_registry import build_model
from utils.logger import create_logger
from utils.seed import set_seed


class ExtensionTrainingChecks(unittest.TestCase):
    def test_evaluation_only_jobs_have_smaller_resource_requirement(self):
        job = dict(dataset='Traffic', variant='default', horizon=720, seed=2024)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(required_free_mib(root, job), 12288)
            run = run_path(root, job)
            run.mkdir(parents=True)
            (run / 'best_checkpoint.pt').touch()
            (run / 'training_history.csv').write_text('epoch,train_pinball\n9,0.1\n')
            self.assertEqual(required_free_mib(root, job), 12288)
            (run / 'training_history.csv').write_text('epoch,train_pinball\n10,0.1\n')
            self.assertEqual(required_free_mib(root, job), 6144)

    def test_resumed_configuration_matches_persisted_json_types(self):
        resolved = {'split_bounds': {'train': (0, 100), 'val': (100, 120)}, 'learning_rate': .0003}
        persisted = {'split_bounds': {'train': [0, 100], 'val': [100, 120]}, 'learning_rate': .0003}
        self.assertEqual(json_normalized(resolved), persisted)
        changed = dict(persisted, learning_rate=.001)
        self.assertNotEqual(json_normalized(resolved), changed)

    def test_current_constructor_initialization_is_paired(self):
        states = []
        for variant in ('default', 'interior_grid', 'calibration'):
            job = dict(id=0, dataset='ETTh1', horizon=96, seed=2024, variant=variant,
                       reference_config='outputs/etth1_detail_search/confirm/L336/linear_skip/H96/seed2024/resolved_config.json')
            cfg = config_for(job)
            set_seed(2024)
            model = build_model(cfg, 96, 3)
            if variant == 'interior_grid':
                install_interior_grid(model)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        for name in states[0]:
            self.assertTrue(torch.equal(states[0][name], states[1][name]), name)
            self.assertTrue(torch.equal(states[0][name], states[2][name]), name)

    def test_cpu_training_checkpoint_and_all_metrics(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, patch('torch.cuda.is_available', return_value=False):
            for variant in ('default', 'interior_grid', 'calibration'):
                job = dict(id=0, dataset='ETTh1', horizon=96, seed=2024, variant=variant,
                           reference_config='outputs/etth1_detail_search/confirm/L336/linear_skip/H96/seed2024/resolved_config.json')
                cfg = config_for(job)
                cfg['training'].update(epochs=1, channel_policy='full')
                cfg['evaluation'].update(channel_policy='chunk', channel_chunk_size=2)
                set_seed(2024)
                model = build_model(cfg, 96, 3)
                if variant == 'interior_grid':
                    install_interior_grid(model)
                x, y = torch.randn(4, 336, 3), torch.randn(4, 96, 3)
                loader = DataLoader(TensorDataset(x, y), batch_size=2)
                scaler = StandardScaler().fit(np.random.randn(20, 3))
                bundle = SimpleNamespace(test_loader=loader, scaler=scaler)
                run = Path(tmp) / variant
                run.mkdir()
                objective = CalibrationObjective(1., .1) if variant == 'calibration' else None
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
                trainer = Trainer(model, optimizer, scheduler, torch.device('cpu'), cfg, run,
                                  create_logger(run / 'train.log'), train_objective=objective)
                train_loader = ObjectiveLoggingLoader(loader, objective, run) if objective else loader
                checkpoint, best, _ = fit_with_resume(trainer, train_loader, loader, 2024)
                self.assertTrue(np.isfinite(best))
                load_checkpoint(checkpoint, model, map_location='cpu')
                metrics = evaluate_extended(model, loader, torch.device('cpu'), bundle, run, chunk_size=2)
                diagnostics = boundary_diagnostics_extended(model, bundle, torch.device('cpu'), run, chunk_size=2)
                self.assertTrue(np.isfinite(metrics['ACE']))
                self.assertEqual(metrics['CrossingRate'], 0)
                self.assertGreaterEqual(diagnostics['boundary_rate'], 0)
                self.assertLessEqual(diagnostics['boundary_rate'], 1)
                # At the one-epoch cap, resume reuses the completed best checkpoint.
                again, best_again, _ = fit_with_resume(trainer, train_loader, loader, 2024)
                self.assertEqual(again, checkpoint)
                self.assertEqual(best_again, best)
                if objective:
                    self.assertTrue((run / 'objective_components.csv').is_file())

    def test_job_lock_prevents_restart_duplication(self):
        job = dict(dataset='ETTh1', variant='default', horizon=96, seed=2024)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(job_available(root, job))
            with (run_path(root, job) / 'job.lock').open('a') as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                self.assertFalse(job_available(root, job))
            self.assertTrue(job_available(root, job))


if __name__ == '__main__':
    unittest.main()
