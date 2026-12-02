"""Check the completion/publication boundary and selective Git operations."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_boundary_calibration_pipeline as pipeline
from utils.provenance import atomic_json


class PipelineTests(unittest.TestCase):
    def test_incomplete_matrix_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'progress.json', dict(status='running', completed=171, total=252))
            with patch.object(pipeline, 'controller'), patch.object(pipeline.subprocess, 'run') as command:
                with self.assertRaises(RuntimeError):
                    pipeline.run(root, [0, 1, 2, 3])
                command.assert_not_called()
            self.assertEqual(pipeline.read(root / 'pipeline.json')['failed_stage'], 'training')

    def test_complete_matrix_publishes_then_commits_only_manuscript(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'progress.json', dict(status='complete', completed=252, total=252))
            def execute(command, **kwargs):
                return subprocess.CompletedProcess(command, 1 if command[:3] == ['git', 'diff', '--quiet'] else 0)
            with patch.object(pipeline, 'controller'), patch.object(pipeline.subprocess, 'run', side_effect=execute) as command, \
                    patch.object(pipeline.subprocess, 'check_output', return_value='abc123\n'):
                pipeline.run(root, [3])
            calls = [item.args[0] for item in command.call_args_list]
            self.assertIn('--publish', calls[0])
            commit = next(call for call in calls if call[:2] == ['git', 'commit'])
            self.assertIn('--only', commit)
            self.assertEqual(commit[-2:], ['HADT_NQ_ICCRD2027_LaTeX/main.tex', 'HADT_NQ_ICCRD2027_LaTeX/main.pdf'])
            self.assertEqual(calls[-1], ['git', 'push', 'origin', 'main'])
            self.assertEqual(pipeline.read(root / 'pipeline.json')['stage'], 'complete')

    def test_failed_push_records_retryable_stage_after_local_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'progress.json', dict(status='complete', completed=252, total=252))
            def execute(command, **kwargs):
                if command[:2] == ['git', 'push']:
                    raise subprocess.CalledProcessError(128, command)
                return subprocess.CompletedProcess(command, 0)
            with patch.object(pipeline, 'controller'), patch.object(pipeline.subprocess, 'run', side_effect=execute) as command, \
                    patch.object(pipeline.subprocess, 'check_output', return_value='abc123\n'):
                with self.assertRaises(subprocess.CalledProcessError):
                    pipeline.run(root, [3])
            calls = [item.args[0] for item in command.call_args_list]
            self.assertIn('--publish', calls[0])
            self.assertEqual(pipeline.read(root / 'pipeline.json')['failed_stage'], 'pushing')


if __name__ == '__main__':
    unittest.main()
