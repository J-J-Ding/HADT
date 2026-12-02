import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import monitor_boundary_calibration as monitor


class MonitorTests(unittest.TestCase):
    def test_completion_requires_validated_publication_and_push(self):
        self.assertFalse(monitor.publication_finished(251, 252, {'stage': 'complete', 'commit': 'a'}, {'status': 'success'}))
        self.assertFalse(monitor.publication_finished(252, 252, {'stage': 'pushing'}, {'status': 'success'}))
        self.assertFalse(monitor.publication_finished(252, 252, {'stage': 'complete', 'commit': 'a'}, {}))
        self.assertTrue(monitor.publication_finished(252, 252, {'stage': 'complete', 'commit': 'a'}, {'status': 'success'}))

    def test_only_missing_services_restart_and_report_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [dict(id=i, dataset='ETTh1', variant='default', horizon=96, seed=i) for i in range(252)]
            (root / 'jobs.json').write_text(json.dumps(jobs))
            active = {'ActiveState': 'active'}
            inactive = {'ActiveState': 'inactive'}
            with patch.object(monitor, 'service_state', side_effect=[active, inactive]), \
                    patch.object(monitor.study, 'gpu_inventory', return_value=[]), \
                    patch.object(monitor, 'scan_workers', return_value=[]), \
                    patch.object(monitor.subprocess, 'run') as command:
                command.return_value.returncode = 0
                report = monitor.check(root)
            self.assertEqual(report['completed'], 0)
            self.assertEqual(report['actions'][0]['unit'], monitor.EXTRA_UNIT)
            self.assertEqual(command.call_count, 1)
            self.assertTrue((root / 'monitor/latest.json').is_file())
            self.assertTrue((root / 'monitor/latest.md').is_file())
            self.assertEqual(len((root / 'monitor/history.jsonl').read_text().splitlines()), 1)

    def test_read_only_does_not_restart_services(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [dict(id=i, dataset='ETTh1', variant='default', horizon=96, seed=i) for i in range(252)]
            (root / 'jobs.json').write_text(json.dumps(jobs))
            with patch.object(monitor, 'service_state', return_value={'ActiveState': 'inactive'}), \
                    patch.object(monitor.study, 'gpu_inventory', return_value=[]), \
                    patch.object(monitor, 'scan_workers', return_value=[]), \
                    patch.object(monitor.subprocess, 'run') as command:
                report = monitor.check(root, repair=False)
            command.assert_not_called()
            self.assertEqual(report['actions'], [])


if __name__ == '__main__':
    unittest.main()
