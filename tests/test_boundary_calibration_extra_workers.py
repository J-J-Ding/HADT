"""CPU-only admission tests; no training worker or GPU process is launched."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import run_boundary_calibration_extra_workers as extra


class ExtraWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'study'
        self.root.mkdir()
        self.inventory = [dict(index=0, uuid='GPU-abc123', free_mib=13000, utilization=99)]
        self.jobs = [dict(id=i, dataset='Traffic', variant='default', horizon=720, seed=2024 + i)
                     for i in range(3)]

    def write_process(self, proc, pid, arguments, environment):
        directory = proc / str(pid)
        directory.mkdir(parents=True)
        (directory / 'cmdline').write_bytes(b'\0'.join(str(a).encode() for a in arguments) + b'\0')
        (directory / 'environ').write_bytes(b'\0'.join(f'{k}={v}'.encode() for k, v in environment.items()) + b'\0')

    def test_scan_counts_starting_workers_and_maps_uuid_or_index(self):
        proc = Path(self.temp.name) / 'proc'
        cmd = ['python', str(extra.DRIVER), '--root', str(self.root), '--job-id', '0']
        self.write_process(proc, 100, cmd, {'CUDA_VISIBLE_DEVICES': 'GPU-abc123'})
        self.write_process(proc, 101, cmd[:-1] + ['1'],
                           {'CUDA_VISIBLE_DEVICES': '0', extra.EXTRA_ENV: str(self.root)})
        # A controller without --job-id does not occupy a worker slot.
        self.write_process(proc, 102, cmd[:-2], {'CUDA_VISIBLE_DEVICES': 'GPU-abc123'})
        # Another root is a separate study; its memory is still reflected by nvidia-smi.
        self.write_process(proc, 103, ['python', str(extra.DRIVER), '--root', '/another-study', '--job-id=2'], {})
        workers = extra.scan_workers(self.root, self.inventory, proc)
        self.assertEqual({w['job_id'] for w in workers}, {0, 1})
        self.assertEqual({w['gpu_uuid'] for w in workers}, {'GPU-abc123'})
        self.assertEqual(sum(w['extra'] for w in workers), 1)

    def test_pending_excludes_active_starting_locked_completed_and_attempted(self):
        jobs = self.jobs + [dict(self.jobs[0], id=3), dict(self.jobs[0], id=4)]
        jobs[3]['seed'], jobs[4]['seed'] = 2030, 2031
        complete = extra.study.run_path(self.root, jobs[2]) / 'complete.json'
        complete.parent.mkdir(parents=True)
        complete.write_text('{}')
        workers = [dict(pid=1, job_id=0, gpu_uuid='GPU-abc123', extra=False)]
        with patch.object(extra.study, 'job_available', side_effect=lambda root, job: job['id'] != 1):
            pending = extra.pending_jobs(self.root, jobs, workers, attempted={3})
        self.assertEqual([job['id'] for job in pending], [4])

    def test_gpu_limit_memory_and_extra_limit(self):
        row = self.inventory[0]
        main = dict(pid=1, job_id=0, gpu_uuid=row['uuid'], extra=False)
        self.assertTrue(extra.gpu_can_admit(row, [main], 12288))
        self.assertFalse(extra.gpu_can_admit(dict(row, free_mib=12287), [main], 12288))
        self.assertTrue(extra.gpu_can_admit(dict(row, free_mib=6144), [main], 6144))
        self.assertFalse(extra.gpu_can_admit(dict(row, free_mib=6143), [main], 6144))
        self.assertFalse(extra.gpu_can_admit(row, [main, dict(main, pid=2)], 6144))
        self.assertFalse(extra.gpu_can_admit(row, [dict(main, extra=True)], 6144))
        self.assertFalse(extra.gpu_can_admit(row, [main], 6144, local_extra=True))
        self.assertFalse(extra.gpu_can_admit(row, [dict(main, gpu_uuid=None)], 6144))

    def test_original_required_free_cap_gate(self):
        job = self.jobs[0]
        self.assertEqual(extra.study.required_free_mib(self.root, job), 12288)
        run = extra.study.run_path(self.root, job)
        run.mkdir(parents=True)
        (run / 'best_checkpoint.pt').write_bytes(b'fixture')
        with (run / 'training_history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch'])
            writer.writeheader()
            writer.writerow(dict(epoch=9))
        self.assertEqual(extra.study.required_free_mib(self.root, job), 12288)
        with (run / 'training_history.csv').open('a') as f:
            f.write('10\n')
        self.assertEqual(extra.study.required_free_mib(self.root, job), 6144)

    def test_two_stable_polls_and_original_worker_invocation(self):
        extra.atomic_json(self.root / 'jobs.json', self.jobs)
        main = dict(pid=1, job_id=0, gpu_uuid='GPU-abc123', extra=False)
        process = Mock(pid=918273)
        process.poll.return_value = None
        calls = []
        class StopPolling(Exception):
            pass
        def sleep(seconds):
            calls.append(seconds)
            if len(calls) == 1:
                self.assertEqual(launch.call_count, 0)
            else:
                self.assertEqual(launch.call_count, 1)
                raise StopPolling()
        with patch.object(extra.study, 'verify'), patch.object(extra.study, 'gpu_inventory', return_value=self.inventory), \
             patch.object(extra, 'scan_workers', return_value=[main]), patch.object(extra.study, 'job_available', return_value=True), \
             patch.object(extra.subprocess, 'Popen', return_value=process) as launch, patch.object(extra.time, 'sleep', side_effect=sleep):
            with self.assertRaises(StopPolling):
                extra.run(self.root, poll_seconds=1)
        command = launch.call_args.args[0]
        self.assertIn(str(extra.DRIVER), command)
        self.assertEqual(command[-2:], ['--job-id', '1'])
        env = launch.call_args.kwargs['env']
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-abc123')
        self.assertEqual(env[extra.EXTRA_ENV], str(self.root))
        self.assertFalse((self.root / 'progress.json').exists())
        self.assertFalse((self.root / 'aggregates.csv').exists())
        # Close the fixture stream: the mocked worker has no actual subprocess.
        launch.call_args.kwargs['stdout'].close()


if __name__ == '__main__':
    unittest.main()
