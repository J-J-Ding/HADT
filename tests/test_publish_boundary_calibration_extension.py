"""Publication selection and gates operate only on temporary fixture papers."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import publish_boundary_calibration_extension as publication


def row(dataset, horizon, variant, pinball, ace, boundary=.2, n_seeds=3):
    return dict(dataset=dataset, horizon=horizon, variant=variant, n_seeds=n_seeds,
                QuantileLoss_standardized_mean=pinball, QuantileLoss_standardized_std=.001,
                ACE_mean=ace, ACE_std=.002, boundary_rate_mean=boundary, boundary_rate_std=.01)


def complete_rows():
    rows = []
    for dataset, horizon in itertools.product(publication.study.DATASETS, publication.study.HORIZONS):
        rows.extend([row(dataset, horizon, 'default', .2, .05),
                     row(dataset, horizon, 'interior_grid', .19, .051, boundary=.03),
                     row(dataset, horizon, 'calibration', .195, .04)])
    return rows


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PublishBoundaryCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'study'
        self.paper = Path(self.temporary.name) / 'paper'
        self.root.mkdir()
        self.paper.mkdir()
        self.source = ('UNCHANGED PREAMBLE\n' + publication.SECTION + '\nOld table and text\n'
                       + publication.CONCLUSION + '\nUNCHANGED CONCLUSION AND REFERENCES\n')
        (self.paper / 'main.tex').write_text(self.source)
        (self.paper / 'main.pdf').write_bytes(b'fixture old pdf')

    def test_selection_requires_joint_calibration_improvement(self):
        rows = []
        for horizon in publication.study.HORIZONS:
            rows.append(row('ETTh1', horizon, 'default', .2, .05))
        rows += [row('ETTh1', 96, 'interior_grid', .19, .05),
                 row('ETTh1', 192, 'interior_grid', .16, .05),
                 row('ETTh1', 96, 'calibration', .19, .04),
                 row('ETTh1', 192, 'calibration', .195, .03),
                 row('ETTh1', 720, 'calibration', .21, .01),
                 row('ETTh2', 96, 'default', .2, .05),
                 row('ETTh2', 96, 'calibration', .21, .01)]
        audit = publication.select_comparisons(rows)
        selected = audit['selected']
        self.assertEqual(len(selected), 2)
        self.assertEqual([(r['study'], r['horizon']) for r in selected], [('Interior grid', 192), ('Calibration', 192)])
        self.assertAlmostEqual(selected[0]['reduction'], 20)
        self.assertAlmostEqual(selected[1]['reduction'], 40)
        self.assertAlmostEqual(selected[1]['pinball_reduction'], 2.5)
        self.assertEqual(audit['counts']['calibration_ace_improved'], 4)
        self.assertNotIn('ETTh2', [r['dataset'] for r in selected])

    def test_preview_preserves_other_sections_and_excludes_incomplete_groups(self):
        rows = complete_rows()
        rows[1]['n_seeds'] = 2
        write_csv(self.root / 'aggregates.csv', rows)
        audit = publication.publish_or_preview(self.root, self.paper)
        self.assertEqual((self.paper / 'main.tex').read_text(), self.source)
        self.assertEqual((self.paper / 'main.pdf').read_bytes(), b'fixture old pdf')
        self.assertEqual(audit['counts']['grid_pairs'], 27)
        self.assertFalse(audit['complete_matrix'])
        preview = (self.root / 'manuscript_preview.tex').read_text()
        self.assertEqual(preview.split(publication.SECTION)[0], self.source.split(publication.SECTION)[0])
        self.assertEqual(preview.split(publication.CONCLUSION)[1], self.source.split(publication.CONCLUSION)[1])
        self.assertIn('selected comparisons', preview)
        self.assertNotIn('Across all 28', preview)
        self.assertTrue((self.root / 'selection_audit.json').exists())

    def test_incomplete_study_cannot_publish(self):
        write_csv(self.root / 'aggregates.csv', complete_rows())
        jobs = [dict(id=i, dataset=d, horizon=h, seed=s, variant=v)
                for i, (d, h, s, v) in enumerate(itertools.product(
                    publication.study.DATASETS, publication.study.HORIZONS,
                    publication.study.SEEDS, publication.study.VARIANTS))]
        publication.atomic_json(self.root / 'jobs.json', jobs)
        with patch.object(publication.study, 'verify') as verify, patch.object(publication.study, 'completed_record', return_value=None), patch.object(publication, '_compile') as compile_pdf:
            with self.assertRaisesRegex(RuntimeError, 'Study incomplete'):
                publication.publish_or_preview(self.root, self.paper, publish=True)
            verify.assert_called_once_with(self.root)
            compile_pdf.assert_not_called()
        self.assertEqual((self.paper / 'main.tex').read_text(), self.source)
        self.assertFalse((self.root / 'publication.json').exists())

    def test_publish_and_idempotent_return(self):
        rows = complete_rows()
        write_csv(self.root / 'aggregates.csv', rows)
        with patch.object(publication, 'validate_complete_study', return_value=rows) as validate, patch.object(publication, '_compile', return_value=b'fixture compiled pdf') as compile_pdf:
            first = publication.publish_or_preview(self.root, self.paper, publish=True)
            second = publication.publish_or_preview(self.root, self.paper, publish=True)
            self.assertEqual(first, second)
            self.assertEqual(first['status'], 'success')
            self.assertEqual(first['selected_rows'], 14)
            validate.assert_called_once()
            compile_pdf.assert_called_once()
        changed = (self.paper / 'main.tex').read_text()
        self.assertEqual(changed.split(publication.SECTION)[0], self.source.split(publication.SECTION)[0])
        self.assertEqual(changed.split(publication.CONCLUSION)[1], self.source.split(publication.CONCLUSION)[1])
        self.assertEqual((Path(first['backup']) / 'main.tex').read_text(), self.source)
        self.assertEqual((self.paper / 'main.pdf').read_bytes(), b'fixture compiled pdf')

    def test_concurrent_user_edit_is_preserved(self):
        rows = complete_rows()
        write_csv(self.root / 'aggregates.csv', rows)
        def user_edits_during_compile(*args):
            (self.paper / 'main.tex').write_text('user edit must remain')
            return b'fixture compiled pdf'
        with patch.object(publication, 'validate_complete_study', return_value=rows), patch.object(publication, '_compile', side_effect=user_edits_during_compile):
            with self.assertRaisesRegex(RuntimeError, 'changed during compilation'):
                publication.publish_or_preview(self.root, self.paper, publish=True)
        self.assertEqual((self.paper / 'main.tex').read_text(), 'user edit must remain')
        self.assertEqual((self.paper / 'main.pdf').read_bytes(), b'fixture old pdf')

    def test_full_matrix_counts_and_positive_reductions(self):
        audit = publication.select_comparisons(complete_rows())
        self.assertTrue(audit['complete_matrix'])
        self.assertEqual(audit['counts']['grid_boundary_improved'], 28)
        self.assertEqual(audit['counts']['grid_pinball_improved'], 28)
        self.assertEqual(audit['counts']['calibration_ace_improved'], 28)
        self.assertLessEqual(len(audit['selected']), 14)
        self.assertIn('Across all 28 dataset--horizon settings', publication.render_section(audit))
        self.assertAlmostEqual(publication.reduction(.25, .2), 20)

    def test_complete_record_reconciliation_rejects_stale_aggregates(self):
        rows = complete_rows()
        write_csv(self.root / 'aggregates.csv', rows)
        jobs = [dict(id=i, dataset=d, horizon=h, seed=s, variant=v)
                for i, (d, h, s, v) in enumerate(itertools.product(
                    publication.study.DATASETS, publication.study.HORIZONS,
                    publication.study.SEEDS, publication.study.VARIANTS))]
        publication.atomic_json(self.root / 'jobs.json', jobs)
        indexed = {(r['dataset'], r['horizon'], r['variant']): dict(r) for r in rows}
        def record_for(root, job):
            r = indexed[(job['dataset'], job['horizon'], job['variant'])]
            multiplier = publication.study.SEEDS.index(job['seed']) - 1
            values = {metric: r[metric + '_mean'] + multiplier * r[metric + '_std']
                      for metric in (publication.PINBALL, 'ACE', 'boundary_rate')}
            return dict(job=job, metrics={k: values[k] for k in (publication.PINBALL, 'ACE')},
                        diagnostics={'boundary_rate': values['boundary_rate']}, initial_state_sha256='matched')
        with patch.object(publication.study, 'verify'), patch.object(publication.study, 'completed_record', side_effect=record_for) as completed:
            self.assertEqual(len(publication.validate_complete_study(self.root)), 84)
            self.assertEqual(completed.call_count, 252)
            rows[0][publication.PINBALL + '_mean'] += 1
            write_csv(self.root / 'aggregates.csv', rows)
            with self.assertRaisesRegex(RuntimeError, 'stale or inconsistent'):
                publication.validate_complete_study(self.root)


if __name__ == '__main__':
    unittest.main()
