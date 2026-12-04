"""Shared-runner integration on synthetic streams; not research evidence."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 't19'))
sys.path.insert(0, str(ROOT))
import run_protocol as runner
from h2_redundancy import H2Recorder
from t19.run_h2 import state_bytes

class ObserverFixture(runner.RuleObserver):
    """Use real stable IDs; isolate checkpoint/timing diagnostics from H2 tests."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in ('overhead_wrappers_s', 'overhead_steps_s'):
            if not hasattr(self, name):
                setattr(self, name, 0.)
    def checkpoint(self, t):
        pass

class TestH2ProtocolIntegration(unittest.TestCase):
    def setUp(self):
        self.cfg, self.digest = runner.load_config()
        self.cfg = copy.deepcopy(self.cfg)
        self.cfg['preprocessing']['warmup'] = 4
        self.cfg['evaluation']['block_size'] = 4
        self.cfg['evaluation']['recent_window'] = 4
        self.cfg['h2']['min_joint_eligible_observations'] = 3
        self.X = np.random.default_rng(42).random((28, 2))
        self.y = (self.X[:, 0] > .5).astype(int)
    def stream(self, name, seed, cfg, n=None):
        return self.X.copy(), self.y.copy(), ['x0', 'x1'], {}
    def run_one(self, path, **kwargs):
        with patch.object(runner, 'RuleObserver', ObserverFixture), patch.object(runner.survival, 'run_survival_summary', return_value={}):
            return runner.run_one(self.cfg, self.digest, stream='agrawal', seed=7,
                variant=kwargs.pop('variant', 'FULL'), budget=kwargs.pop('budget', 5),
                outdir=str(path), stream_builder=self.stream, **kwargs)
    def test_h2_leaves_predictions_and_learning_unchanged(self):
        original_make = runner.make_model
        for budget in (3, None):
            for variant in ('FULL', 'NO_W'):
                with self.subTest(budget=budget, variant=variant), tempfile.TemporaryDirectory() as d:
                    models, results = [], []
                    def capture(*args):
                        model = original_make(*args)
                        models.append(model)
                        return model
                    for enabled in (False, True):
                        with patch.object(runner, 'make_model', side_effect=capture):
                            results.append(self.run_one(Path(d)/str(enabled), h2_enabled=enabled, budget=budget, variant=variant))
                    self.assertEqual(state_bytes(models[0]), state_bytes(models[1]))
                    self.assertEqual((Path(d)/'False/metrics.csv').read_bytes(), (Path(d)/'True/metrics.csv').read_bytes())
                    self.assertEqual(results[0]['final'], results[1]['final'])
                    self.assertIsNone(results[0]['h2'])
                    h2 = results[1]['h2']
                    self.assertEqual(h2['n_scored'], 24)
                    self.assertEqual(h2['n_full_blocks'], 6)
                    self.assertEqual(sum(r['n_observations'] for r in h2['exploratory']['activation_by_rule_count']),24)
                    self.assertIn('H2Recorder', results[1]['diagnostics'])
                    self.assertTrue((Path(d)/'True/h2_comparisons.csv').is_file())
                    self.assertFalse((Path(d)/'False/h2_comparisons.csv').exists())
                    self.assertEqual(json.loads((Path(d)/'True/summary.json').read_text())['h2'], h2)
                    self.assertTrue(json.loads((Path(d)/'True/manifest.json').read_text())['h2_enabled'])
    def test_flattening_prelearning_order_and_other_recorders(self):
        times, other_times, updates = [], [], []
        original_make = runner.make_model
        class CheckedRecorder(H2Recorder):
            def record(rec, t, x, y):
                self.assertEqual(x.shape, (2,))
                self.assertEqual(len(updates), t)
                times.append(t)
                super().record(t, x, y)
        def make(*args):
            model = original_make(*args)
            original_fit = model.partial_fit
            def fit(x, y):
                updates.append(int(y[0]))
                return original_fit(x, y)
            model.partial_fit = fit
            return model
        class OtherRecorder:
            def write(rec, outdir):
                (Path(outdir)/'other.txt').write_text('written')
        def factory(model, obs, warmup):
            def hook(t, x, yt, y_hat, m, o):
                self.assertEqual(x.shape, (1, 2))
                other_times.append(t)
            return OtherRecorder(), hook
        with tempfile.TemporaryDirectory() as d, patch.object(runner, 'H2Recorder', CheckedRecorder), patch.object(runner, 'make_model', side_effect=make):
            self.run_one(d, recorder_factories=[factory])
            self.assertTrue((Path(d)/'other.txt').is_file())
        self.assertEqual(times, list(range(4,28)))
        self.assertEqual(other_times, times)
    def test_finalization_on_failure_without_success_summary(self):
        instances = []
        class CheckedRecorder(H2Recorder):
            def __init__(rec, *args, **kwargs):
                super().__init__(*args, **kwargs)
                instances.append(rec)
        with tempfile.TemporaryDirectory() as d, patch.object(runner, 'H2Recorder', CheckedRecorder), patch.object(runner, 'prequential', side_effect=RuntimeError('test failure')):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                self.run_one(d)
            self.assertTrue(instances[0]._finished)
            self.assertTrue(all(f.closed for f in instances[0]._files.values()))
            self.assertFalse((Path(d)/'summary.json').exists())
            self.assertFalse((Path(d)/'manifest.json').exists())
    def test_sweep_plan_keeps_configured_budgets_and_full_variant(self):
        runs = runner.plan('sweep', self.cfg)
        expected = set(self.cfg['h4']['budgets']) - {self.cfg['model']['max_rules_reference']}
        self.assertEqual({r['budget'] for r in runs}, expected)
        self.assertEqual({r['variant'] for r in runs}, {'FULL'})

    def test_cli_preserves_output_directory_and_passes_h2_setting(self):
        run = dict(stream='agrawal', seed=7, variant='FULL', budget=5)
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as d:
                def finished(*args, **kwargs):
                    path = Path(kwargs['outdir'])
                    path.mkdir(parents=True)
                    (path/'churn_summary.json').write_text('{"churn_per_1000": 0}')
                    return dict(final=dict(acc_cum=.5, f1_cum=.5, n_rules=5), timing_s=dict(wall=0.))
                cli = ['--phase', 'main', '--output-dir', d, '--no-h3']
                if not enabled:
                    cli.append('--no-h2')
                with patch.object(runner, 'plan', return_value=[run]), \
                     patch.object(runner, 'run_one', side_effect=finished) as call, \
                     redirect_stdout(io.StringIO()):
                    runner.main(cli)
                self.assertEqual(call.call_args.kwargs['h2_enabled'], enabled)
                self.assertEqual(Path(call.call_args.kwargs['outdir']),
                                 Path(d)/'main/agrawal/FULL_b5_s7')

if __name__ == '__main__':
    unittest.main()
