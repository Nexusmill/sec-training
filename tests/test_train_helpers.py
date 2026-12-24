import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import train_helpers as h


class TrainHelpersTest(unittest.TestCase):
    def test_lr_schedule_endpoints_and_decay(self):
        self.assertAlmostEqual(h.lr_for_step(1e-4, 0, 10, 0.1), 1e-4)
        self.assertAlmostEqual(h.lr_for_step(1e-4, 9, 10, 0.1), 1e-5)
        mid = h.lr_for_step(1e-4, 4.5, 10, 0.1)
        self.assertLess(mid, 1e-4)
        self.assertGreater(mid, 1e-5)
        # monotone non-increasing
        vals = [h.lr_for_step(1e-4, s, 20, 0.1) for s in range(20)]
        self.assertTrue(all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1)))

    def test_best_eval_selection_strict_improvement(self):
        self.assertTrue(h.is_improvement(1.5, None))
        self.assertTrue(h.is_improvement(1.4, 1.5))
        self.assertFalse(h.is_improvement(1.5, 1.5))
        self.assertFalse(h.is_improvement(1.6, 1.5))

    def test_label_guard_rejects_all_masked(self):
        self.assertTrue(h.has_trainable_label([-100, -100, 5, 6]))
        self.assertFalse(h.has_trainable_label([-100, -100]))
        with self.assertRaises(ValueError):
            h.assert_labels_not_all_masked([-100, -100], index=3)
        self.assertTrue(h.assert_labels_not_all_masked([-100, 7], index=0))


    def test_early_stop_tracker_aborts_and_restores_best(self):
        # rising eval loss after a best: abort after patience consecutive misses,
        # and the saved adapter is the best (not the degraded last) checkpoint
        t = h.EarlyStopTracker(patience=2)
        history = []
        for ev in (1.50, 1.40, 1.45, 1.50):
            improved, stop = t.update(ev)
            history.append({"eval_loss": ev, "best": improved})
            if stop:
                break
        self.assertEqual(t.best, 1.40)
        self.assertTrue(t.stopped)
        self.assertEqual(len(history), 4)
        self.assertTrue(history[1]["best"])
        self.assertFalse(history[-1]["best"])
        self.assertTrue(t.needs_restore(history[-1]["best"], best_saved=True))
        self.assertFalse(t.needs_restore(history[-1]["best"], best_saved=False))

    def test_early_stop_tracker_no_stop_when_improving(self):
        t = h.EarlyStopTracker(patience=2)
        self.assertEqual(t.update(1.5), (True, False))
        self.assertEqual(t.update(1.4), (True, False))
        self.assertFalse(t.stopped)
        self.assertFalse(t.needs_restore(True, best_saved=True))

    def test_restore_when_training_advanced_past_the_best_eval(self):
        # gate finding: steps after the final improving eval must still restore
        # the saved best adapter before merge
        t = h.EarlyStopTracker(patience=2)
        t.update(1.5)
        t.update(1.4)
        best_step = 100
        self.assertTrue(t.needs_restore(101 <= best_step, best_saved=True))
        self.assertFalse(t.needs_restore(100 <= best_step, best_saved=True))
        self.assertFalse(t.needs_restore(101 <= best_step, best_saved=False))

    def test_early_stop_tracker_rejects_zero_patience(self):
        with self.assertRaises(ValueError):
            h.EarlyStopTracker(0)


if __name__ == "__main__":
    unittest.main()
