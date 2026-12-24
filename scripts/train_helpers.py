# scripts/train_helpers.py - pure (stdlib-only) helpers for train_qwen35_v2.py.
# Importable without torch so the logic is unit-tested directly.
import math


def lr_for_step(base_lr, step, total_steps, min_ratio):
    """Cosine LR schedule: base_lr -> base_lr * min_ratio over total_steps."""
    if total_steps <= 1:
        return base_lr
    frac = min(1.0, max(0.0, step / (total_steps - 1)))
    cos = 0.5 * (1.0 + math.cos(math.pi * frac))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def is_improvement(eval_loss, best_eval):
    """Strict improvement only (first eval always improves when best is None)."""
    if best_eval is None:
        return True
    return eval_loss < best_eval


class EarlyStopTracker:
    """Eval-loss state machine for the forgetting abort.

    ``update(eval_loss)`` returns ``(improved, stop)``. The caller saves the
    adapter whenever ``improved`` is True, so the saved adapter is always the
    best-eval checkpoint; ``stop`` fires after ``patience`` consecutive
    non-improving evals. ``needs_restore(last_improved)`` says whether the
    in-memory weights must be restored from the saved adapter before merge
    (the final eval was not the best one).
    """

    def __init__(self, patience):
        if int(patience) < 1:
            raise ValueError("patience must be >= 1")
        self.patience = int(patience)
        self.best = None
        self.worse = 0
        self.stopped = False

    def update(self, eval_loss):
        if is_improvement(eval_loss, self.best):
            self.best = eval_loss
            self.worse = 0
            return True, False
        self.worse += 1
        if self.worse >= self.patience:
            self.stopped = True
            return False, True
        return False, False

    def needs_restore(self, last_improved, best_saved):
        return bool(best_saved) and not last_improved


def has_trainable_label(labels):
    """A training example must have at least one non-masked label (-100 is the mask)."""
    return any(l != -100 for l in labels)


def assert_labels_not_all_masked(labels, index=None):
    if not has_trainable_label(labels):
        raise ValueError("example %r has no trainable label (all -100 after truncation)" % (index,))
    return True
