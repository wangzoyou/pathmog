"""
Training package.

- train.py: sequential single-device CV
- train_multi_gpu.py: up to 4 GPUs, one fold per GPU (remaining folds queued)
- fold_train.py: shared single-fold training helpers (DRY)
- verbosity.py: quiet|normal|verbose|debug logging levels
- engine.py / loss.py: train step, Cox loss, and BCE-with-logits
- splits.py: donor-grouped sample splits for classification
- hparam_search.py: Optuna search for classification. Not imported here,
  so the survival trainers do not need optuna installed.
"""

from .engine import train_one_epoch, evaluate
from .loss import bce_logits_loss, bce_pos_weight_from_labels, cox_loss
from .splits import grouped_train_test_split, prepare_grouped_cv_splits

__all__ = [
    "train_one_epoch",
    "evaluate",
    "cox_loss",
    "bce_logits_loss",
    "bce_pos_weight_from_labels",
    "grouped_train_test_split",
    "prepare_grouped_cv_splits",
]

