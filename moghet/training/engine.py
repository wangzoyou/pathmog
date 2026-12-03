import contextlib
import sys
import os.path as osp

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

current_dir = osp.dirname(osp.abspath(__file__))
project_root = osp.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from evaluation.auc_evaluation import SurvivalAUCEvaluator
from training.metrics import classification_scores
from training.verbosity import log


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    accumulation_steps=1,
    verbosity: int = 1,
    task: str = "survival",
    pos_weight=None,
    use_amp: bool = False,
    scaler=None,
):
    """
    Run one training epoch.

    verbosity
        0 quiet, 1 normal, 2 verbose (tqdm), 3 debug (batch diagnostics).

    ``task="survival"`` with ``use_amp=False`` is the original Cox loop.
    Classification uses BCE-with-logits. ``pos_weight`` weights the positive
    class. ``use_amp`` enables CUDA autocast and a ``GradScaler``.
    ``accumulation_steps`` applies to both tasks.
    """
    if task not in ("survival", "classification"):
        raise ValueError(
            f"Unknown task {task!r}. Expected 'survival' or 'classification'."
        )
    if task != "survival" or use_amp:
        return _train_one_epoch_general(
            model,
            loader,
            optimizer,
            device,
            accumulation_steps,
            verbosity,
            task=task,
            pos_weight=pos_weight,
            use_amp=use_amp,
            scaler=scaler,
        )

    model.train()
    total_loss = 0
    valid_batches = 0
    optimizer.zero_grad()

    use_tqdm = verbosity >= 2
    iterator = tqdm(loader, desc="Training", leave=False) if use_tqdm else loader

    for i, batch_data in enumerate(iterator):
        if batch_data is None:
            continue

        graphs_batch = batch_data["graphs_batch"].to(device)
        clinical_features = batch_data["clinical_features"].to(device)
        time = batch_data["time"].to(device)
        event = batch_data["event"].to(device)

        if torch.isnan(clinical_features).any() or torch.isinf(clinical_features).any():
            log(verbosity, f"Warning: Batch {i} clinical_features has NaN/Inf", min_level=2)
            clinical_features = torch.nan_to_num(
                clinical_features, nan=0.0, posinf=1e6, neginf=-1e6
            )

        if torch.isnan(time).any() or torch.isinf(time).any():
            log(verbosity, f"Warning: Batch {i} time has NaN/Inf", min_level=2)
            time = torch.nan_to_num(time, nan=1.0, posinf=1e6, neginf=1.0)

        if torch.isnan(event).any() or torch.isinf(event).any():
            log(verbosity, f"Warning: Batch {i} event has NaN/Inf", min_level=2)
            event = torch.nan_to_num(event, nan=0.0, posinf=1.0, neginf=0.0)

        risk_scores = model(graphs_batch, clinical_features)

        if torch.isnan(risk_scores).any():
            log(verbosity, f"Warning: NaN risk_scores in batch {i}; skipping", min_level=2)
            continue

        from .loss import cox_loss

        loss = cox_loss(risk_scores, time, event)

        if torch.isnan(loss) or torch.isinf(loss):
            log(verbosity, f"Warning: Batch {i} loss is NaN/Inf", min_level=2)
            continue

        # Cox loss can be 0 when a mini-batch has no usable events — skip quietly
        if loss.item() <= 0:
            log(verbosity, f"Warning: Batch {i} loss is non-positive: {loss.item()}", min_level=3)
            continue

        if loss.item() > 0 and not torch.isnan(loss) and not torch.isinf(loss):
            loss = loss / accumulation_steps
            loss.backward()

            total_norm = 0.0
            param_count = 0
            for param in model.parameters():
                if param.grad is not None:
                    param_norm = param.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
                    param_count += 1
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        log(verbosity, "Warning: NaN/Inf gradients zeroed", min_level=2)
                        param.grad.data.zero_()

            if param_count > 0:
                total_norm = total_norm ** (1.0 / 2)
                max_grad_norm = 1.0
                if total_norm > max_grad_norm:
                    log(
                        verbosity,
                        f"Batch {i}: Gradient clipped, norm={total_norm:.4f}",
                        min_level=3,
                    )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                if i % 10 == 0:
                    log(
                        verbosity,
                        f"Batch {i}: Loss={loss.item():.4f}, Grad={total_norm:.4f}",
                        min_level=3,
                    )

        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
            valid_gradients = True
            for param in model.parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        log(verbosity, "Warning: invalid grads before step; skip", min_level=2)
                        valid_gradients = False
                        break

            if valid_gradients:
                optimizer.step()
                optimizer.zero_grad()
            else:
                optimizer.zero_grad()
                continue

        total_loss += loss.item()
        valid_batches += 1

        if use_tqdm:
            iterator.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "avg_loss": f"{total_loss / max(valid_batches, 1):.4f}",
                }
            )

    avg_loss = total_loss / max(valid_batches, 1)
    log(
        verbosity,
        f"Training completed: Valid batches={valid_batches}, Average loss={avg_loss:.4f}",
        min_level=2,
    )
    return avg_loss


def evaluate(model, loader, device, return_predictions=False, verbosity: int = 1, task: str = "survival"):
    """
    Evaluate model performance.

    Survival reports C-index and time-dependent AUC. Classification reports
    AUROC, AUPRC, and balanced accuracy, and does not compute a C-index.

    verbosity controls tqdm and diagnostic prints (same scale as train_one_epoch).
    """
    if task == "classification":
        return _evaluate_classification(
            model, loader, device, return_predictions=return_predictions, verbosity=verbosity
        )
    if task != "survival":
        raise ValueError(
            f"Unknown task {task!r}. Expected 'survival' or 'classification'."
        )
    model.eval()
    all_risk_scores, all_times, all_events = [], [], []
    all_patient_ids = []

    use_tqdm = verbosity >= 2
    iterator = tqdm(loader, desc="Evaluating", leave=False) if use_tqdm else loader

    with torch.no_grad():
        for batch_data in iterator:
            if batch_data is None:
                continue

            graphs_batch = batch_data["graphs_batch"].to(device)
            clinical_features = batch_data["clinical_features"].to(device)
            time = batch_data["time"]
            event = batch_data["event"]

            if torch.isnan(clinical_features).any() or torch.isinf(clinical_features).any():
                log(verbosity, "Warning: clinical_features NaN/Inf in eval", min_level=2)
                clinical_features = torch.nan_to_num(
                    clinical_features, nan=0.0, posinf=1e6, neginf=-1e6
                )

            if torch.isnan(time).any() or torch.isinf(time).any():
                log(verbosity, "Warning: time NaN/Inf in eval", min_level=2)
                time = torch.nan_to_num(time, nan=1.0, posinf=1e6, neginf=1.0)

            if torch.isnan(event).any() or torch.isinf(event).any():
                log(verbosity, "Warning: event NaN/Inf in eval", min_level=2)
                event = torch.nan_to_num(event, nan=0.0, posinf=1.0, neginf=0.0)

            risk_scores = model(graphs_batch, clinical_features)

            if torch.isnan(risk_scores).any():
                log(verbosity, "Warning: NaN risk_scores in eval; replaced with 0", min_level=2)
                risk_scores = torch.nan_to_num(risk_scores, nan=0.0)

            if torch.isinf(risk_scores).any():
                log(verbosity, "Warning: Inf risk_scores in eval; clamped", min_level=2)
                risk_scores = torch.nan_to_num(risk_scores, posinf=10.0, neginf=-10.0)

            risk_scores = torch.clamp(risk_scores, min=-10.0, max=10.0)

            all_risk_scores.append(risk_scores.cpu().numpy())
            all_times.append(time.cpu().numpy())
            all_events.append(event.cpu().numpy())

            if return_predictions and "patient_ids" in batch_data:
                all_patient_ids.extend(batch_data["patient_ids"])

    if not all_risk_scores:
        log(
            verbosity,
            "Warning: no valid predictions during evaluation; returning defaults",
            min_level=0,
        )
        return {"c_index": 0, "auc": 0.5}

    all_risk_scores = np.concatenate(all_risk_scores).squeeze()
    all_times = np.concatenate(all_times).squeeze()
    all_events = np.concatenate(all_events).squeeze()

    log(
        verbosity,
        "Evaluation data statistics:\n"
        f"  Risk scores: shape={all_risk_scores.shape}, "
        f"range=[{all_risk_scores.min():.4f}, {all_risk_scores.max():.4f}]\n"
        f"  Survival times: shape={all_times.shape}, "
        f"range=[{all_times.min():.4f}, {all_times.max():.4f}]\n"
        f"  Event status: events={np.sum(all_events)}, "
        f"censored={len(all_events) - np.sum(all_events)}",
        min_level=2,
    )

    try:
        evaluator = SurvivalAUCEvaluator()
        results = evaluator.evaluate_model_performance(
            {
                "risk_scores": all_risk_scores,
                "times": all_times,
                "events": all_events,
            }
        )

        log(
            verbosity,
            "  Evaluation metrics:\n"
            f"    C-Index: {results.get('c_index', 0.5):.4f}\n"
            f"    Time-Dependent AUC: {results.get('time_dependent_auc', 0.5):.4f}",
            min_level=2,
        )

        if "time_dependent_auc" in results and "auc" not in results:
            results["auc"] = results["time_dependent_auc"]

        if return_predictions:
            results["predictions"] = {
                "patient_ids": all_patient_ids,
                "risk_scores": all_risk_scores,
                "survival_times": all_times,
                "events": all_events,
            }

        return results
    except Exception as e:
        log(verbosity, f"  Evaluation metrics calculation failed: {e}", min_level=0)
        return {
            "c_index": 0.5,
            "auc": 0.5,
            "time_dependent_auc": 0.5,
            "integrated_auc": 0.5,
            "standard_auc": 0.5,
            "time_specific_auc": {},
            "num_samples": len(all_risk_scores),
            "num_events": int(np.sum(all_events)),
        }


def _train_one_epoch_general(
    model,
    loader,
    optimizer,
    device,
    accumulation_steps,
    verbosity,
    task,
    pos_weight,
    use_amp,
    scaler,
):
    """Cox or BCE training, with optional CUDA autocast.

    Used for classification, and for survival only when ``--amp`` is on.
    The default survival path does not call this function.
    """
    from .loss import bce_logits_loss, cox_loss

    amp_enabled = bool(use_amp) and getattr(device, "type", None) == "cuda"
    if use_amp and not amp_enabled:
        log(
            verbosity,
            "AMP requested but CUDA is unavailable; training in full precision",
            min_level=0,
        )
    if amp_enabled and scaler is None:
        scaler = GradScaler()

    model.train()
    total_loss = 0.0
    valid_batches = 0
    optimizer.zero_grad()

    use_tqdm = verbosity >= 2
    iterator = tqdm(loader, desc="Training", leave=False) if use_tqdm else loader

    for i, batch_data in enumerate(iterator):
        if batch_data is None:
            continue

        graphs_batch = batch_data["graphs_batch"].to(device)
        clinical_features = batch_data["clinical_features"].to(device)
        if torch.isnan(clinical_features).any() or torch.isinf(clinical_features).any():
            log(verbosity, f"Warning: Batch {i} clinical_features has NaN/Inf", min_level=2)
            clinical_features = torch.nan_to_num(
                clinical_features, nan=0.0, posinf=1e6, neginf=-1e6
            )

        labels = time = event = None
        if task == "classification":
            labels = batch_data["label"].to(device)
            if torch.isnan(labels).any() or torch.isinf(labels).any():
                log(verbosity, f"Warning: Batch {i} label has NaN/Inf", min_level=2)
                labels = torch.nan_to_num(labels, nan=0.0, posinf=1.0, neginf=0.0)
        else:
            time = batch_data["time"].to(device)
            event = batch_data["event"].to(device)
            if torch.isnan(time).any() or torch.isinf(time).any():
                log(verbosity, f"Warning: Batch {i} time has NaN/Inf", min_level=2)
                time = torch.nan_to_num(time, nan=1.0, posinf=1e6, neginf=1.0)
            if torch.isnan(event).any() or torch.isinf(event).any():
                log(verbosity, f"Warning: Batch {i} event has NaN/Inf", min_level=2)
                event = torch.nan_to_num(event, nan=0.0, posinf=1.0, neginf=0.0)

        autocast_ctx = autocast() if amp_enabled else contextlib.nullcontext()
        with autocast_ctx:
            scores = model(graphs_batch, clinical_features)
            if task == "classification":
                loss = bce_logits_loss(scores, labels, pos_weight=pos_weight)
            else:
                loss = cox_loss(scores, time, event)

        if torch.isnan(scores).any():
            log(verbosity, f"Warning: NaN scores in batch {i}; skipping", min_level=2)
            continue
        if torch.isnan(loss) or torch.isinf(loss):
            log(verbosity, f"Warning: Batch {i} loss is NaN/Inf", min_level=2)
            continue
        if loss.item() <= 0:
            log(verbosity, f"Warning: Batch {i} loss is non-positive: {loss.item()}", min_level=3)
            continue

        loss = loss / accumulation_steps
        if amp_enabled:
            scaler.scale(loss).backward()
        else:
            loss.backward()
            _clip_gradients_inplace(model, verbosity, i)

        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
            if amp_enabled:
                _amp_optimizer_step(model, optimizer, scaler, verbosity)
            else:
                _optimizer_step_if_finite(model, optimizer, verbosity)

        total_loss += loss.item()
        valid_batches += 1
        if use_tqdm:
            iterator.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "avg_loss": f"{total_loss / max(valid_batches, 1):.4f}",
                }
            )

    avg_loss = total_loss / max(valid_batches, 1)
    log(
        verbosity,
        f"Training completed: Valid batches={valid_batches}, Average loss={avg_loss:.4f}",
        min_level=2,
    )
    return avg_loss


def _clip_gradients_inplace(model, verbosity, batch_index):
    """Match the survival loop: drop non-finite grads and clip the global norm."""
    total_norm = 0.0
    param_count = 0
    for param in model.parameters():
        if param.grad is None:
            continue
        param_norm = param.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
        param_count += 1
        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
            log(verbosity, "Warning: NaN/Inf gradients zeroed", min_level=2)
            param.grad.data.zero_()
    if param_count > 0:
        total_norm = total_norm ** 0.5
        max_grad_norm = 1.0
        if total_norm > max_grad_norm:
            log(
                verbosity,
                f"Batch {batch_index}: Gradient clipped, norm={total_norm:.4f}",
                min_level=3,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if batch_index % 10 == 0:
            log(
                verbosity,
                f"Batch {batch_index}: Grad={total_norm:.4f}",
                min_level=3,
            )


def _optimizer_step_if_finite(model, optimizer, verbosity):
    for param in model.parameters():
        if param.grad is not None and (
            torch.isnan(param.grad).any() or torch.isinf(param.grad).any()
        ):
            log(verbosity, "Warning: invalid grads before step; skip", min_level=2)
            optimizer.zero_grad()
            return
    optimizer.step()
    optimizer.zero_grad()


def _amp_optimizer_step(model, optimizer, scaler, verbosity):
    scaler.unscale_(optimizer)
    finite = True
    for param in model.parameters():
        if param.grad is not None and (
            torch.isnan(param.grad).any() or torch.isinf(param.grad).any()
        ):
            finite = False
            break
    if not finite:
        log(verbosity, "Warning: invalid grads before AMP step; skip", min_level=2)
        optimizer.zero_grad()
        scaler.update()
        return
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()


def _evaluate_classification(model, loader, device, return_predictions=False, verbosity: int = 1):
    """AUROC, AUPRC, and balanced accuracy. No C-index."""
    model.eval()
    all_logits = []
    all_labels = []
    all_patient_ids = []

    use_tqdm = verbosity >= 2
    iterator = tqdm(loader, desc="Evaluating", leave=False) if use_tqdm else loader

    with torch.no_grad():
        for batch_data in iterator:
            if batch_data is None:
                continue
            graphs_batch = batch_data["graphs_batch"].to(device)
            clinical_features = batch_data["clinical_features"].to(device)
            labels = batch_data["label"]
            if not torch.is_tensor(labels):
                labels = torch.tensor(labels, dtype=torch.float)

            if torch.isnan(clinical_features).any() or torch.isinf(clinical_features).any():
                log(verbosity, "Warning: clinical_features NaN/Inf in eval", min_level=2)
                clinical_features = torch.nan_to_num(
                    clinical_features, nan=0.0, posinf=1e6, neginf=-1e6
                )
            if torch.isnan(labels).any() or torch.isinf(labels).any():
                log(verbosity, "Warning: label NaN/Inf in eval", min_level=2)
                labels = torch.nan_to_num(labels, nan=0.0, posinf=1.0, neginf=0.0)

            logits = model(graphs_batch, clinical_features)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                log(verbosity, "Warning: non-finite logits in eval; replaced", min_level=2)
                logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)

            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
            if return_predictions and "patient_ids" in batch_data:
                all_patient_ids.extend(batch_data["patient_ids"])

    if not all_logits:
        log(verbosity, "Warning: no valid predictions during evaluation", min_level=0)
        return {"auroc": float("nan"), "auprc": float("nan"), "balanced_accuracy": float("nan")}

    logits = np.concatenate(all_logits).reshape(-1)
    labels = np.concatenate(all_labels).reshape(-1)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    results = classification_scores(labels, probabilities)
    log(
        verbosity,
        "  Classification metrics:\n"
        f"    AUROC: {results['auroc']:.4f}\n"
        f"    AUPRC: {results['auprc']:.4f}\n"
        f"    Balanced accuracy: {results['balanced_accuracy']:.4f}",
        min_level=2,
    )
    if return_predictions:
        results["predictions"] = {
            "patient_ids": all_patient_ids,
            "logits": logits,
            "probabilities": probabilities,
            "labels": labels,
        }
    return results
