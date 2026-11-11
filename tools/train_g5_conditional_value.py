#!/usr/bin/env python3
"""Calibrate trusted relations and train only a tiny head on detached G5 caches."""

import argparse
import itertools
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F


POOL_FIELDS = ("state", "boxes", "logits", "exists_logits", "score",
               "neighbor_indices", "neighbor_valid", "relation_logits")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sigmoid(value):
    return np.exp(-np.logaddexp(0, -np.asarray(value, dtype=np.float64)))


def calibrate_gate(cache_root, calibration_ids, min_precision=.95, min_edges=100, thresholds=None):
    """Choose a gate on training-side calibration images, including background edges."""
    thresholds = list(thresholds) if thresholds is not None else list(
        itertools.product((.25, .5, .75), (.02, .05, .1, .2), (.5, .75, .9)))
    counts = np.zeros((len(thresholds), 2), dtype=np.int64)
    eligible_count, ambiguous_count = 0, 0
    for image_id in calibration_ids:
        with np.load(Path(cache_root) / "cache" / f"{image_id}.npz", allow_pickle=False) as data:
            owner = data["owner"].astype(np.int64)
            neighbors = data["neighbor_indices"].astype(np.int64)
            valid = data["neighbor_valid"].astype(bool)
            valid &= neighbors != np.arange(len(owner))[:, None]
            ambiguity = (owner[:, None] == -2) | (owner[neighbors] == -2)
            ambiguous_count += int((valid & ambiguity).sum())
            eligible = valid & ~ambiguity
            eligible_count += int(eligible.sum())
            positive = ((owner[:, None] >= 0) & (owner[neighbors] >= 0)
                        & (owner[:, None] == owner[neighbors]))
            relation = _sigmoid(data["relation_logits"])
            existence = _sigmoid(data["exists_logits"])
            confidence = _sigmoid(data["logits"].max(-1))
        for index, (exists_min, class_min, relation_min) in enumerate(thresholds):
            trusted = (existence >= exists_min) & (confidence >= class_min)
            accepted = eligible & trusted[:, None] & trusted[neighbors] & (relation >= relation_min)
            counts[index, 0] += int((accepted & positive).sum())
            counts[index, 1] += int((accepted & ~positive).sum())
    trials, candidates = [], []
    for index, ((exists_min, class_min, relation_min), (tp, fp)) in enumerate(zip(thresholds, counts)):
        accepted = int(tp + fp)
        precision = float(tp / accepted) if accepted else None
        trial = {"exists_threshold": exists_min, "class_threshold": class_min,
                 "relation_threshold": relation_min, "accepted_edge_count": accepted,
                 "true_positive_count": int(tp), "false_positive_count": int(fp),
                 "precision": precision}
        trials.append(trial)
        if accepted >= min_edges and precision >= min_precision:
            candidates.append(index)
    best = max(candidates, key=lambda index: (trials[index]["true_positive_count"], -index)) if candidates else None
    selected = trials[best] if best is not None else None
    gate = {"enabled": selected is not None,
            "exists_threshold": selected["exists_threshold"] if selected else .75,
            "class_threshold": selected["class_threshold"] if selected else .2,
            "relation_threshold": selected["relation_threshold"] if selected else .9}
    report = {"image_ids": [int(i) for i in calibration_ids], "image_count": len(calibration_ids),
              "eligible_edge_count": eligible_count, "ambiguous_edge_count": ambiguous_count,
              "required_precision": min_precision, "minimum_accepted_edges": min_edges,
              "selection_rule": "Maximum true positives among qualifying gates; ties use grid order.",
              "negative_definition": "Any nonambiguous edge except two owned candidates of the same GT; includes background endpoints.",
              "selected_trial": selected, "gate": gate, "trials": trials,
              "fallback_reason": None if selected else "No gate met precision and support requirements; relation evidence disabled."}
    return gate, report


class CandidateCache(torch.utils.data.Dataset):
    def __init__(self, root, image_ids):
        self.root, self.image_ids = Path(root), image_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        with np.load(self.root / "cache" / f"{self.image_ids[index]}.npz", allow_pickle=False) as data:
            result = {key: torch.from_numpy(data[key].copy()) for key in (*POOL_FIELDS, "owner", "quality")}
        return result


def detached_pool(batch, device, fields=POOL_FIELDS):
    pool = {}
    for key in fields:
        dtype = torch.long if key == "neighbor_indices" else torch.bool if key == "neighbor_valid" else torch.float32
        pool[key] = batch[key].detach().to(device=device, dtype=dtype)
    return pool


def balanced_value_loss(prediction, target, owner):
    element = F.smooth_l1_loss(prediction, target.detach(), reduction="none", beta=.05)
    positive = (owner != -2) & (target > 0)
    zero = (owner != -2) & (target == 0)
    return .5 * ((element * positive).sum() / positive.sum().clamp_min(1)
                 + (element * zero).sum() / zero.sum().clamp_min(1))


def _core():
    try:
        from .analysis import g5_conditional_value as core
    except ImportError:
        from analysis import g5_conditional_value as core
    return core


@torch.no_grad()
def selected_mask(pool, head, gate, kind):
    mask = torch.zeros(pool["state"].shape[:2], dtype=torch.bool, device=pool["state"].device)
    if kind == "original":
        mask[:, :300] = True
    elif kind == "onpolicy":
        indices = _core().select_conditional_swaps(pool, head, gate, max_swaps=2)
        mask.scatter_(1, indices, True)
    elif kind != "empty":
        raise ValueError(f"Unknown selected set: {kind}")
    return mask


def _add_metrics(total, prediction, target, owner, loss):
    prediction, target = prediction.detach(), target.detach()
    total["loss_sum"] = total.get("loss_sum", 0.) + float(loss)
    total["batches"] = total.get("batches", 0) + 1
    for name, mask in (("positive", (owner != -2) & (target > 0)),
                       ("zero", (owner != -2) & (target == 0))):
        count = int(mask.sum())
        total[f"{name}_count"] = total.get(f"{name}_count", 0) + count
        total[f"{name}_prediction_sum"] = total.get(f"{name}_prediction_sum", 0.) + float(prediction[mask].sum())
        total[f"{name}_squared_error_sum"] = total.get(f"{name}_squared_error_sum", 0.) + float((prediction[mask] - target[mask]).square().sum())


def _finish_metrics(total):
    result = {"loss": total["loss_sum"] / total["batches"], "batches": total["batches"]}
    for name in ("positive", "zero"):
        count = total[f"{name}_count"]
        result[f"{name}_count"] = count
        result[f"{name}_prediction_mean"] = total[f"{name}_prediction_sum"] / count if count else None
        result[f"{name}_mse"] = total[f"{name}_squared_error_sum"] / count if count else None
    return result


@torch.no_grad()
def evaluate_head(head, loader, gate, device):
    core = _core()
    head.eval()
    totals = {kind: {} for kind in ("empty", "original", "onpolicy")}
    all_totals = {}
    for batch in loader:
        pool = detached_pool(batch, device)
        pool["effective_relation"] = core.trusted_relations(pool, gate)
        owner = batch["owner"].to(device=device, dtype=torch.long)
        quality = batch["quality"].to(device=device, dtype=torch.float32)
        for kind, total in totals.items():
            mask = selected_mask(pool, head, gate, kind)
            target = core.marginal_targets(owner, quality, mask)
            prediction = head(core.conditional_features(pool, mask))
            loss = balanced_value_loss(prediction, target, owner)
            _add_metrics(total, prediction, target, owner, loss)
            _add_metrics(all_totals, prediction, target, owner, loss)
    return {**_finish_metrics(all_totals), "sets": {kind: _finish_metrics(total) for kind, total in totals.items()}}


def train_head(args, split):
    core = _core()
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(args.device)
    gate = json.loads((args.output_dir / "gate.json").read_text())
    if not gate.get("enabled", False):
        raise RuntimeError("Cannot train conditional value head: trusted relation gate is disabled, "
                           "so its selected-set relation context would be identically zero.")
    head = core.ConditionalValueHead().to(device)
    initial = torch.load(args.cache_root / "initial_head.pth", map_location=device, weights_only=True)
    head.net.load_state_dict(initial, strict=True)
    parameter_count = sum(parameter.numel() for parameter in head.parameters())
    if parameter_count != 1153:
        raise RuntimeError(f"Expected 1153 trainable head parameters, got {parameter_count}")
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(0)
    kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers, "drop_last": False,
              "persistent_workers": args.num_workers > 0, "pin_memory": device.type == "cuda"}
    fit_loader = torch.utils.data.DataLoader(CandidateCache(args.cache_root, split["fit_ids"]),
                                           shuffle=True, generator=generator, **kwargs)
    calibration_loader = torch.utils.data.DataLoader(CandidateCache(args.cache_root, split["calibration_ids"]),
                                                   shuffle=False, **kwargs)
    protocol = {"seed": 0, "epochs": args.epochs, "batch_size": args.batch_size,
                "learning_rate": 1e-3, "weight_decay": 1e-4, "optimizer": "AdamW",
                "loss": "half positive-value mean plus half zero-value mean SmoothL1(beta=0.05); ambiguity ignored",
                "fit_images": len(split["fit_ids"]), "calibration_images": len(split["calibration_ids"]),
                "trainable_parameters": parameter_count, "detector_parameters_loaded": 0,
                "input_features_detached": True, "formal_validation_used_for_training": False,
                "train_set_schedule": "empty, original Top300, current-policy max2 swaps, cycling by optimizer step",
                "checkpoint_selection": "lowest calibration loss across empty/original/current-policy sets among trained epochs"}
    print(f"Training only {parameter_count} parameters from detached caches; gate={gate}", flush=True)
    history = {"protocol": protocol, "gate": gate,
               "initial_calibration": evaluate_head(head, calibration_loader, gate, device), "epochs": []}
    write_json(args.output_dir / "history.json", history)
    best_loss, updates, first_update = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        head.train()
        total = {}
        kinds = {"empty": 0, "original": 0, "onpolicy": 0}
        for batch in fit_loader:
            pool = detached_pool(batch, device)
            pool["effective_relation"] = core.trusted_relations(pool, gate)
            if any(value.requires_grad for value in pool.values()):
                raise RuntimeError("Cached pool must not carry gradients")
            owner = batch["owner"].to(device=device, dtype=torch.long)
            quality = batch["quality"].to(device=device, dtype=torch.float32)
            kind = ("empty", "original", "onpolicy")[updates % 3]
            kinds[kind] += len(owner)
            mask = selected_mask(pool, head, gate, kind)
            target = core.marginal_targets(owner, quality, mask)
            prediction = head(core.conditional_features(pool, mask))
            loss = balanced_value_loss(prediction, target, owner)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite value-head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradients = [parameter.grad for parameter in head.parameters() if parameter.grad is not None]
            if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise RuntimeError("Nonfinite value-head gradient")
            if first_update is None:
                before = {key: value.detach().clone() for key, value in head.state_dict().items()}
                gradient_norm = float(sum(gradient.square().sum() for gradient in gradients).sqrt())
            optimizer.step()
            updates += 1
            if first_update is None:
                change = float(sum((value - before[key]).abs().sum() for key, value in head.state_dict().items()))
                if not gradient_norm > 0 or not change > 0:
                    raise RuntimeError("Value-head first update did not change parameters")
                first_update = {"gradient_norm": gradient_norm, "absolute_parameter_change": change,
                                "trainable_parameters": parameter_count, "cached_inputs_have_gradients": False}
                write_json(args.output_dir / "first_update.json", first_update)
            _add_metrics(total, prediction, target, owner, loss)
            if updates % 50 == 0:
                print(f"epoch={epoch} update={updates} set={kind} loss={float(loss):.6f}", flush=True)
        calibration = evaluate_head(head, calibration_loader, gate, device)
        record = {"epoch": epoch, "optimizer_updates": updates, "training": _finish_metrics(total),
                  "training_set_image_counts": kinds, "calibration": calibration}
        history["epochs"].append(record)
        if calibration["loss"] < best_loss:
            best_loss = calibration["loss"]
            checkpoint = {"state_dict": head.state_dict(), "gate": gate, "protocol": protocol,
                          "epoch": epoch, "optimizer_updates": updates, "calibration_metrics": calibration}
            temporary = args.output_dir / "best.pth.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output_dir / "best.pth")
            history["best_epoch"] = epoch
            history["best_calibration_loss"] = best_loss
        write_json(args.output_dir / "history.json", history)
        print(f"epoch={epoch} train_loss={record['training']['loss']:.6f} "
              f"calibration_loss={calibration['loss']:.6f} best_epoch={history['best_epoch']}", flush=True)
    return {"epochs_completed": args.epochs, "optimizer_updates": updates, "best_epoch": history["best_epoch"],
            "best_calibration_loss": best_loss, "trainable_parameters": parameter_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("calibrate", "train"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive; num-workers must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.cache_root / "split.json").read_text())
    fit, calibration = split["fit_ids"], split["calibration_ids"]
    if not fit or not calibration or len(set(fit + calibration)) != len(fit) + len(calibration):
        raise RuntimeError("Fit/calibration image lists must be nonempty, unique, and disjoint")
    status_path = args.output_dir / f"{args.phase}_status.json"
    status = {"status": "running", "phase": args.phase}
    write_json(status_path, status)
    started = time.perf_counter()
    try:
        if args.phase == "calibrate":
            gate, report = calibrate_gate(args.cache_root, calibration)
            write_json(args.output_dir / "gate.json", gate)
            write_json(args.output_dir / "calibration.json", report)
            result = {"gate": gate, "selected_trial": report["selected_trial"]}
            print(json.dumps(result), flush=True)
        else:
            result = train_head(args, split)
        status.update(status="completed", result=result)
    except BaseException as error:
        status.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        write_json(status_path, status)


if __name__ == "__main__":
    main()
