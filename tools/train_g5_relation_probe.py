#!/usr/bin/env python3
"""Train only the frozen-cache relation MLP under two supervision definitions."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F


POOL_FIELDS = ("state", "boxes", "logits", "exists_logits", "neighbor_indices", "neighbor_valid")
REFERENCE_GATE = {"reference_exists_threshold": .5, "reference_class_threshold": .05}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _core():
    try:
        from .analysis import g5_relation_probe
    except ImportError:
        from analysis import g5_relation_probe
    return g5_relation_probe


def detached_pool(batch, device, fields=POOL_FIELDS):
    return {key: batch[key].detach().to(device=device, dtype=(torch.long if key == "neighbor_indices"
            else torch.bool if key == "neighbor_valid" else torch.float32)) for key in fields}


@torch.no_grad()
def edge_groups(owner, neighbors, valid, revised):
    """0 same FG, 1 different FG, 2 FG/BG, 3 BG/BG, -1 unknown/invalid."""
    batch, count = owner.shape
    indices = neighbors.masked_fill(~valid, 0)
    other = owner.gather(1, indices.reshape(batch, -1)).reshape_as(indices)
    own = owner[..., None]
    valid = valid & (indices != torch.arange(count, device=owner.device)[None, :, None])
    groups = torch.full_like(neighbors, -1)
    both_foreground = valid & (own >= 0) & (other >= 0)
    groups[both_foreground & (own == other)] = 0
    groups[both_foreground & (own != other)] = 1
    if revised:
        groups[valid & (((own >= 0) & (other == -1)) | ((own == -1) & (other >= 0)))] = 2
        groups[valid & (own == -1) & (other == -1)] = 3
    return groups


def balanced_relation_loss(logits, owner, neighbors, valid, revised, num_queries=300):
    groups = edge_groups(owner, neighbors, valid, revised)
    element = F.binary_cross_entropy_with_logits(logits, (groups == 0).float(), reduction="none")
    weights = torch.empty_like(owner, dtype=logits.dtype)
    for row in range(len(owner)):
        _, inverse, counts = torch.unique(owner[row], return_inverse=True, return_counts=True)
        weights[row] = counts[inverse].to(logits.dtype).reciprocal()
    weights = weights[..., None]
    decision = (torch.arange(owner.shape[1], device=owner.device)[None, :, None] >= num_queries) & (neighbors < num_queries)
    means, present = [], []
    for group in range(4 if revised else 2):
        values, flags = [], []
        for context in (decision, ~decision):
            weight = weights * ((groups == group) & context)
            denominator = weight.sum()
            values.append((element * weight).sum() / denominator.clamp_min(1e-8))
            flags.append((denominator > 0).to(logits.dtype))
        active = torch.stack(flags).sum()
        means.append(torch.stack(values).sum() / active.clamp_min(1))
        present.append((active > 0).to(logits.dtype))
    negative = torch.stack(means[1:]).sum() / torch.stack(present[1:]).sum().clamp_min(1)
    return .5 * (means[0] + negative)


def _ranked_groups(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    if len(scores) != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Expected equally sized finite scores and binary labels")
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    if not len(scores):
        return np.array([]), np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    endpoints = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), len(scores) - 1]
    return ordered_scores[endpoints], np.cumsum(ordered_labels, dtype=np.int64)[endpoints], endpoints + 1


def ranking_metrics(scores, labels):
    labels = np.asarray(labels, dtype=bool)
    thresholds, tp, accepted = _ranked_groups(scores, labels)
    positives = int(labels.sum())
    precision = tp / accepted if len(accepted) else np.array([])
    ap = float((np.diff(np.r_[0, tp]) * precision).sum() / positives) if positives else None
    return {"edge_count": len(labels), "positive_count": positives,
            "negative_count": len(labels) - positives, "average_precision": ap}


def calibrate_threshold(scores, labels, min_precision=.95, min_edges=100):
    labels = np.asarray(labels, dtype=bool)
    thresholds, tp, accepted = _ranked_groups(scores, labels)
    eligible = (accepted >= min_edges) & (tp / accepted >= min_precision)
    choices = np.flatnonzero(eligible)
    # Thresholds are descending: the first tie is the more conservative threshold.
    best = int(choices[np.argmax(tp[choices])]) if len(choices) else None
    gate = {"enabled": best is not None, "relation_threshold": float(thresholds[best]) if best is not None else 1., **REFERENCE_GATE}
    positives = int(labels.sum())
    details = {"required_precision": min_precision, "minimum_accepted_edges": min_edges,
               "known_edge_count": len(labels), "positive_count": positives,
               "accepted_edge_count": int(accepted[best]) if best is not None else 0,
               "true_positive_count": int(tp[best]) if best is not None else 0,
               "false_positive_count": int(accepted[best] - tp[best]) if best is not None else 0,
               "precision": float(tp[best] / accepted[best]) if best is not None else None,
               "recall": float(tp[best] / positives) if best is not None and positives else 0.,
               "fallback_reason": None if best is not None else "No threshold met precision and support requirements."}
    return gate, details


class RelationCache(torch.utils.data.Dataset):
    def __init__(self, root, label_root, image_ids):
        self.root, self.label_root, self.image_ids = Path(root), Path(label_root), image_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        with np.load(self.root / "cache" / f"{image_id}.npz", allow_pickle=False) as data:
            result = {key: torch.from_numpy(data[key].copy()) for key in POOL_FIELDS}
            result["original_owner"] = torch.from_numpy(data["owner"].copy())
        with np.load(self.label_root / "train" / f"{image_id}.npz", allow_pickle=False) as data:
            result["relation_owner"] = torch.from_numpy(data["relation_owner"].copy())
        return result


@torch.no_grad()
def evaluate_head(head, loader, device):
    """Evaluate every variant with the same revised known/unknown definition."""
    head.eval()
    scores, groups, decisions, references = [], [], [], []
    losses = []
    for batch in loader:
        pool = detached_pool(batch, device)
        owner = batch["relation_owner"].to(device=device, dtype=torch.long)
        neighbors, valid = pool["neighbor_indices"], pool["neighbor_valid"]
        logits = head(pool)
        losses.append(float(balanced_relation_loss(logits, owner, neighbors, valid, True)))
        kinds = edge_groups(owner, neighbors, valid, True)
        count = owner.shape[1]
        valid = valid & (neighbors != torch.arange(count, device=device)[None, :, None])
        reference = _core().reference_trust(pool, REFERENCE_GATE)
        reference = reference.gather(1, neighbors.masked_fill(~valid, 0).reshape(len(owner), -1)).reshape_as(neighbors)
        decision = (torch.arange(count, device=device)[None, :, None] >= 300) & (neighbors < 300)
        scores.append(logits.sigmoid()[valid].cpu().numpy())
        groups.append(kinds[valid].cpu().numpy().astype(np.int8))
        decisions.append(decision.expand_as(valid)[valid].cpu().numpy())
        references.append(reference[valid].cpu().numpy())
    scores, groups = np.concatenate(scores), np.concatenate(groups)
    decisions, references = np.concatenate(decisions), np.concatenate(references)
    known, positive = groups >= 0, groups == 0
    calibration_mask = known & decisions & references
    gate, operating = calibrate_threshold(scores[calibration_mask], positive[calibration_mask])
    masks = {"all": np.ones(len(scores), dtype=bool), "decision": decisions,
             "decision_trusted_reference": decisions & references}
    subsets = {}
    for name, subset in masks.items():
        labeled = subset & known
        metrics = ranking_metrics(scores[labeled], positive[labeled])
        metrics["unknown_count"] = int((subset & ~known).sum())
        metrics["thresholds"] = {}
        for threshold in (.5, .75, .9, .95):
            accepted = labeled & (scores >= threshold)
            tp, fp = int((accepted & positive).sum()), int((accepted & ~positive).sum())
            negatives = metrics["negative_count"]
            metrics["thresholds"][str(threshold)] = {
                "true_positive_count": tp, "false_positive_count": fp,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / metrics["positive_count"] if metrics["positive_count"] else None,
                "false_positive_rate": fp / negatives if negatives else None}
        accepted = subset & references & (scores >= gate["relation_threshold"]) & gate["enabled"]
        metrics["operating_unknown_accepted_count"] = int((accepted & ~known).sum())
        metrics["operating_known_accepted_count"] = int((accepted & known).sum())
        subsets[name] = metrics
    return {"loss": float(np.mean(losses)), "gate": gate, "operating_point": operating,
            "subsets": subsets, "evaluation_label_definition": "same revised owner labels for every head; no resampling",
            "checkpoint_score": [operating["recall"], subsets["decision"]["average_precision"] or 0.]}


def new_head(initial_path, device):
    head = _core().RelationProbeHead().to(device)
    initial = torch.load(initial_path, map_location=device, weights_only=True)
    head.net.load_state_dict(initial, strict=True)
    if sum(p.numel() for p in head.parameters()) != 2241:
        raise RuntimeError("Expected 2241 relation-head parameters")
    return head


def save_head(directory, head, metrics, epoch, protocol, updates):
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "gate.json", metrics["gate"])
    checkpoint = {"state_dict": head.state_dict(), "gate": metrics["gate"], "epoch": epoch,
                  "protocol": protocol, "calibration": metrics, "optimizer_updates": updates}
    temporary = directory / "best.pth.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(directory / "best.pth")


def run(args, status):
    split = json.loads((args.cache_root / "split.json").read_text())
    fit, calibration = split["fit_ids"], split["calibration_ids"]
    if not fit or not calibration or len(set(fit + calibration)) != len(fit) + len(calibration):
        raise RuntimeError("Fit/calibration split must be nonempty, unique and disjoint")
    device = torch.device(args.device)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         persistent_workers=args.num_workers > 0, pin_memory=device.type == "cuda", drop_last=False)
    calibration_loader = torch.utils.data.DataLoader(RelationCache(args.cache_root, args.labels_root, calibration),
                                                    shuffle=False, **loader_kwargs)
    protocol = {"epochs": args.epochs, "seed": 0, "batch_size": args.batch_size, "learning_rate": .001,
                "weight_decay": .0001, "optimizer": "AdamW", "precision": "float32",
                "fit_images": len(fit), "calibration_images": len(calibration),
                "trainable_parameters": 2241, "detector_parameters_loaded": 0, "cache_inputs_detached": True,
                "formal_validation_used": False, "reference_gate": REFERENCE_GATE,
                "best_selection": "largest decision recall@95 precision with >=100 accepted; then decision PR AP",
                "loss": "half positive and half negative; negative semantic types balanced; anchor GT/bg and decision/other balanced",
                "initial_head": str(args.initial_head.resolve())}
    torch.manual_seed(0)
    head = new_head(args.initial_head, device)
    original_metrics = evaluate_head(head, calibration_loader, device)
    save_head(args.output_dir / "original", head, original_metrics, 0, protocol, 0)
    write_json(args.output_dir / "original" / "calibration.json", original_metrics)
    summary = {"protocol": protocol, "original": original_metrics, "variants": {}}
    write_json(args.output_dir / "summary.json", summary)
    print(f"Original relation head: {original_metrics['operating_point']}", flush=True)
    del head
    for variant in ("old_supervision", "revised_supervision"):
        torch.manual_seed(0)
        np.random.seed(0)
        head = new_head(args.initial_head, device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
        generator = torch.Generator().manual_seed(0)
        fit_loader = torch.utils.data.DataLoader(RelationCache(args.cache_root, args.labels_root, fit),
                                                shuffle=True, generator=generator, **loader_kwargs)
        directory = args.output_dir / variant
        directory.mkdir(exist_ok=True)
        history = {"protocol": protocol, "variant": variant, "initial_calibration": original_metrics, "epochs": []}
        best_score, updates = None, 0
        first_update = None
        for epoch in range(1, args.epochs + 1):
            head.train()
            total_loss, batches = 0., 0
            for batch in fit_loader:
                pool = detached_pool(batch, device)
                if any(value.requires_grad for value in pool.values()):
                    raise RuntimeError("Cached inputs must be detached")
                revised = variant == "revised_supervision"
                owner = batch["relation_owner" if revised else "original_owner"].to(device=device, dtype=torch.long)
                logits = head(pool)
                loss = balanced_relation_loss(logits, owner, pool["neighbor_indices"], pool["neighbor_valid"], revised)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite relation loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients = [p.grad for p in head.parameters() if p.grad is not None]
                if not all(bool(torch.isfinite(g).all()) for g in gradients):
                    raise RuntimeError("Nonfinite relation gradient")
                if first_update is None:
                    before = {key: value.detach().clone() for key, value in head.state_dict().items()}
                    norm = float(sum(g.square().sum() for g in gradients).sqrt())
                optimizer.step()
                updates += 1
                if first_update is None:
                    change = float(sum((value - before[key]).abs().sum() for key, value in head.state_dict().items()))
                    if norm <= 0 or change <= 0:
                        raise RuntimeError("First relation-head update had no gradient/change")
                    first_update = {"gradient_norm": norm, "absolute_parameter_change": change,
                                    "trainable_parameters": 2241, "cached_inputs_have_gradients": False}
                    write_json(directory / "first_update.json", first_update)
                total_loss += float(loss)
                batches += 1
                if updates % 50 == 0:
                    print(f"{variant} epoch={epoch} update={updates} loss={float(loss):.6f}", flush=True)
            metrics = evaluate_head(head, calibration_loader, device)
            record = {"epoch": epoch, "optimizer_updates": updates, "training_loss": total_loss / batches,
                      "calibration": metrics}
            history["epochs"].append(record)
            score = tuple(metrics["checkpoint_score"])
            if best_score is None or score > best_score:
                best_score = score
                save_head(directory, head, metrics, epoch, {**protocol, "variant": variant}, updates)
                history.update(best_epoch=epoch, best_score=list(score))
            write_json(directory / "history.json", history)
            status.update(variant=variant, epoch=epoch, optimizer_updates=updates)
            write_json(args.output_dir / "status.json", status)
            print(f"{variant} epoch={epoch} train_loss={record['training_loss']:.6f} "
                  f"recall95={score[0]:.6f} decision_AP={score[1]:.6f} best={history['best_epoch']}", flush=True)
        summary["variants"][variant] = {"best_epoch": history["best_epoch"], "best_score": history["best_score"],
                                        "optimizer_updates": updates, "first_update": first_update}
        write_json(args.output_dir / "summary.json", summary)
        del head, optimizer, fit_loader
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--initial-head", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("epochs/batch-size must be positive and num-workers nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    status = {"status": "running"}
    write_json(args.output_dir / "status.json", status)
    try:
        run(args, status)
        status.update(status="completed")
    except BaseException as error:
        status.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        write_json(args.output_dir / "status.json", status)


if __name__ == "__main__":
    main()
