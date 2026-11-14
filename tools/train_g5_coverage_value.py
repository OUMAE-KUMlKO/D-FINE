#!/usr/bin/env python3
"""Train a 1,153-parameter exchange head against distinct geometric GT coverage."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F


POOL_FIELDS = ("state", "boxes", "logits", "exists_logits", "neighbor_indices", "neighbor_valid")
MARGINS = (0., .05, .1, .2, .4, .8)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _core():
    try:
        from .analysis import g5_coverage_value as core
    except ImportError:
        from analysis import g5_coverage_value as core
    return core


def _set_core():
    try:
        from .analysis import g5_set_coverage as core
    except ImportError:
        from analysis import g5_set_coverage as core
    return core


def _relation_class():
    try:
        from .analysis.g5_relation_probe import RelationProbeHead
    except ImportError:
        from analysis.g5_relation_probe import RelationProbeHead
    return RelationProbeHead


class CoverageCache(torch.utils.data.Dataset):
    def __init__(self, root, labels_root, image_ids, coverage_labels_root=None, coverage_target="owner"):
        self.root, self.labels_root, self.image_ids = Path(root), Path(labels_root), image_ids
        self.coverage_labels_root = Path(coverage_labels_root) if coverage_labels_root is not None else None
        if coverage_target not in ("owner", "nearest_utility", "union_utility"):
            raise ValueError(f"Unknown coverage target: {coverage_target}")
        if coverage_target != "owner" and coverage_labels_root is None:
            raise ValueError("Set utility targets require coverage-labels-root ignore sidecars")
        self.coverage_target = coverage_target

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        with np.load(self.root / "cache" / f"{image_id}.npz", allow_pickle=False) as data:
            result = {key: torch.from_numpy(data[key].copy()) for key in POOL_FIELDS}
            gt = torch.from_numpy(data["gt_boxes"].copy()).float()
        owner = _core().coverage_owner(result["boxes"].float(), gt, threshold=.5)
        result["coverage_owner"] = owner
        if self.coverage_target != "owner":
            core = _set_core()
            result["union_utility"] = core.coverage_utility(result["boxes"].float(), gt, definition="union")
            result["coverage_utility"] = (result["union_utility"] if self.coverage_target == "union_utility"
                else core.coverage_utility(result["boxes"].float(), gt, definition="nearest"))
        if self.coverage_labels_root is None:
            with np.load(self.labels_root / f"{image_id}.npz", allow_pickle=False) as data:
                relation_owner = torch.from_numpy(data["relation_owner"].copy()).long()
            result["loss_valid"] = (relation_owner != -2) | (owner >= 0)
        else:
            with np.load(self.coverage_labels_root / f"{image_id}.npz", allow_pickle=False) as data:
                ignored_overlap = torch.from_numpy(data["ignored_overlap"].copy()).bool()
            if ignored_overlap.shape != owner.shape:
                raise ValueError(f"ignored_overlap shape {tuple(ignored_overlap.shape)} must match coverage owner shape {tuple(owner.shape)}")
            result["loss_valid"] = (owner >= 0) | ~ignored_overlap
        return result


def coverage_collate(samples):
    """Pad only variable GT axes; padded utility columns have zero contribution."""
    if "coverage_utility" not in samples[0]:
        return torch.utils.data.default_collate(samples)
    utility_keys = ("coverage_utility", "union_utility")
    count = max(sample["coverage_utility"].shape[-1] for sample in samples)
    batch = torch.utils.data.default_collate([
        {key: value for key, value in sample.items() if key not in utility_keys} for sample in samples])
    for key in utility_keys:
        batch[key] = torch.stack([F.pad(sample[key], (0, count - sample[key].shape[-1])) for sample in samples])
    return batch


def detached_pool(batch, device):
    return {key: batch[key].detach().to(device=device, dtype=(torch.long if key == "neighbor_indices"
            else torch.bool if key == "neighbor_valid" else torch.float32)) for key in POOL_FIELDS}


def balanced_gain_loss(prediction, target, valid, group_target=None):
    """One regression objective, equal weight for each present sign group."""
    element = F.smooth_l1_loss(prediction, target.detach(), reduction="none", beta=.1)
    means, active = [], []
    grouping = target if group_target is None else group_target
    for group in (grouping > 0, grouping == 0, grouping < 0):
        mask = valid & group
        count = mask.sum()
        means.append((element * mask).sum() / count.clamp_min(1))
        active.append((count > 0).to(element.dtype))
    return torch.stack(means).sum() / torch.stack(active).sum().clamp_min(1)


def direct_marginal_loss(logits, target, valid):
    """Natural-frequency BCE over known candidates, without class/group weights."""
    element = F.binary_cross_entropy_with_logits(logits, target.detach().float(), reduction="none")
    return (element * valid).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def sample_exchange_proposals(scores, selected, redundant, owner, utility=None):
    """Mix predicted and random old slots, and predicted/novel/random new slots.

    GT is used only for supervised proposal sampling here, never by inference.
    Padding is marked invalid and cannot contribute to the regression loss.
    """
    batch = len(scores)
    old = torch.zeros(batch, 8, dtype=torch.long, device=scores.device)
    new = torch.zeros(batch, 32, dtype=torch.long, device=scores.device)
    old_valid, new_valid = torch.zeros_like(old, dtype=torch.bool), torch.zeros_like(new, dtype=torch.bool)
    for row in range(batch):
        owners = owner[row].tolist()
        eligible = (selected[row] & redundant[row]).nonzero(as_tuple=True)[0]
        ranked = eligible[scores[row, eligible].argsort(stable=True)]
        chosen_old = ranked[:4].tolist()
        rest = ranked[4:]
        chosen_old.extend(rest[torch.randperm(len(rest), device=rest.device)[:4]].tolist())
        old[row, :len(chosen_old)] = torch.tensor(chosen_old, device=old.device)
        old_valid[row, :len(chosen_old)] = True

        outside = (~selected[row]).nonzero(as_tuple=True)[0]
        outside_list = outside.tolist()
        ranked = outside[scores[row, outside].argsort(descending=True, stable=True)]
        chosen_new = ranked[:16].tolist()
        chosen_set = set(chosen_new)
        if utility is None:
            covered = {owners[index] for index in selected[row].nonzero(as_tuple=True)[0].tolist()
                       if owners[index] >= 0}
            novel = [index for index in outside_list
                     if index not in chosen_set and owners[index] >= 0
                     and owners[index] not in covered]
            novel_groups = None
        else:
            primary = utility[row] >= 1
            uncovered = ~primary[selected[row]].any(0)
            candidate_indices, gt_indices = (primary & uncovered[None]).nonzero(as_tuple=True)
            novel_groups = {}
            for index, group in zip(candidate_indices.tolist(), gt_indices.tolist()):
                novel_groups.setdefault(index, set()).add(group)
            novel = [index for index in outside_list if index not in chosen_set and index in novel_groups]
        if novel:
            novel = [novel[index] for index in torch.randperm(len(novel)).tolist()]
        seen_gt = ({owners[index] for index in chosen_new if owners[index] >= 0} if novel_groups is None
                   else set().union(*(novel_groups.get(index, set()) for index in chosen_new)))
        positives = []
        for index in novel:
            groups = {owners[index]} if novel_groups is None else novel_groups[index]
            if groups - seen_gt:
                positives.append(index)
                seen_gt.update(groups)
            if len(positives) == 8:
                break
        for index in novel:
            if len(positives) == 8:
                break
            if index not in positives:
                positives.append(index)
        chosen_new.extend(positives)
        chosen_set.update(positives)
        remaining = [index for index in outside_list if index not in chosen_set]
        random_order = torch.randperm(len(remaining)).tolist()
        chosen_new.extend(remaining[index] for index in random_order[:32 - len(chosen_new)])
        new[row, :len(chosen_new)] = torch.tensor(chosen_new, device=new.device)
        new_valid[row, :len(chosen_new)] = True
    return old, old_valid, new, new_valid


def exchange_batch(head, pool, selected, owner, loss_valid, utility=None):
    """Predict both sides of each swap under the identical remaining set."""
    core = _core()
    with torch.no_grad():
        scores = head(core.coverage_features(pool, selected))
        redundant = core.redundant_candidates(pool, selected)
        old, old_valid, new, new_valid = sample_exchange_proposals(scores, selected, redundant, owner, utility=utility)
        remaining = selected[:, None].expand(-1, old.shape[1], -1).clone()
        remaining.scatter_(2, old[..., None], False)
        values = (core.coverage_values(owner, remaining) if utility is None
                  else _set_core().marginal_values(utility, remaining)).float()
        target = values.gather(2, new[:, None].expand(-1, old.shape[1], -1)) - values.gather(2, old[..., None])
        valid = (old_valid[..., None] & new_valid[:, None]
                 & loss_valid.gather(1, old)[..., None] & loss_valid.gather(1, new)[:, None])
    predicted = head(core.coverage_features(pool, remaining))
    gain = predicted.gather(2, new[:, None].expand(-1, old.shape[1], -1)) - predicted.gather(2, old[..., None])
    return gain, target, valid


def training_batch(head, pool, selected, owner, loss_valid, objective="pair", utility=None):
    if objective == "pair":
        if utility is None:
            prediction, target, valid = exchange_batch(head, pool, selected, owner, loss_valid)
        else:
            prediction, target, valid = exchange_batch(head, pool, selected, owner, loss_valid, utility=utility)
        return prediction, target, valid, balanced_gain_loss(prediction, target, valid,
            group_target=target.round() if utility is not None else None)
    if utility is not None:
        raise ValueError("Set utility targets require the pair objective")
    if objective == "direct_marginal":
        core = _core()
        target = core.coverage_values(owner, selected).float()
        logits = head.net(core.coverage_features(pool, selected)).squeeze(-1)
        return logits.sigmoid(), target, loss_valid, direct_marginal_loss(logits, target, loss_valid)
    raise ValueError(f"Unknown training objective: {objective}")


def choose_policy(trials):
    best = max(trials, key=lambda trial: (trial["net"], -trial["lost"], -trial["swaps"]))
    enabled = best["net"] > 0
    policy = {"enabled": enabled, "margin": best["margin"], "max_swaps": 8,
              "remove_candidates": 8, "incoming_candidates": 32}
    selected = dict(best)
    if not enabled:
        for key in ("gained", "lost", "net", "swaps", "images_changed", "images_net_positive", "images_net_negative"):
            selected[key] = 0
        if "original_covered" in selected:
            selected["selected_covered"] = selected["original_covered"]
    return {"policy": policy, "selected_metrics": selected, "best_raw_trial": best,
            "raw_margin_zero": next(trial for trial in trials if trial["margin"] == 0),
            "checkpoint_score": [best["net"], -best["lost"], -best["swaps"]], "trials": trials,
            "fallback_reason": None if enabled else "No strictly positive calibration net coverage; keep original Top300."}


@torch.no_grad()
def calibrate_policy(head, loader, relation_head, relation_gate, device, num_queries=300, coverage_target="owner"):
    core = _core()
    head.eval()
    trials = [{"margin": margin, **{key: 0 for key in (
        "gained", "lost", "net", "original_covered", "selected_covered", "swaps", "image_count",
        "images_changed", "images_net_positive", "images_net_negative")}} for margin in MARGINS]
    for batch in loader:
        pool = core.prepare_coverage_pool(detached_pool(batch, device), relation_head, relation_gate)
        owner = batch["coverage_owner"].to(device=device, dtype=torch.long)
        union_utility = (batch["union_utility"].to(device=device, dtype=torch.float32)
                         if coverage_target != "owner" else None)
        for trial in trials:
            policy = {"enabled": True, "margin": trial["margin"], "max_swaps": 8,
                      "remove_candidates": 8, "incoming_candidates": 32}
            selected = core.select_coverage_swaps(pool, head, policy, num_queries=num_queries)
            change = (core.coverage_change(owner, selected, num_queries=num_queries) if union_utility is None
                      else _set_core().coverage_change(union_utility, selected, num_queries=num_queries))
            for key in ("gained", "lost", "net", "original_covered", "selected_covered"):
                trial[key] += int(change[key].sum())
            replacements = (selected >= num_queries).sum(1)
            trial["swaps"] += int(replacements.sum())
            trial["image_count"] += len(owner)
            trial["images_changed"] += int((replacements > 0).sum())
            trial["images_net_positive"] += int((change["net"] > 0).sum())
            trial["images_net_negative"] += int((change["net"] < 0).sum())
    return choose_policy(trials)


def _gain_statistics(prediction, target, valid, total, group_target=None):
    grouping = target if group_target is None else group_target
    for name, mask in (("positive", grouping > 0), ("zero", grouping == 0), ("negative", grouping < 0)):
        group = mask & valid
        total[f"{name}_pairs"] += int(group.sum())
        total[f"{name}_squared_error"] += float((prediction.detach()[group] - target[group]).square().sum())


def run(args, status):
    core = _core()
    objective = getattr(args, "objective", "pair")
    initial_value_checkpoint = getattr(args, "initial_value_checkpoint", None)
    coverage_labels_root = getattr(args, "coverage_labels_root", None)
    coverage_target = getattr(args, "coverage_target", "owner")
    if coverage_target not in ("owner", "nearest_utility", "union_utility"):
        raise ValueError(f"Unknown coverage target: {coverage_target}")
    if coverage_target != "owner" and (coverage_labels_root is None or objective != "pair"):
        raise ValueError("Set utility targets require coverage-labels-root and objective=pair")
    split = json.loads((args.cache_root / "split.json").read_text())
    fit, calibration = split["fit_ids"], split["calibration_ids"]
    if not fit or not calibration or len(set(fit + calibration)) != len(fit) + len(calibration):
        raise RuntimeError("Fit/calibration IDs must be nonempty, unique, and disjoint")
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(args.device)
    relation_checkpoint = torch.load(args.relation_checkpoint, map_location=device, weights_only=False)
    relation_head = _relation_class()().to(device)
    relation_head.load_state_dict(relation_checkpoint["state_dict"], strict=True)
    relation_head.eval().requires_grad_(False)
    relation_gate = relation_checkpoint["gate"]
    if not relation_gate.get("enabled", False):
        raise RuntimeError("Frozen relation gate must be enabled to identify removable redundant slots")
    relation_before = {key: value.detach().clone() for key, value in relation_head.state_dict().items()}
    head = (core.CoverageValueHead() if coverage_target == "owner" else _set_core().SetCoverageValueHead()).to(device)
    if initial_value_checkpoint is None:
        initial_path = args.cache_root / "initial_head.pth"
        head.net.load_state_dict(torch.load(initial_path, map_location=device, weights_only=True), strict=True)
    else:
        initial_path = Path(initial_value_checkpoint)
        initial = torch.load(initial_path, map_location=device, weights_only=False)
        head.load_state_dict(initial["state_dict"], strict=True)
    parameter_count = sum(parameter.numel() for parameter in head.parameters())
    if parameter_count != 1153:
        raise RuntimeError(f"Expected 1153 trainable value parameters, got {parameter_count}")
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers, drop_last=False,
                       persistent_workers=args.num_workers > 0, pin_memory=device.type == "cuda", collate_fn=coverage_collate)
    fit_loader = torch.utils.data.DataLoader(CoverageCache(args.cache_root, args.labels_root, fit, coverage_labels_root, coverage_target), shuffle=True,
                                           generator=torch.Generator().manual_seed(0), **loader_args)
    calibration_loader = torch.utils.data.DataLoader(CoverageCache(args.cache_root, args.labels_root, calibration, coverage_labels_root, coverage_target),
                                                   shuffle=False, **loader_args)
    protocol = {"seed": 0, "epochs": args.epochs, "batch_size": args.batch_size,
                "learning_rate": .001, "weight_decay": .0001, "precision": "float32",
                "num_queries": args.num_queries, "fit_images": len(fit), "calibration_images": len(calibration),
                "trainable_parameters": parameter_count, "frozen_relation_parameters": sum(p.numel() for p in relation_head.parameters()),
                "detector_parameters_loaded": 0, "cached_features_detached": True,
                "initial_head": str(initial_path.resolve()), "objective": objective,
                "coverage_target": coverage_target,
                "score_activation": "sigmoid" if coverage_target == "owner" else "softplus",
                "initial_value_checkpoint": str(initial_path.resolve()) if initial_value_checkpoint is not None else None,
                "coverage": "Single nearest GT owner, IoU>=0.5; no GT classes used; distinct owner coverage count.",
                "loss": "SmoothL1(beta=0.1) on same-remaining-set predicted gain; equal means over present positive/zero/negative groups.",
                "loss_valid": "revised relation_owner!=-2 OR geometric coverage_owner>=0",
                "coverage_labels_root": str(Path(coverage_labels_root).resolve()) if coverage_labels_root is not None else None,
                "proposal_sampling": "Old:4 lowest predicted+4 random trusted redundant; new:16 highest predicted+8 novel-GT positives favoring distinct GT+8 random, fill to32.",
                "training_sets": "Original Top300 and current-policy max2 swaps with margin0, alternating by batch.",
                "calibration_margins": list(MARGINS), "checkpoint_rule": "Max raw calibration net, then min lost, then min final replacement slots; disable policy if net<=0.",
                "calibration_reused_from_relation_head": True, "formal_validation_used": False,
                "relation_checkpoint": str(args.relation_checkpoint.resolve()), "relation_gate": relation_gate}
    protocol["training_statistics_unit"] = "exchange pairs"
    if coverage_labels_root is not None:
        protocol["loss_valid"] = "geometric coverage_owner>=0 OR NOT ignored_overlap; nearest GT IoU>=0.5 positives remain valid even in raw ignore regions"
    if coverage_target != "owner":
        protocol.update(coverage="F(S)=sum_g max_i u(i,g), u=1[IoU>=0.5]+0.01/max(1,G)*IoU; "
                                 + ("only nearest-GT edge per candidate." if coverage_target == "nearest_utility"
                                    else "all candidate-GT edges."),
                        loss="SmoothL1(beta=0.1) on same-remaining-set marginal utility difference; equal means over positive/zero/negative rounded target groups.",
                        proposal_sampling="Old:4 lowest predicted+4 random trusted redundant; new:16 highest predicted+up to8 novel primary-utility candidates favoring distinct uncovered GT+random fill to32.",
                        calibration_coverage="union", supervision_uses_classes=False, inference_uses_gt=False,
                        training_gt_usage="Ground-truth boxes define utility labels and supervised novel proposals; no teacher network or distillation.",
                        quality_weight=.01, training_sign_groups="target.round(): primary coverage net gain")
    if objective == "direct_marginal":
        protocol.update(loss="BCEWithLogits over all valid candidate marginal-coverage labels, natural frequency mean, no added weights.",
                        proposal_sampling="None for loss; supervise every candidate under the current selected set.",
                        training_statistics_unit="candidates; legacy *_pairs count fields count candidates for this objective")
    history = {"protocol": protocol, "epochs": []}
    best_score, best = None, None
    updates, seen_batches, first_update = 0, 0, None
    print(f"Training geometric coverage head: {parameter_count} parameters; objective={objective}; target={coverage_target}; "
          f"frozen relation gate={relation_gate}", flush=True)
    for epoch in range(1, args.epochs + 1):
        status.update(epoch=epoch, stage="training", optimizer_updates=updates)
        write_json(args.output_dir / "status.json", status)
        head.train()
        totals = {"loss_sum": 0., "updated_batches": 0, "skipped_batches": 0,
                  "original_images": 0, "onpolicy_images": 0,
                  **{f"{name}_{suffix}": 0 for name in ("positive", "zero", "negative") for suffix in ("pairs", "squared_error")}}
        for batch in fit_loader:
            pool = core.prepare_coverage_pool(detached_pool(batch, device), relation_head, relation_gate)
            owner = batch["coverage_owner"].to(device=device, dtype=torch.long)
            utility = (batch["coverage_utility"].detach().to(device=device, dtype=torch.float32)
                       if coverage_target != "owner" else None)
            valid_candidates = batch["loss_valid"].to(device=device, dtype=torch.bool)
            kind = "original" if seen_batches % 2 == 0 else "onpolicy"
            seen_batches += 1
            with torch.no_grad():
                selected = torch.zeros(owner.shape, dtype=torch.bool, device=device)
                if kind == "original":
                    selected[:, :args.num_queries] = True
                else:
                    indices = core.select_coverage_swaps(pool, head, {"enabled": True, "margin": 0., "max_swaps": 2,
                        "remove_candidates": 8, "incoming_candidates": 32}, num_queries=args.num_queries)
                    selected.scatter_(1, indices, True)
            totals[f"{kind}_images"] += len(owner)
            prediction, target, valid, loss = training_batch(head, pool, selected, owner, valid_candidates, objective, utility=utility)
            _gain_statistics(prediction, target, valid, totals, group_target=target.round() if utility is not None else None)
            if not bool(valid.any()):
                totals["skipped_batches"] += 1
                continue
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite coverage gain loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradients = [parameter.grad for parameter in head.parameters() if parameter.grad is not None]
            if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise RuntimeError("Nonfinite coverage head gradient")
            if first_update is None:
                before = {key: value.detach().clone() for key, value in head.state_dict().items()}
                norm = float(sum(gradient.square().sum() for gradient in gradients).sqrt())
            optimizer.step()
            updates += 1
            if first_update is None:
                change = float(sum((value - before[key]).abs().sum() for key, value in head.state_dict().items()))
                if norm > 0 and change > 0:
                    first_update = {"optimizer_update": updates, "gradient_norm": norm, "absolute_parameter_change": change,
                                    "trainable_parameters": parameter_count, "input_requires_grad": any(v.requires_grad for v in pool.values()),
                                    "relation_requires_grad": any(p.requires_grad for p in relation_head.parameters())}
                    write_json(args.output_dir / "first_update.json", first_update)
            totals["loss_sum"] += float(loss)
            totals["updated_batches"] += 1
            if updates % 50 == 0:
                print(f"epoch={epoch} update={updates} set={kind} gain_loss={float(loss):.6f}", flush=True)
        totals["loss"] = totals.pop("loss_sum") / max(1, totals["updated_batches"])
        for name in ("positive", "zero", "negative"):
            count = totals[f"{name}_pairs"]
            totals[f"{name}_mse"] = totals.pop(f"{name}_squared_error") / count if count else None
        status.update(epoch=epoch, stage="calibrating", optimizer_updates=updates)
        write_json(args.output_dir / "status.json", status)
        calibrated = calibrate_policy(head, calibration_loader, relation_head, relation_gate, device, args.num_queries, coverage_target)
        record = {"epoch": epoch, "optimizer_updates": updates, "training": totals, "calibration": calibrated}
        history["epochs"].append(record)
        score = tuple(calibrated["checkpoint_score"])
        if best_score is None or score > best_score:
            best_score = score
            best = {"state_dict": head.state_dict(), "policy": calibrated["policy"],
                    "relation_checkpoint": str(args.relation_checkpoint.resolve()), "relation_gate": relation_gate,
                    "protocol": protocol, "epoch": epoch, "optimizer_updates": updates, "calibration": calibrated}
            temporary = args.output_dir / "best.pth.tmp"
            torch.save(best, temporary)
            temporary.replace(args.output_dir / "best.pth")
            history.update(best_epoch=epoch, best_checkpoint_score=list(score))
            write_json(args.output_dir / "policy.json", calibrated["policy"])
        write_json(args.output_dir / "history.json", history)
        print(f"epoch={epoch} loss={totals['loss']:.6f} raw_best={calibrated['best_raw_trial']} "
              f"policy_enabled={calibrated['policy']['enabled']} best_epoch={history['best_epoch']}", flush=True)
    unchanged = all(torch.equal(value, relation_before[key]) for key, value in relation_head.state_dict().items())
    if not unchanged:
        raise RuntimeError("Frozen relation parameters changed")
    if first_update is None:
        write_json(args.output_dir / "first_update.json", {"observed": False, "reason": "No nonzero value-head update observed."})
    summary = {"protocol": protocol, "epochs_completed": args.epochs, "optimizer_updates": updates,
               "best_epoch": best["epoch"], "policy": best["policy"], "calibration": best["calibration"],
               "best_raw_margin_zero": best["calibration"]["raw_margin_zero"], "relation_parameters_unchanged": unchanged,
               "value_head_update_observed": first_update is not None}
    write_json(args.output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True, help="Directory containing {image_id}.npz revised relation labels")
    parser.add_argument("--coverage-labels-root", type=Path,
                        help="Optional directory of {image_id}.npz ignored_overlap[M] coverage-mask sidecars")
    parser.add_argument("--relation-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-value-checkpoint", type=Path,
                        help="Optional existing value best.pth state_dict; otherwise use cached original representative head")
    parser.add_argument("--objective", choices=("pair", "direct_marginal"), default="pair")
    parser.add_argument("--coverage-target", choices=("owner", "nearest_utility", "union_utility"), default="owner")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-queries", type=int, default=300, help="Use smaller values only for synthetic checks")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.num_queries) < 1 or args.num_workers < 0:
        parser.error("epochs, batch-size, num-queries must be positive; workers nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status = {"status": "running", "stage": "training"}
    write_json(args.output_dir / "status.json", status)
    started = time.perf_counter()
    try:
        summary = run(args, status)
        status.update(status="completed", best_epoch=summary["best_epoch"], policy=summary["policy"])
    except BaseException as error:
        status.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        status["elapsed_seconds"] = time.perf_counter() - started
        write_json(args.output_dir / "status.json", status)


if __name__ == "__main__":
    main()
