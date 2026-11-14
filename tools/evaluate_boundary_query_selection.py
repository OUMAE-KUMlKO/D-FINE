#!/usr/bin/env python3
"""Replay original Top300 and representative reranking with one frozen EMA."""

import argparse
import importlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_IMAGES = 548
NUM_QUERIES = 300
COCO_STAT_NAMES = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_maxDets_1", "AR_maxDets_10", "AR_maxDets_100",
    "AR_small", "AR_medium", "AR_large",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class SelectionAudit:
    """Observe the frontend without changing queries or retaining predictions."""

    def __init__(self, mode, retain_indices=False, capture_gt=False):
        self.mode = mode
        self.retain_indices = retain_indices
        self.capture_gt = capture_gt
        self.pending_gt = None
        self.records = []
        self.pending_ids = None
        self.batch_checked = False

    def start_batch(self, image_ids):
        require(self.pending_ids is None, "Previous frontend batch was not finished")
        self.pending_ids = image_ids
        self.batch_checked = False

    def __call__(self, frontend, inputs, output):
        import torch

        require(self.pending_ids is not None and not self.batch_checked,
                "Expected exactly one frontend call per validation batch")
        require(not torch.is_grad_enabled(), "Replay must run without gradients")
        memory, logits = inputs[:2]
        require(memory.dtype == torch.float32 and logits.dtype == torch.float32,
                "Frontend must run in FP32")
        pool = output["pool"]
        selected = pool["selected_local"]
        require(tuple(selected.shape) == (len(self.pending_ids), NUM_QUERIES),
                "Frontend did not return 300 queries per image")
        sorted_indices = selected.sort(1).values
        require(bool((sorted_indices[:, 1:] != sorted_indices[:, :-1]).all()),
                "Frontend returned duplicate query indices")
        selected_ids = pool["ids"].gather(1, selected)
        original_ids = logits.amax(-1).topk(NUM_QUERIES, dim=1).indices
        require(torch.equal(pool["ids"][:, :NUM_QUERIES], original_ids),
                "Candidate pool does not preserve native Top300 ordering")
        require(torch.equal(pool["memory"], memory.gather(
            1, pool["ids"][..., None].expand(-1, -1, memory.shape[-1]))),
            "Candidate pool content differs from the original encoder memory")
        expected_content = pool["memory"].gather(
            1, selected[..., None].expand(-1, -1, pool["memory"].shape[-1]))
        expected_boxes = pool["coarse_unact"].gather(
            1, selected[..., None].expand(-1, -1, 4))
        require(torch.equal(output["content"], expected_content),
                "Selected query content differs from its original pool value")
        require(torch.equal(output["boxes_unact"], expected_boxes),
                "Selected reference boxes differ from their original pool values")
        require(not torch.count_nonzero(pool["delta_content"]).item()
                and not torch.count_nonzero(pool["delta_box"]).item(),
                "Selection-only replay must have zero content and box residuals")
        replacements = (selected >= NUM_QUERIES).sum(1).cpu().tolist()
        original_order_matches = (selected_ids == original_ids).all(1).cpu().tolist()
        if self.mode == "original_top300":
            require(not any(replacements) and all(original_order_matches),
                    "Original mode failed to reproduce native Top300 IDs and order")
        for image_id, count, matches in zip(
            self.pending_ids, replacements, original_order_matches
        ):
            self.records.append({"image_id": image_id, "replacement_count": count,
                                 "matches_original_top300_order": matches})
        if self.retain_indices:
            for record, indices in zip(self.records[-len(self.pending_ids):], selected.cpu().tolist()):
                record["selected_indices"] = indices
        self.batch_checked = True

    def finish_batch(self):
        require(self.batch_checked, "Validation batch did not pass through the frontend")
        self.pending_ids = None
        self.pending_gt = None

    def validate(self, expected_ids):
        actual_ids = [record["image_id"] for record in self.records]
        require(len(actual_ids) == len(set(actual_ids)), "Duplicate validation image IDs")
        require(actual_ids == expected_ids, "Validation image coverage/order differs from dataset")
        require(self.pending_ids is None, "Incomplete frontend audit batch")


class AuditedLoader:
    """Keep the native loader and track only image IDs around each forward pass."""

    def __init__(self, loader, audit):
        self.loader = loader
        self.audit = audit

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        for samples, targets in self.loader:
            image_ids = [int(target["image_id"].item()) for target in targets]
            self.audit.start_batch(image_ids)
            if self.audit.capture_gt:
                if __package__:
                    from .extract_boundary_query_candidates import normalize_gt_boxes
                else:
                    from extract_boundary_query_candidates import normalize_gt_boxes

                self.audit.pending_gt = [
                    {"gt_boxes": normalize_gt_boxes(target, samples.shape[-2:]),
                     "gt_labels": target["labels"].detach().cpu().long(),
                     "gt_area": target["area"].detach().cpu()}
                    for target in targets]
            yield samples, targets
            self.audit.finish_batch()


class RelationOverride:
    """Evaluation-only selection override; the model and its state stay unchanged."""

    def __init__(self, strength):
        self.strength = strength
        self.events = []

    def __call__(self, frontend, inputs, output):
        import torch
        from analysis.g5_relation_soft_selection import select_relation_soft, replace_frontend_selection

        require(frontend.selection_only and not frontend.training, "Expected evaluation-only selection")
        pool = output["pool"]
        if pool["score"].is_cuda:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        selected = select_relation_soft(pool["score"], pool["relation_logits"],
                                        pool["neighbor_indices"], pool["neighbor_valid"],
                                        strength=self.strength, num_queries=NUM_QUERIES)
        if pool["score"].is_cuda:
            stop.record()
            self.events.append((start, stop, len(selected)))
        else:
            self.events.append(((time.perf_counter() - start) * 1000, len(selected)))
        return replace_frontend_selection(output, selected)

    def timing(self):
        import numpy as np

        values = []
        for item in self.events:
            if len(item) == 3:
                start, stop, count = item
                values.append((start.elapsed_time(stop), count))
            else:
                values.append(item)
        durations = [value for value, _ in values]
        return {"batches": len(values), "mean_batch_ms": float(np.mean(durations)),
                "median_batch_ms": float(np.median(durations)),
                "p90_batch_ms": float(np.percentile(durations, 90)),
                "amortized_ms_per_image": sum(durations) / sum(count for _, count in values),
                "scope": "selection only, batch4 except last; excludes frontend and output gathering; not batch1 latency"}


class GTSelectionOverride:
    """Explicit oracle: GT chooses indices, while all decoder inputs stay predicted."""

    def __init__(self, audit, cache_dir, class_aware):
        self.audit, self.cache_dir = audit, cache_dir
        self.class_aware = class_aware
        self.events = []

    def __call__(self, frontend, inputs, output):
        import numpy as np
        import torch
        from analysis.g5_gt_query_selection import select_gt_indices
        from analysis.g5_relation_soft_selection import replace_frontend_selection

        require(frontend.selection_only and not frontend.training, "Expected evaluation-only selection")
        pool = output["pool"]
        require(pool["boxes"].shape[1] == 1200, "GT comparison requires the same 1200 candidates")
        require(self.audit.pending_gt is not None, "Oracle needs the current validation targets")
        selections = []
        started = time.perf_counter()
        for row, (image_id, gt) in enumerate(zip(self.audit.pending_ids, self.audit.pending_gt)):
            with np.load(self.cache_dir / f"{image_id}.npz", allow_pickle=False) as cached:
                for key, cache_key in (("ids", "pool_ids"), ("boxes", "boxes"), ("logits", "logits")):
                    require(np.array_equal(pool[key][row].detach().cpu().numpy(), cached[cache_key]),
                            f"Candidate {key} changed between evaluation modes for {image_id}")
                for key in ("gt_boxes", "gt_labels"):
                    require(np.array_equal(gt[key].numpy(), cached[key]),
                            f"Validation GT changed between modes for {image_id}")
            selections.append(select_gt_indices(
                pool["boxes"][row], pool["logits"][row],
                gt["gt_boxes"].to(pool["boxes"].device), gt["gt_labels"].to(pool["boxes"].device),
                class_aware=self.class_aware, num_queries=NUM_QUERIES, max_exchanges=40))
        selected = torch.stack(selections)
        result = replace_frontend_selection(output, selected)
        self.events.append(((time.perf_counter() - started) * 1000, len(selected)))
        return result

    def timing(self):
        return {"amortized_ms_per_image": sum(ms for ms, _ in self.events) /
                    sum(count for _, count in self.events),
                "scope": "wall time including CPU greedy GT search, cache equality checks and gathering; not deployment latency"}


class RelationPoolCache:
    """Save current predictions and known validation GT for offline diagnostics only."""

    def __init__(self, audit, previous_cache, output_dir):
        self.audit = audit
        self.previous_cache = previous_cache
        self.output_dir = output_dir
        output_dir.mkdir(exist_ok=True)

    def __call__(self, frontend, inputs, output):
        import numpy as np
        import torch
        from src.zoo.dfine.boundary_query_criterion import _make_labels
        from analysis.g5_relation_soft_selection import select_relation_soft

        pool = output["pool"]
        zero = select_relation_soft(pool["score"], pool["relation_logits"],
                                    pool["neighbor_indices"], pool["neighbor_valid"],
                                    strength=0, num_queries=NUM_QUERIES)
        require(torch.equal(zero, pool["score"].argsort(dim=1, descending=True, stable=True)[:, :NUM_QUERIES]),
                "Zero-strength relation selection differs from representative reranking")
        fields = {key: pool[key].detach().cpu() for key in (
            "ids", "boxes", "logits", "exists_logits", "representative_logits", "score",
            "relation_logits", "neighbor_indices", "neighbor_valid")}
        for row, image_id in enumerate(self.audit.pending_ids):
            if self.previous_cache is None:
                gt = {key: value.numpy() for key, value in self.audit.pending_gt[row].items()}
            else:
                with np.load(self.previous_cache / f"{image_id}.npz", allow_pickle=False) as old:
                    gt = {key: old[key].copy() for key in ("gt_boxes", "gt_labels", "gt_area")}
            labels = _make_labels(fields["boxes"][row], torch.from_numpy(gt["gt_boxes"]))
            values = {key: value[row].numpy() for key, value in fields.items()}
            values["pool_ids"] = values.pop("ids")
            np.savez_compressed(
                self.output_dir / f"{image_id}.npz", **values, **gt,
                image_id=np.int64(image_id), original_indices=np.arange(NUM_QUERIES),
                reranked_indices=zero[row].cpu().numpy(),
                representative_targets=labels["representative"].bool().numpy(),
                owner=labels["owner"].numpy())


class TrustedValueOverride(RelationOverride):
    """Use calibrated relation evidence or a separately trained 1153-parameter head."""

    def __init__(self, mode, value_dir, model, device):
        super().__init__(strength=1.0)
        import torch
        from analysis.g5_conditional_value import ConditionalValueHead

        self.mode = mode
        self.gate = json.loads((value_dir / "gate.json").read_text())
        self.state = None
        self.state_hook = None
        if mode == "conditional_swap":
            checkpoint = torch.load(value_dir / "best.pth", map_location="cpu", weights_only=False)
            require(checkpoint["gate"] == self.gate, "Value head and evaluation gate differ")
            self.head = ConditionalValueHead().to(device).float().eval()
            self.head.load_state_dict(checkpoint["state_dict"], strict=True)
            require(sum(p.numel() for p in self.head.parameters()) == 1153,
                    "Expected the original representative MLP size")
            self.state_hook = model.frontend.fusion.register_forward_hook(self.capture_state)

    def capture_state(self, module, inputs, output):
        self.state = output.detach()

    def close(self):
        if self.state_hook is not None:
            self.state_hook.remove()

    def __call__(self, frontend, inputs, output):
        import torch
        from analysis.g5_conditional_value import select_trusted_relation, select_conditional_swaps
        from analysis.g5_relation_soft_selection import replace_frontend_selection

        pool = dict(output["pool"])
        if self.mode == "conditional_swap":
            require(self.state is not None, "Missing frontend state for value selection")
            pool["state"] = self.state
        if pool["score"].is_cuda:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        if self.mode == "trusted_relation":
            selected = select_trusted_relation(pool, self.gate, strength=1.0, num_queries=NUM_QUERIES)
        else:
            selected = select_conditional_swaps(pool, self.head, self.gate, max_swaps=8,
                                               remove_candidates=8, incoming_candidates=32, margin=.02)
        if pool["score"].is_cuda:
            stop.record()
            self.events.append((start, stop, len(selected)))
        else:
            self.events.append(((time.perf_counter() - start) * 1000, len(selected)))
        self.state = None
        return replace_frontend_selection(output, selected)


class RelationProbeOverride(RelationOverride):
    """Replace only the selector's relation predictions; retain native base scores."""

    def __init__(self, group, probe_root, model, device, audit, output_dir):
        super().__init__(strength=1.)
        import torch
        from analysis.g5_relation_probe import RelationProbeHead

        self.group, self.audit = group, audit
        self.head_path = probe_root / group / "best.pth"
        checkpoint = torch.load(self.head_path, map_location="cpu", weights_only=False)
        self.gate = checkpoint["gate"]
        self.head = RelationProbeHead().to(device).float().eval()
        self.head.load_state_dict(checkpoint["state_dict"], strict=True)
        require(sum(p.numel() for p in self.head.parameters()) == 2241, "Relation head size changed")
        self.state = None
        self.state_hook = model.frontend.fusion.register_forward_hook(self.capture_state)
        self.output_dir = output_dir / "relation_predictions"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.original_logits_checked = False

    def capture_state(self, module, inputs, output):
        self.state = output.detach()

    def close(self):
        self.state_hook.remove()

    def __call__(self, frontend, inputs, output):
        import numpy as np
        import torch
        from analysis.g5_relation_probe import select_relation_probe, reference_trust
        from analysis.g5_relation_soft_selection import replace_frontend_selection

        require(self.state is not None, "Missing frozen frontend state")
        pool = dict(output["pool"])
        pool["state"] = self.state
        if pool["score"].is_cuda:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        relation = self.head(pool)
        selected = select_relation_probe(pool, relation, self.gate, strength=1., num_queries=NUM_QUERIES)
        if pool["score"].is_cuda:
            stop.record()
            self.events.append((start, stop, len(selected)))
        else:
            self.events.append(((time.perf_counter() - start) * 1000, len(selected)))
        if self.group == "original" and not self.original_logits_checked:
            require(torch.allclose(relation, pool["relation_logits"], rtol=1e-6, atol=1e-7),
                    "Independent original relation head differs from native model")
            self.original_logits_checked = True
        predictions = relation.detach().cpu().numpy()
        probabilities = relation.sigmoid().detach().cpu().numpy()
        trusted = reference_trust(pool, self.gate).cpu().numpy()
        for row, image_id in enumerate(self.audit.pending_ids):
            np.savez_compressed(self.output_dir / f"{image_id}.npz", relation_logits=predictions[row],
                                relation_probabilities=probabilities[row], reference_trusted=trusted[row])
        self.state = None
        result = replace_frontend_selection(output, selected)
        require(result["pool"]["score"] is output["pool"]["score"],
                "Relation probe must retain the original base score tensor")
        require(result["pool"]["representative_logits"] is output["pool"]["representative_logits"],
                "Relation probe must not recompute representative logits")
        return result


def coverage_head_from_checkpoint(checkpoint, device):
    """Keep training/inference activations consistent without changing parameters."""
    if __package__:
        from .analysis.g5_coverage_value import CoverageValueHead
        from .analysis.g5_set_coverage import SetCoverageValueHead
    else:
        from analysis.g5_coverage_value import CoverageValueHead
        from analysis.g5_set_coverage import SetCoverageValueHead

    activation = checkpoint.get("protocol", {}).get("score_activation", "sigmoid")
    require(activation in ("sigmoid", "softplus"), f"Unknown coverage activation: {activation}")
    head_type = SetCoverageValueHead if activation == "softplus" else CoverageValueHead
    head = head_type().to(device).float().eval()
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    return head


class CoverageValueOverride(RelationOverride):
    """Predict geometric coverage gains using a frozen relation head and value MLP."""

    def __init__(self, mode, value_dir, model, device):
        super().__init__(strength=1.)
        import torch
        from analysis.g5_relation_probe import RelationProbeHead

        checkpoint = torch.load(value_dir / "best.pth", map_location="cpu", weights_only=False)
        self.mode = mode
        self.policy = dict(checkpoint["policy"])
        if mode == "coverage_swap_raw":
            self.policy.update(enabled=True, margin=0.)
        self.protocol = checkpoint.get("protocol", {})
        self.head = coverage_head_from_checkpoint(checkpoint, device)
        require(sum(p.numel() for p in self.head.parameters()) == 1153, "Coverage head size changed")
        self.head_path = value_dir / "best.pth"
        self.relation_path = Path(checkpoint["relation_checkpoint"])
        relation = torch.load(self.relation_path, map_location="cpu", weights_only=False)
        self.gate = relation["gate"]
        require(self.gate == checkpoint["relation_gate"], "Coverage relation gate changed")
        self.relation_head = RelationProbeHead().to(device).float().eval()
        self.relation_head.load_state_dict(relation["state_dict"], strict=True)
        self.state = None
        self.state_hook = model.frontend.fusion.register_forward_hook(self.capture_state)

    def capture_state(self, module, inputs, output):
        self.state = output.detach()

    def close(self):
        self.state_hook.remove()

    def __call__(self, frontend, inputs, output):
        import torch
        from analysis.g5_coverage_value import prepare_coverage_pool, select_coverage_swaps
        from analysis.g5_relation_soft_selection import replace_frontend_selection

        require(self.state is not None, "Missing frozen frontend state")
        pool = dict(output["pool"])
        pool["state"] = self.state
        if pool["score"].is_cuda:
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        prepared = prepare_coverage_pool(pool, self.relation_head, self.gate)
        selected = select_coverage_swaps(prepared, self.head, self.policy, num_queries=NUM_QUERIES)
        if pool["score"].is_cuda:
            stop.record()
            self.events.append((start, stop, len(selected)))
        else:
            self.events.append(((time.perf_counter() - start) * 1000, len(selected)))
        self.state = None
        result = replace_frontend_selection(output, selected)
        require(result["pool"]["score"] is output["pool"]["score"], "Coverage probe changed base scores")
        return result


def analyze_relation_replay(output_dir, summary):
    """Reuse the established swap definitions for each newly selected set."""
    import numpy as np
    from analysis.g5_candidate_swap_diagnostics import _analyze_image, _merge, _finalize
    from analysis.g5_relation_diagnostics import analyze_relations

    cache_dir = output_dir / "candidate_cache"
    coverage_probe = bool(summary["evaluation"].get("coverage_value_dir")
                          or summary["evaluation"].get("coverage_value_root"))
    gt_probe = bool(summary["evaluation"].get("gt_selector_ablation"))
    if not coverage_probe and not gt_probe:
        summary["relation_diagnostics"] = analyze_relations(cache_dir, output_dir / "relation_diagnostics")
    # Keep the established analyzer's aggregation and report schema intact.
    for mode, result in summary["modes"].items():
        if mode == "original_top300":
            continue
        records = json.loads((output_dir / mode / "per_image_replacements.json").read_text())
        raw = {}
        against_representative = {}
        coverage_totals = {}
        union_calibration = result.get("coverage_calibration") == "union"
        for record in records:
            with np.load(cache_dir / f"{record['image_id']}.npz", allow_pickle=False) as stored:
                cache = dict(stored)
            representative_indices = cache["reranked_indices"].copy()
            cache["reranked_indices"] = np.asarray(record["selected_indices"], dtype=np.int64)
            image_result = _analyze_image(cache)
            _merge(raw, image_result)
            if coverage_probe and not union_calibration:
                import torch
                from analysis.g5_coverage_value import coverage_owner

                owner = coverage_owner(torch.from_numpy(cache["boxes"]),
                                       torch.from_numpy(cache["gt_boxes"])).numpy()
                old = np.unique(owner[cache["original_indices"]])
                new = np.unique(owner[cache["reranked_indices"]])
                old, new = old[old >= 0], new[new >= 0]
                for size, gt_mask in (("all", np.ones(len(cache["gt_boxes"]), dtype=bool)),
                                      ("small", cache["gt_area"] < 32 ** 2)):
                    previous, current = old[gt_mask[old]], new[gt_mask[new]]
                    row = {"gt_count": int(gt_mask.sum()), "original_covered": len(previous),
                           "selected_covered": len(current),
                           "gained": len(np.setdiff1d(current, previous)),
                           "lost": len(np.setdiff1d(previous, current)),
                           "net": len(current) - len(previous)}
                    _merge(coverage_totals.setdefault(size, {}), row)
            elif not coverage_probe and mode != "representative_rerank" and not gt_probe:
                cache["original_indices"] = representative_indices
                _merge(against_representative, _analyze_image(cache))
        report = _finalize(raw)
        if union_calibration:
            coverage_totals = {}
            for size in ("all", "small"):
                row = report["swaps"]["0.5"]["geometry"]["coverage_change"][size]
                coverage_totals[size] = {
                    "gt_count": row["gt_count"], "original_covered": row["original_covered_gt_count"],
                    "selected_covered": row["reranked_covered_gt_count"], "gained": row["gained_gt_count"],
                    "lost": row["lost_gt_count"], "net": row["net_covered_gt_change"]}
        report["definitions_source"] = "tools/analysis/g5_candidate_swap_diagnostics.py::analyze_cache"
        write_json(output_dir / mode / "candidate_diagnostics.json", report)
        result["candidate_diagnostics"] = str(output_dir / mode / "candidate_diagnostics.json")
        if coverage_totals:
            coverage_totals["definition"] = (
                "All qualifying candidate-GT edges at IoU >= 0.5; no class gate; union coverage, same as calibration."
                if union_calibration else
                "Distinct nearest-GT owners at IoU >= 0.5, one owner per candidate; same objective as training-side calibration. Not the all-edge union coverage in candidate_diagnostics.")
            write_json(output_dir / mode / "coverage_objective_diagnostics.json", coverage_totals)
            result["coverage_objective_diagnostics"] = coverage_totals
        if against_representative:
            report = _finalize(against_representative)
            report["baseline"] = "representative_rerank"
            write_json(output_dir / mode / "candidate_vs_representative.json", report)


def run(args, status):
    source = args.source.resolve(strict=True)
    require((source / "src" / "__init__.py").is_file(), "--source must contain frozen src/")
    sys.path.insert(0, str(source))
    import torch
    import numpy as np
    from src.core import YAMLConfig
    from src.solver.det_engine import evaluate

    source_root = source / "src"
    imported_sources = {}
    for name, module in list(sys.modules.items()):
        if name == "src" or name.startswith("src."):
            filename = getattr(module, "__file__", None)
            require(filename is not None and Path(filename).resolve().is_relative_to(source_root),
                    f"Imported {name} outside frozen source: {filename}")
    for name in ("src", "src.core.yaml_config", "src.solver.det_engine",
                 "src.zoo.dfine.boundary_query", "src.zoo.dfine.boundary_query_frontend"):
        imported_sources[name] = str(Path(importlib.import_module(name).__file__).resolve())

    device = torch.device(args.device)
    relation_strengths = getattr(args, "relation_strengths", None) or []
    value_phase = getattr(args, "value_phase", None)
    relation_probe_root = getattr(args, "relation_probe_root", None)
    coverage_value_dir = getattr(args, "coverage_value_dir", None)
    coverage_value_root = getattr(args, "coverage_value_root", None)
    coverage_probe = bool(coverage_value_dir or coverage_value_root)
    gt_probe = getattr(args, "gt_selector_ablation", False)
    diagnostics_enabled = bool(relation_strengths or value_phase or relation_probe_root or coverage_probe or gt_probe)
    if gt_probe:
        require(not (relation_strengths or value_phase or relation_probe_root or coverage_probe),
                "GT ablation must use its own paired evaluation modes")
    if diagnostics_enabled:
        require(gt_probe or args.diagnostic_cache is not None, "Relation replay requires --diagnostic-cache")
        require(len(set(relation_strengths)) == len(relation_strengths)
                and all(np.isfinite(value) and value > 0 for value in relation_strengths),
                "Relation strengths must be finite, positive, and distinct")
    require(not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1,
            "Replay requires one process and one validation loader")
    cfg = YAMLConfig(str(args.config.resolve(strict=True)))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    val_cfg = cfg.yaml_cfg["val_dataloader"]
    val_cfg.pop("batch_size", None)
    val_cfg.update(total_batch_size=4, shuffle=False, drop_last=False,
                   num_workers=args.num_workers)
    model = cfg.model
    require(model.frontend.selection_only, "Expected frontend.selection_only=true")
    require(model.frontend.delta_content_head is None and model.frontend.delta_box_head is None,
            "Selection-only model must not have residual heads")
    require(model.decoder.num_queries == NUM_QUERIES and model.decoder.num_layers == 6
            and model.decoder.eval_idx == 5, "Expected 300 queries and all six decoder layers")
    require(not getattr(model, "requires_gt", False), "Native checkpoint must not require GT")

    checkpoint = torch.load(args.checkpoint.resolve(strict=True), map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["ema"]["module"], strict=True)
    checkpoint_info = {key: checkpoint.get(key) for key in
                       ("date", "epoch", "last_epoch", "completed_epochs", "metrics")}
    reference_stats = checkpoint_info["metrics"]["coco_eval_bbox"]
    epoch = int(checkpoint.get("epoch", checkpoint.get("last_epoch", -1)))
    del checkpoint
    model = model.to(device).float().eval()
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    loader = cfg.val_dataloader
    evaluator = cfg.evaluator
    expected_ids = [int(image_id) for image_id in loader.dataset.ids]
    require(len(expected_ids) == EXPECTED_IMAGES and len(set(expected_ids)) == EXPECTED_IMAGES,
            f"Expected exactly {EXPECTED_IMAGES} unique validation images")
    require(loader.batch_size == 4 and not loader.drop_last
            and isinstance(loader.sampler, torch.utils.data.SequentialSampler),
            "Expected sequential validation batches of four without dropping images")

    summary = {
        "source": str(source), "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()), "imported_sources": imported_sources,
        "checkpoint_metadata": checkpoint_info, "device": str(device),
        "evaluation": {"precision": "float32", "batch_size": 4, "shuffle": False,
                       "drop_last": False, "num_workers": args.num_workers,
                       "image_count": EXPECTED_IMAGES, "num_queries": NUM_QUERIES,
                       "decoder_layers": 6, "selection_only": True,
                       "representative_logit_coefficient": 0.5},
        "metric_units": "COCO stats and raw differences use fractions (0-1; -1 means unavailable); "
                        "AP_points and differences_in_points are multiplied by 100.",
        "coco_stat_names": list(COCO_STAT_NAMES), "modes": {},
    }
    if diagnostics_enabled and not gt_probe:
        summary["evaluation"].update(
            relation_strengths=relation_strengths,
            relation_rule="base - lambda * max p(i->j), j in selected valid neighbors",
            relation_source="unchanged frozen frontend relation_logits",
            diagnostic_gt_source=str(args.diagnostic_cache.resolve()),
            gt_used_for_selection=False, optimizer_updates=0)
    if gt_probe:
        summary["evaluation"].update(
            gt_selector_ablation=True, gt_used_for_selection="per-mode; both gt_* modes use validation GT",
            gt_source="current validation batch targets; XYXY resized pixels converted to normalized CXCYWH",
            optimizer_updates=0, pool_size=1200, max_exchanges=40,
            selector_source="experiment/g5-gt-query-ap31.2402@413c0a9 tools/gt_query_selection.py",
            objective="sum_g max_i (1[q_ig>=0.5] + 0.01/max(1,G)*q_ig); q=IoU or IoU*class_match",
            exchange_rule="only original slots removable; added candidates never removed; later original slot dropped on ties",
            inference_scope="fixed-checkpoint GT oracle evaluation, no training or distillation")
    if value_phase:
        require(args.value_dir is not None, "--value-phase requires --value-dir")
        summary["evaluation"].update(value_phase=value_phase, value_dir=str(args.value_dir.resolve()),
                                     gate=json.loads((args.value_dir / "gate.json").read_text()))
    if relation_probe_root:
        summary["evaluation"].update(relation_probe_root=str(relation_probe_root.resolve()),
                                     native_base_scores_preserved=True,
                                     relation_head_parameters=2241,
                                     relation_source="per-mode independent relation head; native representative/base scores retained")
        summary["relation_diagnostics_scope"] = "Native original frontend only; independent-head diagnostics are in relation_probe_diagnostics.json"
    if coverage_probe:
        require(not (coverage_value_dir and coverage_value_root), "Choose one coverage head or comparison root")
        require(not (relation_probe_root or value_phase or relation_strengths),
                "Coverage probe must use its own paired evaluation modes")
        summary["evaluation"].update(
            native_base_scores_preserved=True,
            relation_source="fixed revised-supervision relation head from job 21362",
            coverage_objective="Per-mode coverage_target and coverage_calibration specify the GT label/statistic definition; no GT used in selection",
            relation_rule="trusted redundant removals; predicted coverage gain in the same remainder",
            value_head_parameters=1153,
            validation_used_for_policy_selection=False)
        if coverage_value_root:
            summary["evaluation"]["coverage_value_root"] = str(coverage_value_root.resolve())
        else:
            summary["evaluation"]["coverage_value_dir"] = str(coverage_value_dir.resolve())
        summary["relation_diagnostics_scope"] = "Native frontend diagnostics only, not the fixed independent relation head"
    write_json(args.output_dir / "effective_evaluation.json", summary)
    audited_loader = AuditedLoader(loader, None)
    print(f"Loaded frozen EMA strictly: epoch={epoch}, reference AP={reference_stats[0] * 100:.6f}, "
          f"images={len(expected_ids)}", flush=True)
    modes = [("original_top300", True, None), ("representative_rerank", False, None)]
    if value_phase == "value":
        modes = [("original_top300", True, None)]
    if coverage_value_dir:
        modes = [("original_top300", True, None), ("coverage_swap", False, "coverage_swap"),
                 ("coverage_swap_raw", False, "coverage_swap_raw")]
    if coverage_value_root:
        modes = [("original_top300", True, None)] + [
            (f"coverage_{group}", False, f"coverage_{group}")
            for group in getattr(args, "coverage_value_groups", ("pair_control", "direct_marginal"))]
    modes.extend((f"relation_soft_{strength:g}".replace(".", "p"), False, strength)
                 for strength in relation_strengths)
    if value_phase:
        mode = "trusted_relation" if value_phase == "gate" else "conditional_swap"
        modes.append((mode, False, mode))
    if relation_probe_root:
        modes.extend((f"relation_probe_{group}", False, f"probe_{group}")
                     for group in ("original", "old_supervision", "revised_supervision"))
    if gt_probe:
        modes = [("original_top300", True, None), ("gt_geometry", True, "gt_geometry"),
                 ("gt_class_aware", True, "gt_class_aware")]
    for mode, force_original, strength in modes:
        model.query_force_original_selection = force_original
        audit = SelectionAudit(mode, retain_indices=diagnostics_enabled, capture_gt=gt_probe)
        audited_loader.audit = audit
        hooks = []
        override = None
        if isinstance(strength, str) and strength.startswith("gt_"):
            override = GTSelectionOverride(audit, args.output_dir / "candidate_cache",
                                           class_aware=strength == "gt_class_aware")
            hooks.append(model.frontend.register_forward_hook(override))
        elif isinstance(strength, str) and strength.startswith("coverage_"):
            head_directory = (coverage_value_root / strength.removeprefix("coverage_")
                              if coverage_value_root else coverage_value_dir)
            override = CoverageValueOverride(strength, head_directory, model, device)
            hooks.append(model.frontend.register_forward_hook(override))
        elif isinstance(strength, str) and strength.startswith("probe_"):
            override = RelationProbeOverride(strength.removeprefix("probe_"), relation_probe_root,
                                             model, device, audit, args.output_dir / mode)
            hooks.append(model.frontend.register_forward_hook(override))
        elif isinstance(strength, str):
            override = TrustedValueOverride(strength, args.value_dir, model, device)
            hooks.append(model.frontend.register_forward_hook(override))
        elif strength is not None:
            override = RelationOverride(strength)
            hooks.append(model.frontend.register_forward_hook(override))
        if diagnostics_enabled and mode == "original_top300":
            cache = RelationPoolCache(audit, None if gt_probe else args.diagnostic_cache,
                                      args.output_dir / "candidate_cache")
            hooks.append(model.frontend.register_forward_hook(cache))
        hooks.append(model.frontend.register_forward_hook(audit))
        status.update(mode=mode, updated_at=timestamp())
        write_json(args.output_dir / "status.json", status)
        print(f"Starting {mode}", flush=True)
        started = time.perf_counter()
        try:
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                stats, native_evaluator = evaluate(
                    model, criterion, postprocessor, audited_loader, evaluator,
                    device=device, epoch=epoch, use_wandb=False,
                    num_visualization_sample_batch=0,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
        finally:
            for hook in hooks:
                hook.remove()
            if isinstance(override, (TrustedValueOverride, RelationProbeOverride, CoverageValueOverride)):
                override.close()
        audit.validate(expected_ids)
        mode_dir = args.output_dir / mode
        mode_dir.mkdir(exist_ok=True)
        native_arrays = {}
        for iou_type, coco_eval in native_evaluator.coco_eval.items():
            path = mode_dir / f"coco_eval_{iou_type}.npz"
            params = coco_eval.params
            np.savez_compressed(
                path, precision=coco_eval.eval["precision"], recall=coco_eval.eval["recall"],
                scores=coco_eval.eval["scores"], stats=coco_eval.stats,
                iou_thresholds=params.iouThrs, recall_thresholds=params.recThrs,
                category_ids=params.catIds, image_ids=params.imgIds,
                max_detections=params.maxDets, area_ranges=params.areaRng,
                area_labels=params.areaRngLbl,
            )
            native_arrays[iou_type] = str(path.resolve())
        replacements = [record["replacement_count"] for record in audit.records]
        result = {
            "mode": mode, "query_force_original_selection": force_original,
            "native_stats": stats, "AP_points": stats["coco_eval_bbox"][0] * 100,
            "elapsed_seconds": elapsed, "image_count": len(audit.records),
            "unique_image_count": len(set(expected_ids)), "image_ids": expected_ids,
            "replacements_total": sum(replacements),
            "replacements_mean_per_image": sum(replacements) / len(replacements),
            "images_with_replacements": sum(value > 0 for value in replacements),
            "replacements_max_per_image": max(replacements),
            "selection_checks": {"original_top300_pool_prefix": True,
                                 "content_and_references_unchanged": True,
                                 "zero_residuals": True,
                                 "original_mode_ids_match": True if mode == "original_top300" else None},
            "native_evaluation_arrays": native_arrays,
        }
        if gt_probe:
            result.update(gt_used_for_selection=isinstance(override, GTSelectionOverride),
                          candidate_pool_and_gt_match_original=True,
                          oracle_evaluation=isinstance(override, GTSelectionOverride))
        if override is not None:
            result["selection_variant"] = strength
            if not isinstance(strength, str):
                result["relation_strength"] = strength
            result["selection_timing"] = override.timing()
            if isinstance(override, RelationProbeOverride):
                result.update(gate=override.gate, relation_head=str(override.head_path),
                              native_base_scores_preserved=True)
            if isinstance(override, CoverageValueOverride):
                result.update(policy=override.policy, gate=override.gate,
                              value_head=str(override.head_path), relation_head=str(override.relation_path),
                              native_base_scores_preserved=True,
                              coverage_target=override.protocol.get("coverage_target", "owner"),
                              coverage_calibration=override.protocol.get("calibration_coverage", "owner"),
                              score_activation=override.protocol.get("score_activation", "sigmoid"),
                              gt_used_for_selection=False)
        write_json(mode_dir / "per_image_replacements.json", audit.records)
        write_json(mode_dir / "metrics.json", result)
        summary["modes"][mode] = result
        print(f"Completed {mode}: AP={result['AP_points']:.6f}, "
              f"replacements={sum(replacements)}, elapsed={elapsed:.1f}s", flush=True)

    original = summary["modes"]["original_top300"]
    rerank = summary["modes"].get("representative_rerank", original)
    require(original["image_ids"] == rerank["image_ids"], "Modes evaluated different image lists")
    summary["same_image_ids_and_order"] = True
    summary["rerank_minus_original"] = {} if "representative_rerank" in summary["modes"] else None
    for metric, original_values in (original["native_stats"].items()
                                   if "representative_rerank" in summary["modes"] else []):
        deltas = [float(new - old) for new, old in zip(rerank["native_stats"][metric], original_values)]
        summary["rerank_minus_original"][metric] = {
            "raw_differences": deltas, "differences_in_points": [value * 100 for value in deltas]}
    original_ap = original["native_stats"]["coco_eval_bbox"][0]
    summary["original_minus_checkpoint_reference_AP"] = {
        "reference_AP": reference_stats[0], "reference_AP_points": reference_stats[0] * 100,
        "raw_difference": original_ap - reference_stats[0],
        "difference_in_points": (original_ap - reference_stats[0]) * 100,
    }
    if diagnostics_enabled:
        for mode, result in summary["modes"].items():
            require(result["image_ids"] == expected_ids, f"Image order differs for {mode}")
            values = result["native_stats"]["coco_eval_bbox"]
            result["minus_original_in_points"] = [100 * (a - b) for a, b in
                zip(values, original["native_stats"]["coco_eval_bbox"])]
            if "representative_rerank" in summary["modes"]:
                result["minus_representative_in_points"] = [100 * (a - b) for a, b in
                    zip(values, rerank["native_stats"]["coco_eval_bbox"])]
        status.update(mode="offline_diagnostics", updated_at=timestamp())
        write_json(args.output_dir / "status.json", status)
        analyze_relation_replay(args.output_dir, summary)
    write_json(args.output_dir / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Frozen source directory containing src/")
    parser.add_argument("--config", required=True, type=Path, help="Effective training YAML configuration")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Fixed best.pth containing ema.module")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--relation-strengths", nargs="+", type=float,
                        help="Optional fixed strengths for evaluation-only same-instance soft downweighting")
    parser.add_argument("--diagnostic-cache", type=Path,
                        help="Previous same-validation candidate cache, used only for diagnostic GT")
    parser.add_argument("--value-dir", type=Path, help="Training-only gate calibration / small value head directory")
    parser.add_argument("--value-phase", choices=("gate", "value"))
    parser.add_argument("--relation-probe-root", type=Path,
                        help="Directory with original/old_supervision/revised_supervision relation heads")
    parser.add_argument("--coverage-value-dir", type=Path,
                        help="Frozen geometry-only coverage value head and training-side policy")
    parser.add_argument("--coverage-value-root", type=Path,
                        help="Directory containing pair_control and direct_marginal coverage heads")
    parser.add_argument("--coverage-value-groups", nargs="+", default=["pair_control", "direct_marginal"],
                        help="Named head subdirectories under --coverage-value-root")
    parser.add_argument("--gt-selector-ablation", action="store_true",
                        help="Explicit GT oracle: native Top300, geometry-only and class-aware GT swaps (max40)")
    args = parser.parse_args()
    parser.error("--num-workers must be nonnegative") if args.num_workers < 0 else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    status = {"status": "running", "started_at": timestamp(), "mode": None}
    write_json(args.output_dir / "status.json", status)
    started = time.perf_counter()
    try:
        run(args, status)
    except BaseException as exc:
        status.update(status="failed", finished_at=timestamp(), error=str(exc),
                      traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
        write_json(args.output_dir / "status.json", status)
        raise
    status.update(status="completed", finished_at=timestamp(), elapsed_seconds=time.perf_counter() - started)
    write_json(args.output_dir / "status.json", status)
    print(f"Saved replay summary: {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
