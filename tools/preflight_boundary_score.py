#!/usr/bin/env python3
"""Verify archived-G5 initialization and three real-image steps for score C/B."""

import argparse
import gc
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def compare_predictions(actual, expected, num_queries=300):
    differences = {}
    for key in ("pred_logits", "pred_boxes"):
        value, reference = actual[key].detach().float().cpu(), expected[key].detach().float().cpu()
        require(value.shape[1] == num_queries, f"{key} must retain {num_queries} ordinary queries")
        require(bool(torch.isfinite(value).all()), f"Nonfinite {key}")
        differences[key] = float((value - reference).abs().max())
        torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-4)
    return differences


def audit_frontend(result, native_ids=None, num_queries=300, pool_size=1200):
    pool = result["pool"]
    selected = pool["selected_local"]
    batch = pool["memory"].shape[0]
    require(pool["ids"].shape == (batch, pool_size), "Unexpected candidate pool size")
    require(selected.shape == (batch, num_queries) and selected.dtype == torch.long,
            "Unexpected selected query indices")
    require(bool(((selected >= 0) & (selected < pool_size)).all()), "Selected indices out of pool range")
    ordered = selected.sort(dim=1).values
    require(bool((ordered[:, 1:] != ordered[:, :-1]).all()), "Selected indices must be unique")
    if native_ids is not None:
        require(torch.equal(pool["ids"][:, :num_queries], native_ids.to(pool["ids"].device)),
                "Pool prefix changed native Top300 ordering")
    content = pool["memory"].gather(1, selected[..., None].expand(-1, -1, pool["memory"].shape[-1]))
    references = pool["coarse_unact"].gather(1, selected[..., None].expand(-1, -1, 4))
    require(torch.equal(result["content"], content), "Decoder content differs from original memory")
    require(torch.equal(result["boxes_unact"], references), "Decoder reference differs from original coarse box")
    require(not result["content"].requires_grad and not result["boxes_unact"].requires_grad,
            "Decoder content/reference initialization must remain detached")
    return {"pool_size": pool_size, "ordinary_queries": num_queries,
            "unique_indices": True, "original_content_and_references": True}


def audit_training_output(outputs, result, num_queries=300, pool_size=1200):
    pool = result["pool"]
    batch = pool["memory"].shape[0]
    require("query_aux_outputs" not in outputs, "Old query_aux_outputs path must not be present")
    for key in ("pred_logits", "pred_boxes"):
        require(outputs[key].shape[:2] == (batch, num_queries), f"Unexpected ordinary {key} shape")
    auxiliary = outputs["enc_aux_outputs"]
    require(len(auxiliary) == 1, "Expected one dense encoder auxiliary output")
    for key, field in (("pred_logits", "logits"), ("pred_boxes", "boxes")):
        require(auxiliary[0][key].shape[:2] == (batch, pool_size), "Encoder supervision must cover the full pool")
        require(torch.equal(auxiliary[0][key], pool[field]), f"Dense encoder {key} differs from pool")
    require(torch.equal(outputs["enc_meta"]["selected_indices"], pool["selected_local"]),
            "Encoder selected-index metadata differs from decoder selection")
    dn_count, ordinary = outputs["dn_meta"]["dn_num_split"]
    require(int(dn_count) > 0 and int(ordinary) == num_queries, "DN must precede the ordinary queries")
    return {"enc_aux_queries": pool_size, "dn_queries": int(dn_count), "selected_metadata_matches": True}


def validate_losses(losses):
    require(bool(losses), "Criterion returned no losses")
    allowed = ("loss_vfl", "loss_bbox", "loss_giou", "loss_fgl", "loss_ddf")
    for key, value in losses.items():
        require(key.startswith(allowed), f"Unexpected new loss type: {key}")
        require(bool(torch.isfinite(value).all()), f"Nonfinite loss: {key}")
        if key.startswith("loss_ddf"):
            require(bool((value == 0).all()), f"DDF contributed nonzero loss: {key}")
    for prefix in allowed[:-1]:
        require(any(key.startswith(prefix) for key in losses), f"Missing original loss: {prefix}")


def unselected_logit_gradient(pool, scale):
    logits = pool["logits"]
    require(logits.grad is not None, "Pool logits received no classification gradient")
    outside = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
    outside.scatter_(1, pool["selected_local"], False)
    require(bool(outside.any()), "Pool must contain unselected candidates")
    gradient = logits.grad.detach().float()[outside] / scale
    require(bool(torch.isfinite(gradient).all()), "Unselected classification gradients are nonfinite")
    nonzero = int(torch.count_nonzero(gradient))
    require(nonzero > 0, "Unselected pool logits received zero classification gradient")
    return {"nonzero": nonzero, "norm": float(gradient.norm())}


class FrontendCapture:
    def __init__(self):
        self.result = None
        self.native_ids = None

    def __call__(self, module, inputs, output):
        self.result = output
        self.native_ids = inputs[1].detach().amax(-1).topk(300, dim=1).indices
        if output["pool"]["logits"].requires_grad:
            output["pool"]["logits"].retain_grad()

    def clear(self):
        self.result = None
        self.native_ids = None


def gradient_prefix_norm(model, prefix):
    gradients = [parameter.grad.detach().float() for name, parameter in model.named_parameters()
                 if name.startswith(prefix) and parameter.grad is not None]
    if not gradients:
        return 0.
    require(all(bool(torch.isfinite(gradient).all()) for gradient in gradients),
            f"Nonfinite parameter gradient under {prefix}")
    return float(torch.stack([gradient.square().sum() for gradient in gradients]).sum().sqrt())


def run(args, report):
    from src.core import YAMLConfig
    if __package__:
        from .train_boundary_query import criterion_inputs, guard_raw_losses, load_g5_checkpoint, optimizer_groups
    else:
        from train_boundary_query import criterion_inputs, guard_raw_losses, load_g5_checkpoint, optimizer_groups

    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False

    def config(path, training_batch=False):
        updates = {"train_dataloader": {"total_batch_size": 2, "num_workers": 0,
                                      "shuffle": False, "drop_last": True}} if training_batch else {}
        cfg = YAMLConfig(path, **updates)
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        return cfg

    cfg = config(args.config, training_batch=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    samples, targets = next(iter(loader))
    require(samples.shape[0] == 2, "Preflight requires two real training images")
    samples = samples.to(device)
    targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()} for target in targets]
    image = F.interpolate(samples[:1], size=(640, 640), mode="bilinear", align_corners=False)
    report.update(batch_shape=list(samples.shape), gt_counts=[len(target["labels"]) for target in targets],
                  image_ids=[int(target["image_id"].item()) for target in targets], groups={})

    original_cfg = config(args.g5_config)
    original = original_cfg.model
    report["g5_checkpoint_load"] = load_g5_checkpoint(original, args.checkpoint)
    original.to(device).eval()
    native_ids = []
    handle = original.decoder.enc_score_head.register_forward_hook(
        lambda module, inputs, output: native_ids.append(output.detach().amax(-1).topk(300, dim=1).indices.cpu()))
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            predictions = original(image)
        reference = {key: predictions[key].detach().cpu() for key in ("pred_logits", "pred_boxes")}
        require(len(native_ids) == 1, "Expected one native encoder scoring call")
        reference_ids = native_ids[0]
    finally:
        handle.remove()
    del original, original_cfg, predictions
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for name, group_cfg in (("boundary_score", cfg), ("pool_control", config(args.control_config))):
        torch.manual_seed(0)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = group_cfg.model
        group = {"checkpoint_load": load_g5_checkpoint(model, args.checkpoint), "steps": []}
        report["groups"][name] = group
        require(hasattr(model, "frontend"), "C/B must both construct the boundary-score frontend")
        require(not getattr(model, "requires_gt", False), "Boundary-score inference must not require GT")
        frontend_parameters = sum(parameter.numel() for parameter in model.frontend.parameters())
        require((frontend_parameters > 0) == (name == "boundary_score"), "Unexpected C/B frontend parameters")
        group["frontend_parameters"] = frontend_parameters
        if name == "boundary_score":
            require(all(not torch.count_nonzero(p).item() for p in model.frontend.delta_projection.parameters()),
                    "Boundary residual final projection must start at zero")
        query_gate = getattr(model.frontend, "query_gate", None)
        if query_gate is not None:
            require(all(not torch.count_nonzero(p).item() for p in query_gate.parameters()),
                    "Query gate must start at zero so 2*sigmoid equals one")
            group["query_gate_zero_initialized"] = True
        model.to(device).eval()
        capture = FrontendCapture()
        handle = model.frontend.register_forward_hook(capture)
        try:
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                actual = model(image)
            require(capture.result is not None, "Frontend was not called")
            group["initial_max_absolute_error"] = compare_predictions(actual, reference)
            group["initial_query_checks"] = audit_frontend(capture.result, capture.native_ids)
            pool = capture.result["pool"]
            require(torch.equal(pool["ids"].gather(1, pool["selected_local"]).cpu(), reference_ids),
                    "Initial C/B Top300 indices differ from archived G5")
            require(torch.equal(pool["logits"], pool["base_logits"]), "Initial boundary logits differ from base logits")
            require(not torch.count_nonzero(pool["boundary_delta"]).item(), "Initial boundary residual must be zero")
            group["initialization_passed"] = True
            del actual, pool
            capture.clear()
            write_report(args.output, report)
            if not args.init_only:
                criterion = group_cfg.criterion.to(device)
                base = getattr(criterion, "base_criterion", criterion)
                require(base.weight_dict.get("loss_ddf") == 0, "DDF weight must be zero")
                guard_raw_losses(base)
                criterion.train()
                model.train()
                optimizer = torch.optim.AdamW(optimizer_groups(model), betas=(.9, .999))
                scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda", init_scale=1024)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        outputs = model(samples, targets=targets)
                    query_checks = audit_frontend(capture.result, capture.native_ids)
                    query_checks.update(audit_training_output(outputs, capture.result))
                    pool = capture.result["pool"]
                    require(pool["logits"].requires_grad, "Dense logits must remain attached to autograd")
                    with torch.autocast(device_type=device.type, enabled=False):
                        losses = criterion(criterion_inputs(outputs), targets, epoch=0, step=step, global_step=step)
                        validate_losses(losses)
                        loss = sum(losses.values())
                        require(bool(torch.isfinite(loss)), "Nonfinite total loss")
                    before_scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    outside = unselected_logit_gradient(pool, before_scale)
                    prefixes = ("backbone.", "encoder.", "decoder.decoder.", "decoder.enc_score_head.",
                                "decoder.enc_bbox_head.", "refiner.")
                    gradients = {prefix: gradient_prefix_norm(model, prefix) for prefix in prefixes}
                    for prefix, norm in gradients.items():
                        require(norm > 0, f"Original branch {prefix} received no gradient")
                    if name == "boundary_score":
                        for prefix in ("frontend.delta_projection.", "frontend.projection.", "frontend.boundary_encoder."):
                            gradients[prefix] = gradient_prefix_norm(model, prefix)
                            if step > 0 or prefix == "frontend.delta_projection.":
                                require(gradients[prefix] > 0, f"Boundary branch {prefix} received no gradient at step {step}")
                        if query_gate is not None:
                            gradients["frontend.query_gate."] = gradient_prefix_norm(model, "frontend.query_gate.")
                            if step > 0:
                                require(gradients["frontend.query_gate."] > 0,
                                        f"Query gate received no gradient at step {step}")
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
                    require(bool(torch.isfinite(total_norm)), "Nonfinite global gradient norm")
                    score_weight = model.decoder.enc_score_head.weight
                    before_weight = score_weight.detach().clone()
                    scaler.step(optimizer)
                    scaler.update()
                    require(scaler.get_scale() >= before_scale, f"GradScaler skipped {name} step {step}")
                    require(not torch.equal(score_weight, before_weight), "Encoder score weight did not update")
                    row = {"step": step, "loss": float(loss.detach()),
                           "losses": {key: float(value.detach()) for key, value in losses.items()},
                           "query_checks": query_checks, "unselected_logits_gradient": outside,
                           "gradient_norms": gradients, "unclipped_global_gradient_norm": float(total_norm),
                           "scale_before": before_scale, "scale_after": scaler.get_scale(), "optimizer_updated": True}
                    group["steps"].append(row)
                    write_report(args.output, report)
                    print(f"preflight {name} step={step + 1}/3 loss={row['loss']:.6f}", flush=True)
                    del outputs, pool, losses, loss, before_weight, total_norm
                    capture.clear()
                model.eval()
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                    prediction = model(image)
                group["post_training_eval"] = audit_frontend(capture.result, capture.native_ids)
                compare_predictions(prediction, prediction)
                require("query_aux_outputs" not in prediction, "Old query auxiliary path appeared during eval")
                group["post_training_eval"]["without_targets_passed"] = True
                group["peak_allocated_mib"] = (torch.cuda.max_memory_allocated(device) / 2**20
                                               if device.type == "cuda" else None)
                del prediction, criterion, base, optimizer, scaler
                capture.clear()
        finally:
            handle.remove()
            capture.clear()
        # YAMLConfig caches model/criterion instances; release them before the next group.
        group_cfg._model = None
        group_cfg._criterion = None
        del model, capture, query_gate
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report.update({"pass": True, "training_validated": not args.init_only,
                   "scope": "initialization_only" if args.init_only else "initialization_and_three_steps_per_group"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "control-config", "g5-config", "checkpoint", "output"):
        parser.add_argument(f"--{option}", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--init-only", action="store_true", help="Check C/B/G5 FP32 initialization only; supports CPU")
    args = parser.parse_args()
    report = {"pass": False, "training_validated": False, "seed": 0, "init_only": args.init_only,
              **vars(args)}
    try:
        run(args, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        write_report(args.output, report)
        raise
    write_report(args.output, report)
    print(json.dumps({"pass": report["pass"], "scope": report["scope"], "output": args.output}), flush=True)


if __name__ == "__main__":
    main()
