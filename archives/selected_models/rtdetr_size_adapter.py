"""Evaluate a frozen RT-DETR archive with its native EMA model and loader.

The caller selects the frozen source on sys.path, changes into that source,
and installs the size-metric CocoEvaluator hook before calling ``run``.
Launch with single-node torchrun, using the archived RT-DETR environment.
"""


def run(record, output_dir):
    """Return native ``(stats, evaluator)`` without updating archived results.

    Required record fields: config, checkpoint, seed, nproc, eval_batch,
    weights (``ema``). eval_batch is the batch size per process. source_dir
    is handled by the caller. output_dir must be a new evaluation directory.
    """
    import torch

    from src.core import YAMLConfig
    from src.data import get_coco_api_from_dataset
    from src.misc import dist
    from src.solver import det_engine
    from src.solver.solver import BaseSolver

    if record["weights"] != "ema":
        raise ValueError("Archived RT-DETR best checkpoints require EMA evaluation")

    cfg = YAMLConfig(record["config"])
    cfg.output_dir = str(output_dir)
    cfg.yaml_cfg["output_dir"] = str(output_dir)
    cfg.resume = cfg.tuning = ""
    cfg.yaml_cfg["resume"] = cfg.yaml_cfg["tuning"] = ""
    for backbone in ("PResNet", "HGNetv2"):
        if backbone in cfg.yaml_cfg:
            cfg.yaml_cfg[backbone]["pretrained"] = False
    cfg.yaml_cfg["val_dataloader"]["batch_size"] = int(record["eval_batch"])

    try:
        if not dist.init_distributed():
            raise RuntimeError("RT-DETR evaluation requires single-node GPU torchrun")
        if dist.get_world_size() != int(record["nproc"]):
            raise ValueError("torchrun world size differs from the evaluation record")
        dist.set_seed(int(record["seed"]))

        solver = BaseSolver(cfg)
        solver.eval()
        state = torch.load(record["checkpoint"], map_location="cpu")
        # Native ModelEMA delegates to module.load_state_dict(strict=True).
        solver.ema.load_state_dict(state["ema"])
        del state
        result = det_engine.evaluate(
            solver.ema.module,
            solver.criterion,
            solver.postprocessor,
            solver.val_dataloader,
            get_coco_api_from_dataset(solver.val_dataloader.dataset),
            solver.device,
            solver.output_dir,
        )
        torch.distributed.barrier()
        return result
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
