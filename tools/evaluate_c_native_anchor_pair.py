"""FP32 accuracy and candidate coverage for the C native-score anchor pair."""
import torch

from tools.c_selection_diagnostic_stats import summarize_selection
from tools.evaluate_c_reranking_strength import RecordingLoader, add_counts, annotation_boxes


class _CoverageRecorder:
    def __init__(self):
        self.targets = None
        self.records = {}

    def capture(self, _module, _inputs, output):
        if self.targets is None:
            return
        pool = output['pool']
        for index, target in enumerate(self.targets):
            record = {name: pool[name][index].detach().cpu()
                      for name in ('ids', 'boxes', 'base_logits', 'selected_local')}
            if (record['boxes'].shape != (1200, 4)
                    or record['selected_local'].shape != (300,)):
                raise ValueError('Expected the actual C Top1200 pool and 300 selected candidates')
            self.records[int(target['image_id'])] = record
        # Returning None preserves every frontend output and decoder input.


def _aggregate_coverage(shards, coco):
    records = {}
    for shard in shards:
        for image_id, record in shard.items():
            # DistributedSampler pads four image IDs; count each GT only once.
            records.setdefault(image_id, record)
    if len(records) != 548:
        raise ValueError(f'Expected 548 unique observed images, found {len(records)}')
    aggregate = {}
    native = torch.arange(300)
    for image_id, record in records.items():
        base_order = record['base_logits'].amax(-1).argsort(descending=True, stable=True)[:300]
        if not torch.equal(base_order.sort().values, native):
            raise ValueError('Pool prefix must retain the original encoder Top300 set')
        boxes = record['boxes']
        xyxy = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2,
                          boxes[:, :2] + boxes[:, 2:] / 2), dim=-1)
        gt, small = annotation_boxes(coco, image_id)
        counts = summarize_selection(xyxy, {'0': native, '1': record['selected_local']}, gt, small)
        row = {name: counts[name] for name in ('images', 'gt_count', 'pool_count')}
        row.update(pool1200=counts['pool'], native300=counts['selections']['0'],
                   selected300=counts['selections']['1'],
                   selected_vs_native=counts['comparisons']['1']['vs_0'])
        aggregate = add_counts(aggregate, row)
    return aggregate


def evaluate_model(cfg, model, criterion, loader, device, epoch):
    """Evaluate the supplied weights without alpha interventions or updates.

    All ranks return twelve metrics and local G5 execution counts. Rank zero
    additionally returns deduplicated candidate coverage for all 548 images.
    Parameter requires-grad flags are restored; the caller restores train mode.
    """
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.train_g5_wide_evidence_full120 import (
        evaluation_parameters, validate_cache_counts, wide_training_context,
    )

    if (dist_utils.get_world_size() != 8 or len(loader.dataset) != 548
            or loader.batch_size != 4 or loader.drop_last):
        raise ValueError('Expected one eight-GPU node, global val batch32 and all 548 images')
    if (not model.frontend.use_boundary_score or model.frontend.pool_size != 1200
            or model.frontend.num_queries != 300 or model.frontend.selection_penalty != 0):
        raise ValueError('Expected the original C reranking frontend')
    parameter_flags = tuple(parameter.requires_grad for parameter in model.parameters())
    recorder = _CoverageRecorder()
    handle = model.frontend.register_forward_hook(recorder.capture)
    model.eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    try:
        with evaluation_parameters(model), wide_training_context(model, checkpoint_encoding=False) as context:
            with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
                metrics, evaluator = evaluate(model, criterion, postprocessor,
                    RecordingLoader(loader, recorder), cfg.evaluator, device,
                    epoch=epoch, use_wandb=False)
            execution = validate_cache_counts(context.report())
    finally:
        handle.remove()
        recorder.targets = None
    if parameter_flags != tuple(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError('Evaluation must restore all parameter requires-grad flags')
    actual = list(map(float, metrics['coco_eval_bbox']))
    if len(actual) != 12 or not torch.isfinite(torch.tensor(actual)).all():
        raise RuntimeError('Expected twelve finite COCO bbox metrics')
    evaluated_ids = set(map(int, evaluator.coco_eval['bbox'].params.imgIds))
    if len(evaluated_ids) != 548:
        raise RuntimeError('Accuracy evaluation must include all 548 unique images')
    shards = [None] * dist_utils.get_world_size()
    torch.distributed.all_gather_object(shards, recorder.records)
    result = dict(metrics12=actual, images=548, unique_evaluated_images=len(evaluated_ids),
        world_size=8, global_batch_size=32, per_gpu_batch_size=4, dtype='float32', autocast=False,
        evaluation_component='provided_model', requires_grad_restored=True,
        scoring_intervention=False, execution=execution)
    if dist_utils.is_main_process():
        result['candidate_coverage'] = _aggregate_coverage(shards, loader.dataset.coco)
    return result
