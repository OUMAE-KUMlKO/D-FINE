#!/usr/bin/env python3
"""Cache frozen first-layer content and C evidence for a short offline probe."""
import argparse
import functools
import json
import os
from pathlib import Path
import sys

import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Subset

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))
from tools.query_boundary_content import CapturingAttentionCore
from tools.query_representation_metrics import box_iou


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def cpu(value):
    return value.detach().as_subclass(torch.Tensor).cpu().clone()


def xyxy(boxes):
    return torch.cat((boxes[..., :2] - boxes[..., 2:] / 2,
                      boxes[..., :2] + boxes[..., 2:] / 2), dim=-1)


def cache_summary(root, split, expected_images):
    unique, observed, pairs, zero_pairs, gt_count = {}, 0, 0, 0, 0
    for rank in range(8):
        rows = torch.load(root / f'cache_{split}_rank{rank}.pt',
                          map_location='cpu', weights_only=False)
        for row in rows:
            observed += 1
            if row['image_id'] in unique:
                continue
            unique[row['image_id']] = row['image_name']
            pairs += len(row['query_indices'])
            zero_pairs += int((row['coarse_iou'] == 0).sum())
            gt_count += len(row['target_labels'])
        del rows
    if len(unique) != expected_images:
        raise ValueError(f'{split}: expected {expected_images} unique images, got {len(unique)}')
    return dict(images=len(unique), observed_images=observed,
                padding_images=observed-len(unique), pairs=pairs,
                zero_iou_pairs=zero_pairs, gt_count=gt_count,
                image_ids=sorted(unique), image_names=[unique[key] for key in sorted(unique)])


@torch.no_grad()
def run(args):
    frozen = Path(args.frozen_source).resolve()
    sys.path.insert(0, str(frozen))
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.zoo.dfine.utils import inverse_sigmoid
    import src
    if not Path(src.__file__).resolve().is_relative_to(frozen):
        raise ValueError('Model code must come from the retained frozen source')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one full eight-GPU node')
    root = Path(args.output_dir).resolve()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    handles, cross_attn, original_core = [], None, None
    failed = False
    try:
        cfg = YAMLConfig(str(frozen / 'configs/final_boxes40.yml'))
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        options = cfg.yaml_cfg['DFINEBoundaryScore']
        if (not options['first_sampling'] or not options['use_boundary_score']
                or options['second_sampling'] or options['use_query_content']
                or cfg.yaml_cfg['DFINETransformer']['num_queries'] != 300
                or cfg.yaml_cfg['DFINETransformer']['num_layers'] != 6
                or cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
            raise ValueError('Expected unchanged C, first sampling, 300 queries and six G5 layers')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        expected = checkpoint['raw_metrics']['coco_eval_bbox']
        if (abs(expected[0]-.303033556226) > 1e-8 or checkpoint['epoch'] != 5
                or len(checkpoint['model']) != 1272):
            raise ValueError('Expected retained AP30.3034 raw checkpoint')
        model = cfg.model
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        model.float().to(device).eval().requires_grad_(False)
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        val_dataset = val_loader.dataset
        if len(val_dataset) != 548:
            raise ValueError('Expected the full 548-image validation set')

        train_cfg = YAMLConfig(str(frozen / 'configs/final_boxes40.yml'))
        train_options = cfg.yaml_cfg['train_dataloader']['dataset']
        for key in ('img_folder', 'ann_file'):
            train_cfg.yaml_cfg['val_dataloader']['dataset'][key] = train_options[key]
        raw_train_loader = train_cfg.val_dataloader
        train_dataset = raw_train_loader.dataset
        train_indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(0))
        train_indices = sorted(train_indices[:args.train_images].tolist())
        if len(train_indices) != args.train_images:
            raise ValueError('Not enough training images')
        val_names = {Path(val_dataset.coco.imgs[key]['file_name']).name for key in val_dataset.ids}
        train_names = {Path(train_dataset.coco.imgs[train_dataset.ids[i]]['file_name']).name
                       for i in train_indices}
        if val_names & train_names:
            raise ValueError('Training and held-out image basenames overlap')
        train_loader = DataLoader(Subset(train_dataset, train_indices),
            batch_size=raw_train_loader.batch_size, shuffle=False, drop_last=False,
            collate_fn=raw_train_loader.collate_fn, num_workers=raw_train_loader.num_workers,
            pin_memory=raw_train_loader.pin_memory)
        train_loader = dist_utils.warp_loader(train_loader, shuffle=False)
        postprocessor = cfg.postprocessor.to(device).eval()
        evaluator = cfg.evaluator
        evaluator.cleanup()
        captured = {}
        readout_input_checks = {'score': False, 'bbox': False}
        first_layer = model.decoder.decoder.layers[0]
        cross_attn = first_layer.cross_attn
        original_core = cross_attn.ms_deformable_attn_core
        if cross_attn.method != 'default' or list(cross_attn.num_points_list) != [3, 6, 3]:
            raise ValueError('Expected first-layer bilinear sampling with [3,6,3] points')
        core = CapturingAttentionCore()
        cross_attn.ms_deformable_attn_core = functools.partial(core, method='default')

        def capture_frontend(_module, _inputs, output):
            selected = output['pool']['selected_local']
            logits = output['enc_logits']
            captured['coarse_boxes'] = cpu(output['boxes_unact'].sigmoid())
            captured['reference_logits'] = cpu(inverse_sigmoid(output['boxes_unact'].sigmoid()))
            captured['coarse_logits'] = cpu(logits.gather(
                1, selected[..., None].expand(-1, -1, logits.shape[-1])))
            captured['evidence'] = cpu(output['pool']['selected_boundary_evidence'].flatten(2))

        def capture_query(_module, _inputs, output):
            captured['q'] = cpu(output)
            captured['content'] = cpu(core.scale_content)
            captured['mass'] = cpu(core.scale_mass)

        def check_readout_input(name):
            def check(_module, inputs):
                if not readout_input_checks[name]:
                    if not torch.equal(cpu(inputs[0]), captured['q']):
                        raise ValueError(f'Cached q does not match native {name} head input')
                    readout_input_checks[name] = True
            return check

        handles.append(model.frontend.register_forward_hook(capture_frontend))
        handles.append(first_layer.register_forward_hook(capture_query))
        handles.append(model.decoder.dec_score_head[0].register_forward_pre_hook(check_readout_input('score')))
        handles.append(model.decoder.pre_bbox_head.register_forward_pre_hook(check_readout_input('bbox')))
        if dist_utils.is_main_process():
            torch.save(dict(score_head={k: cpu(v) for k, v in model.decoder.dec_score_head[0].state_dict().items()},
                bbox_head={k: cpu(v) for k, v in model.decoder.pre_bbox_head.state_dict().items()},
                score_architecture='Linear(256,10)', bbox_architecture='MLP(256,256,4,3), ReLU',
                source=str(frozen), checkpoint=args.checkpoint, component='model'), root / 'readout.pt')

        actual, deviation = None, None
        for split, loader, dataset in (('val', val_loader, val_dataset),
                                        ('train', train_loader, train_dataset)):
            records = []
            for batch, (samples, targets) in enumerate(loader):
                captured.clear()
                samples = samples.to(device)
                output = model(samples)
                if split == 'val':
                    sizes = torch.stack([target['orig_size'] for target in targets]).to(device)
                    results = postprocessor(output, sizes)
                    evaluator.update({int(target['image_id'].item()): result
                                      for target, result in zip(targets, results)})
                height, width = samples.shape[-2:]
                for index, target in enumerate(targets):
                    image_id = int(target['image_id'].item())
                    gt_xyxy = cpu(target['boxes']).float() / torch.tensor([width, height, width, height])
                    gt_boxes = torch.cat(((gt_xyxy[:, :2] + gt_xyxy[:, 2:]) / 2,
                                          gt_xyxy[:, 2:] - gt_xyxy[:, :2]), dim=-1)
                    coarse = captured['coarse_boxes'][index]
                    iou = box_iou(xyxy(coarse), gt_xyxy)
                    query_indices, gt_indices = linear_sum_assignment(-iou)
                    row = dict(image_id=image_id, split=split,
                        image_name=Path(dataset.coco.imgs[image_id]['file_name']).name,
                        input_hw=(height, width),
                        target_boxes=gt_boxes, target_labels=cpu(target['labels']).long(),
                        target_area=cpu(target['area']).float(), orig_size=cpu(target['orig_size']),
                        query_indices=torch.from_numpy(query_indices),
                        gt_indices=torch.from_numpy(gt_indices),
                        coarse_iou=torch.from_numpy(iou[query_indices, gt_indices]).float())
                    for key, value in captured.items():
                        row[key] = value[index].clone()
                    if (row['q'].shape != (300, 256) or row['content'].shape != (300, 3, 256)
                            or row['evidence'].shape != (300, 384) or row['mass'].shape != (300, 8, 3)):
                        raise ValueError('Unexpected first-layer cache dimensions')
                    records.append(row)
                if batch % 5 == 0:
                    print(json.dumps(dict(phase='capture', split=split, batch=batch+1,
                                          batches=len(loader), rank_images=len(records))), flush=True)
            torch.save(records, root / f'cache_{split}_rank{dist_utils.get_rank()}.pt')
            del records
            if split == 'val':
                evaluator.synchronize_between_processes()
                evaluator.accumulate()
                evaluator.summarize()
                actual = evaluator.coco_eval['bbox'].stats.tolist()
                deviation = max(abs(a-b) for a, b in zip(actual, expected))
                if len(actual) != 12 or deviation > 1e-8:
                    raise ValueError(f'Original raw metrics did not reproduce: {deviation}')
        torch.distributed.barrier()
        if dist_utils.is_main_process():
            summaries = {split: cache_summary(root, split, count)
                         for split, count in (('val', 548), ('train', args.train_images))}
            if summaries['val']['gt_count'] != 38759:
                raise ValueError('Expected 38759 validation GT instances')
            write_json(root / 'capture_report.json', dict(passed=True,
                checkpoint=args.checkpoint, component='model', source=str(frozen),
                source_module=src.__file__, strict_load=True, state_tensors=1272,
                precision='FP32', world_size=8, original_coco_eval_bbox=actual,
                expected_coco_eval_bbox=expected, max_metric_deviation=deviation,
                native_readout_input_exact_checks=readout_input_checks,
                detector_trained=False, modified_predictions=False,
                train_selection='torch.randperm(seed=0), first requested indices, sorted for capture',
                disjoint_image_basenames=True, transforms='original deterministic validation Resize640',
                correspondence='fixed C coarse boxes: Hungarian maximum total IoU, including zero IoU',
                summaries=summaries))
            print(json.dumps(dict(phase='capture_completed', output=str(root))), flush=True)
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        write_json(root / f'capture_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        for handle in handles:
            handle.remove()
        if cross_attn is not None and original_core is not None:
            cross_attn.ms_deformable_attn_core = original_core
        if failed:
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-source', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--train-images', type=int, default=256)
    run(parser.parse_args())
