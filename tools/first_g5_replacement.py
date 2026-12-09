"""Shared protocol and fixed-assignment evaluation for first-G5 replacement."""
from contextlib import contextmanager
from pathlib import Path

import torch

from src.core import YAMLConfig
from src.misc import dist_utils
from tools.evaluate_boundary_first_sampling import STAGES, _cpu, stage_geometry_records
from tools.evaluate_query_content_ablation import metric_vector
from tools.query_content_geometry import normalized_target, selected_predictions, summarize_geometry
from tools.train_pre_reference_grad import HEAD_WEIGHT

FIRST_LAYER_PREFIX = 'decoder.decoder.layers.0.'
ARMS = ('control', 'replacement')


def set_arm(model, arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown first-G5 arm: {arm}')
    module = dist_utils.de_parallel(model)
    if len(module.refiner.heads) != 6:
        raise ValueError('Expected six original G5 heads')
    module.refiner.first_layer_enabled = arm == 'control'


def configure_trainable(model):
    selected = {}
    for name, parameter in dist_utils.de_parallel(model).named_parameters():
        active = name == HEAD_WEIGHT or name.startswith(FIRST_LAYER_PREFIX)
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected[name] = parameter
    if HEAD_WEIGHT not in selected or len(selected) < 2 or selected[HEAD_WEIGHT].shape != (48, 384):
        raise ValueError('Expected the original sampler and first decoder feature layer')
    return selected


def load_experiment_state(model, checkpoint):
    if (checkpoint.get('checkpoint_role') != 'first_g5_replacement'
            or checkpoint.get('arm') not in ARMS
            or checkpoint.get('first_g5_enabled') != (checkpoint['arm'] == 'control')):
        raise ValueError('Missing or inconsistent first-G5 structural metadata')
    metric_vector(checkpoint['raw_metrics'])
    model.load_state_dict(checkpoint['model'], strict=True)
    set_arm(model, checkpoint['arm'])
    return checkpoint['raw_metrics']


def build_model(config, checkpoint):
    cfg = YAMLConfig(str(config))
    data = cfg.yaml_cfg
    data['HGNetv2']['pretrained'] = False
    data['DFINETransformer']['pre_reference_grad'] = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = cfg.model
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (source.get('checkpoint_role') != 'final_box_sampling_frozen_base_long_training'
            or source.get('epoch') != 5 or source.get('completed_epochs') != 6
            or source.get('source_epoch') != 83 or source.get('objective') != 'final_boxes'
            or source.get('trainable_keys') != [HEAD_WEIGHT]):
        raise ValueError('Expected 23181 best epoch6 raw checkpoint, AP30.303356')
    expected_metrics = source['raw_metrics']
    if abs(metric_vector(expected_metrics)[0] - .303033556226) > 1e-8:
        raise ValueError('Unexpected source raw AP; do not substitute EMA/source84')
    model.load_state_dict(source['model'], strict=True)
    if (not model.first_sampling_enabled or model.second_sampling_enabled
            or model.first_weight_enabled or model.first_sampling_head.query_projection is not None
            or model.first_sampling_head.tangent_projection is not None
            or model.frontend.content_head is not None or model.decoder.pre_reference_grad
            or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or data['DFINETransformer']['num_queries'] != 300
            or data['DFINETransformer']['num_layers'] != 6):
        raise ValueError('Expected unchanged C/G5 and the original first-layer sampler')
    set_arm(model, 'control')
    return cfg, model, dict(checkpoint=str(Path(checkpoint).resolve()), component='model',
        source_completed_epochs=90, expected_metrics=expected_metrics,
        initialized_new_keys=[], strict_load=True, state_tensors=len(source['model']))


class PairCapture:
    """Compare two FP32 AP passes using one common C-coarse assignment."""
    def __init__(self, loader, matcher, initial=False):
        self.loader, self.matcher, self.initial = loader, matcher, initial
        self.reference, self.records = [], []
        self.current, self.second, self.batch = {}, False, 0

    def frontend(self, _module, _inputs, output):
        self.current['common'] = selected_predictions(output)
        self.current['selected_indices'] = _cpu(output['pool']['selected_local'])

    def observe(self, event, payload):
        if payload.get('num_denoising', 0):
            raise ValueError('Evaluation must not contain DN queries')
        if event == 'pre_boxes':
            self.current['pre_boxes'] = _cpu(payload['boxes'])
        elif event == 'layer_boxes' and payload['layer_index'] == 0:
            self.current['first_g5'] = _cpu(payload['boxes'])
        elif event == 'first_attention' and self.initial:
            self.current['locations'] = _cpu(payload['locations'])

    def finish(self, _module, _inputs, output):
        current, self.current = self.current, {}
        current['final'] = _cpu(output['pred_boxes'])
        current['image_ids'] = [int(t['image_id'].item()) for t in self.loader.targets]
        common = current.pop('common')
        current['coarse'] = _cpu(common['pred_boxes'])
        current['coarse_logits'] = _cpu(common['pred_logits'])
        if not self.second:
            targets = [{key: value.to(common['pred_boxes'].device) for key, value in
                        normalized_target(t, self.loader.input_size_hw).items()}
                       for t in self.loader.targets]
            current['indices'] = [tuple(_cpu(v) for v in pair)
                                  for pair in self.matcher(common, targets)['indices']]
            self.reference.append(current)
            return
        reference = self.reference[self.batch]
        if reference['image_ids'] != current['image_ids']:
            raise ValueError('Paired validation image order changed')
        for key in ('coarse', 'coarse_logits', 'selected_indices'):
            if not torch.equal(reference[key], current[key]):
                raise ValueError(f'C changed between paired arms: {key}')
        if self.initial:
            for key in ('pre_boxes', 'locations'):
                if not torch.equal(reference[key], current[key]):
                    raise ValueError(f'Bypassing G5 changed an upstream tensor: {key}')
        self.records.extend(stage_geometry_records(self.loader.targets, self.loader.input_size_hw,
            reference['coarse'], reference, current, reference['indices']))
        self.batch += 1

    @contextmanager
    def attached(self, model):
        previous = model.first_sampling_observer
        model.first_sampling_observer = self.observe
        handles = [model.frontend.register_forward_hook(self.frontend),
                   model.register_forward_hook(self.finish)]
        try:
            yield self
        finally:
            model.first_sampling_observer = previous
            for handle in handles:
                handle.remove()

    def result(self):
        if self.batch != len(self.reference) or not self.batch:
            raise ValueError('Incomplete paired evaluation')
        gathered = dist_utils.all_gather(self.records)
        unique = {}
        for rows in gathered:
            for row in rows:
                unique.setdefault(row['image_id'], row)
        records = [unique[key] for key in sorted(unique)]
        if len(records) != 548:
            raise ValueError('Expected 548 unique validation images')
        return dict(passed=True, unique_images=548, c_selection_equal=True,
            upstream_equal_required=self.initial,
            comparison='replacement minus control; same C-coarse Hungarian pairs at every stage',
            first_g5_stage='First-layer output; replacement has NO first-layer G5 refinement',
            geometry={stage: summarize_geometry([row['stages'][stage] for row in records])
                      for stage in STAGES}), records
