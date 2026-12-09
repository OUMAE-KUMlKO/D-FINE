"""Paired receiver adaptation with a training-only query-instance objective."""
from contextlib import contextmanager

import torch
from torch import nn

from src.misc import dist_utils
from tools.evaluate_query_content_ablation import metric_vector
from tools.first_g5_replacement import build_model as build_frozen_model
from tools.query_content_match_experiment import ContentPairCapture
from tools.query_content_geometry import normalized_target
from tools.query_instance_features import InstanceFeatureCapture, instance_feature_loss

ARMS = ('control', 'instance')
DECODER_PREFIX = 'decoder.decoder.layers.0.'
RECEIVER_PREFIXES = tuple(DECODER_PREFIX + name + '.'
                          for name in ('gateway', 'linear1', 'linear2', 'norm3'))


def set_arm(model, arm):
    """Record the training arm without changing any forward-path switch."""
    if arm not in ARMS:
        raise ValueError(f'Unknown instance-pair arm: {arm}')
    module = dist_utils.de_parallel(model)
    if len(module.refiner.heads) != 6:
        raise ValueError('Expected six original G5 heads')
    module.query_instance_arm = arm


def configure_trainable(model, arm):
    set_arm(model, arm)
    module = dist_utils.de_parallel(model)
    selected = {}
    for name, parameter in module.named_parameters():
        active = name.startswith(RECEIVER_PREFIXES)
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected[name] = parameter
    if not all(any(name.startswith(prefix) for name in selected) for prefix in RECEIVER_PREFIXES):
        raise ValueError('Expected gateway, linear1, linear2 and norm3 of the first decoder layer')
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()
    return selected


def _receiver_parameters(selected):
    if not selected or any(not name.startswith(RECEIVER_PREFIXES) for name in selected):
        raise ValueError('Expected only first-layer receiver parameters in the decoder group')
    return list(selected.values())


def optimizer_for(selected):
    return torch.optim.AdamW([dict(params=_receiver_parameters(selected), name='decoder', lr=1e-5)],
                             weight_decay=1.25e-4, betas=(.9, .999))


def clip_groups(selected):
    parameters = _receiver_parameters(selected)
    for name, parameter in selected.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/nonfinite trainable gradient: {name}')
    return {'decoder': float(torch.nn.utils.clip_grad_norm_(parameters, .1))}


def build_model(config, checkpoint):
    # The runner imports this helper with the retained original source first.
    cfg, model, provenance = build_frozen_model(config, checkpoint)
    options = cfg.yaml_cfg['DFINEBoundaryScore']
    attention = model.decoder.decoder.layers[0].cross_attn
    if (options.get('g5_query_feedback', False) or options.get('second_sampling_stateful', False)
            or not options.get('use_boundary_score') or options.get('query_pool_size') != 1200
            or getattr(model, 'g5_query_feedback_head', None) is not None
            or getattr(attention, 'content_match_head', None) is not None):
        raise ValueError('Expected unchanged C, sampler and G5 without any content-match or feedback head')
    if (len(model.state_dict()) != 1272 or provenance.get('state_tensors') != 1272
            or provenance.get('component') != 'model' or provenance.get('strict_load') is not True
            or provenance.get('initialized_new_keys') != []):
        raise ValueError('Expected strict restoration of all 1272 original raw model state tensors')
    selected = configure_trainable(model, 'control')
    trainable_parameters = sum(parameter.numel() for parameter in selected.values())
    if len(selected) != 10 or trainable_parameters != 789248:
        raise ValueError('Expected exactly 789248 receiver parameters in 10 tensors')
    provenance.update(original_tensors=1272, strict_existing_tensors=True, new_parameters=0,
        trainable_parameters=trainable_parameters, trainable_tensors=len(selected),
        first_g5_enabled=True, receiver_prefixes=list(RECEIVER_PREFIXES),
        instance_loss_enabled=False, inference_architecture_unchanged=True)
    return cfg, model, provenance


def load_experiment_state(model, checkpoint, arm):
    if (arm not in ARMS or checkpoint.get('checkpoint_role') != 'query_instance_pair'
            or checkpoint.get('arm') != arm or checkpoint.get('completed_epochs') != 3
            or checkpoint.get('epoch') != 2 or checkpoint.get('first_g5_enabled') is not True
            or checkpoint.get('instance_loss_enabled') != (arm == 'instance')
            or checkpoint.get('optimizer_updates') != 1212 or checkpoint.get('skipped_updates') != 0):
        raise ValueError('Expected the fixed third-epoch raw endpoint with valid instance-pair metadata')
    metric_vector(checkpoint['raw_metrics'])
    model.load_state_dict(checkpoint['model'], strict=True)
    set_arm(model, arm)
    return checkpoint['raw_metrics']


class InstancePairCapture(ContentPairCapture):
    """Retain the common C assignment, stage geometry and classification diagnostics."""
    def __init__(self, loader, matcher, initial=False):
        super().__init__(loader, matcher, initial=initial)
        self.features = InstanceFeatureCapture()

    @contextmanager
    def attached(self, model):
        try:
            with self.features.attached(model), super().attached(model):
                yield self
        finally:
            self.features.clear()

    def finish(self, module, inputs, output):
        if self.features.early is None or self.features.late is None:
            raise RuntimeError('Missing first/final decoder features for paired diagnostics')
        self.current['early_features'] = self.features.early.detach().cpu()
        self.current['late_features'] = self.features.late.detach().cpu()
        self.features.clear()
        representation = []
        if self.second:
            reference = self.reference[self.batch]
            for index, target in enumerate(self.loader.targets):
                normalized = [normalized_target(target, self.loader.input_size_hw)]
                indices = [reference['indices'][index]]
                early_predictions = {'pred_boxes': reference['pre_boxes'][index:index + 1]}
                final_predictions = {'pred_boxes': reference['final'][index:index + 1],
                                     'pred_logits': reference['final_logits'][index:index + 1]}
                keys = reference['late_features'][index:index + 1]
                row = {}
                for side, features in (('off', reference['early_features']),
                                       ('on', self.current['early_features'])):
                    _, _, stats = instance_feature_loss(features[index:index + 1], keys,
                        early_predictions, final_predictions, normalized, indices, indices)
                    row[side] = {name: float(value) for name, value in stats.items()}
                representation.append(row)
        super().finish(module, inputs, output)
        if self.second:
            for row, statistics in zip(self.records[-len(representation):], representation):
                row['representation'] = statistics

    def result(self):
        report, records = super().result()
        report.update(comparison='instance minus control; common C-coarse Hungarian pairs',
            instance_loss_training_only=True, inference_architecture_unchanged=True)
        report['subgroup_definition'] = ('Baseline is the first pass (control or retained source); '
            'small uses original GT area <1024; baseline-final-good requires IoU>=0.5 and '
            'correct top1 GT class; IoU improved/worsened fractions use tolerance 1e-6 '
            'and matched-pair denominators')
        denominators = dict(consistency='anchor_count', contrast='anchor_count',
            positive_cosine='anchor_count', hardest_negative_cosine='anchors_with_negatives',
            margin='anchors_with_negatives')
        representation = dict(
            definition='Both arms use first-pass final decoder features as fixed teacher keys.',
            correspondence=('Fixed first-pass C-coarse Hungarian GT/query pairs at both layers; '
                'same GT and same query slot. This diagnostic differs from training, which uses '
                'separate early/final layer Hungarian assignments.'),
            eligibility=('Fixed first-pass predictions only: final IoU>=0.5 and correct top1 GT '
                'class, early pre-G5 IoU>=0.3, and final IoU>=early IoU. Negatives are other '
                'reliable instances of the same class and image.'),
            metric_denominators=denominators)
        for side in ('off', 'on'):
            values = {name: sum(row['representation'][side][name] for row in records)
                      for name in records[0]['representation'][side]}
            for name, denominator in denominators.items():
                count = values[denominator]
                values[name + '_mean'] = values[name + '_sum'] / count if count else None
            representation[side] = values
        representation['delta'] = {name + '_mean': (
            representation['on'][name + '_mean'] - representation['off'][name + '_mean']
            if representation['off'][name + '_mean'] is not None
            and representation['on'][name + '_mean'] is not None else None) for name in denominators}
        report['representation'] = representation
        return report, records
