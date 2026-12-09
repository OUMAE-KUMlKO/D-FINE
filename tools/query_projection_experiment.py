"""Compare direct and projected instance supervision with the same receiver."""
from copy import deepcopy

import torch
from torch import nn

from src.misc import dist_utils
from tools.evaluate_query_content_ablation import metric_vector
from tools.query_content_geometry import normalized_target
from tools.query_instance_experiment import (
    DECODER_PREFIX, RECEIVER_PREFIXES, InstancePairCapture,
    build_model as build_instance_model,
)
from tools.query_instance_features import instance_feature_loss

ARMS = ('direct', 'projected')
PROJECTION_PREFIX = 'instance_projection.'
PROJECTION_SHAPES = {
    PROJECTION_PREFIX + 'fc1.weight': (128, 256),
    PROJECTION_PREFIX + 'fc1.bias': (128,),
    PROJECTION_PREFIX + 'fc2.weight': (64, 128),
    PROJECTION_PREFIX + 'fc2.bias': (64,),
}


def set_arm(model, arm):
    """Record supervision choice without changing the detector forward path."""
    if arm not in ARMS:
        raise ValueError(f'Unknown projection-pair arm: {arm}')
    module = dist_utils.de_parallel(model)
    if len(module.refiner.heads) != 6:
        raise ValueError('Expected six original G5 heads')
    if getattr(module, 'instance_projection', None) is None:
        raise ValueError('Expected the training-only instance projection')
    module.query_projection_arm = arm


def configure_trainable(model, arm):
    set_arm(model, arm)
    module = dist_utils.de_parallel(model)
    selected = {}
    for name, parameter in module.named_parameters():
        active = name.startswith(RECEIVER_PREFIXES) or (arm == 'projected' and name in PROJECTION_SHAPES)
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected[name] = parameter
    if not all(any(name.startswith(prefix) for name in selected) for prefix in RECEIVER_PREFIXES):
        raise ValueError('Expected gateway, linear1, linear2 and norm3 of the first decoder layer')
    if arm == 'projected' and not set(PROJECTION_SHAPES).issubset(selected):
        raise ValueError('Missing instance projection parameters')
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()
    return selected


def receiver_parameters(selected):
    """Detector gradient calibration excludes the projection parameters."""
    if any(not name.startswith(RECEIVER_PREFIXES) and name not in PROJECTION_SHAPES for name in selected):
        raise ValueError('Unexpected parameter outside the receiver/projection groups')
    receiver = {name: parameter for name, parameter in selected.items()
                if name.startswith(RECEIVER_PREFIXES)}
    if not receiver:
        raise ValueError('Expected first-layer receiver parameters')
    return receiver


def parameter_groups(selected):
    groups = {'decoder': list(receiver_parameters(selected).values())}
    projection = [parameter for name, parameter in selected.items() if name in PROJECTION_SHAPES]
    if projection:
        if len(projection) != len(PROJECTION_SHAPES):
            raise ValueError('Expected all four projection tensors in the projection group')
        groups['projection'] = projection
    return groups


def optimizer_for(selected):
    groups = [dict(params=parameters, name=name, lr=1e-5 if name == 'decoder' else 1e-4)
              for name, parameters in parameter_groups(selected).items()]
    return torch.optim.AdamW(groups, weight_decay=1.25e-4, betas=(.9, .999))


def clip_groups(selected):
    groups = parameter_groups(selected)
    for name, parameter in selected.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/nonfinite trainable gradient: {name}')
    return {name: float(torch.nn.utils.clip_grad_norm_(parameters, .1))
            for name, parameters in groups.items()}


def build_model(config, checkpoint):
    """Strictly restore the retained raw detector before attaching a projection."""
    from tools.query_instance_projection import install_projection

    cfg, model, provenance = build_instance_model(config, checkpoint)
    source = {key: value.clone() for key, value in model.state_dict().items()}
    if len(source) != 1272:
        raise ValueError('Expected all 1272 original raw model state tensors')
    install_projection(model)
    state = model.state_dict()
    new = set(state) - set(source)
    if new != set(PROJECTION_SHAPES) or any(key not in state for key in source):
        raise ValueError('Only the four training-only projection tensors may be added')
    for key, shape in PROJECTION_SHAPES.items():
        if tuple(state[key].shape) != shape:
            raise ValueError(f'Unexpected projection tensor shape: {key}')
    if any(not torch.equal(state[key], value) for key, value in source.items()):
        raise ValueError('Attaching the projection changed original detector tensors')
    selected = configure_trainable(model, 'direct')
    count = sum(parameter.numel() for parameter in selected.values())
    if len(selected) != 10 or count != 789248:
        raise ValueError('Expected exactly 789248 receiver parameters in 10 tensors')
    projection_count = sum(parameter.numel() for parameter in model.instance_projection.parameters())
    if projection_count != 41152:
        raise ValueError('Expected exactly 41152 training-only projection parameters')
    provenance.update(initialized_new_keys=sorted(new), original_tensors=1272,
        strict_existing_tensors=True, new_parameters=projection_count,
        trainable_parameters=count, trainable_tensors=len(selected),
        receiver_prefixes=list(RECEIVER_PREFIXES), projection_prefix=PROJECTION_PREFIX,
        instance_loss_enabled=True, projection_supervision=False,
        first_g5_enabled=True, inference_architecture_unchanged=True)
    return cfg, model, provenance


def load_experiment_state(model, checkpoint, arm):
    if (arm not in ARMS or checkpoint.get('checkpoint_role') != 'query_projection_pair'
            or checkpoint.get('arm') != arm or checkpoint.get('completed_epochs') != 3
            or checkpoint.get('epoch') != 2 or checkpoint.get('first_g5_enabled') is not True
            or checkpoint.get('projection_supervision') != (arm == 'projected')
            or checkpoint.get('optimizer_updates') != 1212 or checkpoint.get('skipped_updates') != 0):
        raise ValueError('Expected the fixed third-epoch raw endpoint with valid projection-pair metadata')
    metric_vector(checkpoint['raw_metrics'])
    model.load_state_dict(checkpoint['model'], strict=True)
    set_arm(model, arm)
    return checkpoint['raw_metrics']


def load_control_reference(model, checkpoint):
    """Load the retained previous control; only the new projection may be absent."""
    if (checkpoint.get('checkpoint_role') != 'query_instance_pair'
            or checkpoint.get('arm') != 'control' or checkpoint.get('completed_epochs') != 3
            or checkpoint.get('epoch') != 2 or checkpoint.get('first_g5_enabled') is not True
            or checkpoint.get('instance_loss_enabled') is not False
            or checkpoint.get('optimizer_updates') != 1212 or checkpoint.get('skipped_updates') != 0):
        raise ValueError('Expected the previous fixed third-epoch raw control endpoint')
    metric_vector(checkpoint['raw_metrics'])
    source, expected = checkpoint['model'], model.state_dict()
    projection_keys = {name for name in expected if name.startswith(PROJECTION_PREFIX)}
    if (projection_keys != set(PROJECTION_SHAPES) or len(source) != 1272
            or set(source) != set(expected) - projection_keys):
        raise ValueError('Only the four projection tensors may be absent from the original control')
    for name, value in source.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f'Original control state mismatch: {name}')
    loaded = model.load_state_dict(source, strict=False)
    if set(loaded.missing_keys) != projection_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected control reference load: {loaded}')
    return checkpoint['raw_metrics']


class ProjectionPairCapture(InstancePairCapture):
    """Keep native diagnostics and add a shared, frozen projection-space view."""
    def __init__(self, loader, matcher, projection, initial=False):
        super().__init__(loader, matcher, initial=initial)
        self.projection = deepcopy(projection).to(device='cpu', dtype=torch.float32).eval()
        self.projection.requires_grad_(False)

    def finish(self, module, inputs, output):
        projected = []
        if self.second:
            if self.features.early is None:
                raise RuntimeError('Missing first decoder features for projected diagnostics')
            # Reuse this CPU copy in the native diagnostic in the parent.
            self.features.early = self.features.early.detach().cpu()
            reference = self.reference[self.batch]
            with torch.no_grad():
                for index, target in enumerate(self.loader.targets):
                    normalized = [normalized_target(target, self.loader.input_size_hw)]
                    indices = [reference['indices'][index]]
                    early_predictions = {'pred_boxes': reference['pre_boxes'][index:index + 1]}
                    final_predictions = {'pred_boxes': reference['final'][index:index + 1],
                                         'pred_logits': reference['final_logits'][index:index + 1]}
                    keys = self.projection(reference['late_features'][index:index + 1].float())
                    row = {}
                    for side, features in (('off', reference['early_features']),
                                           ('on', self.features.early)):
                        anchors = self.projection(features[index:index + 1].float())
                        _, _, stats = instance_feature_loss(anchors, keys, early_predictions,
                            final_predictions, normalized, indices, indices)
                        row[side] = {name: float(value) for name, value in stats.items()}
                    projected.append(row)
        super().finish(module, inputs, output)
        if self.second:
            for row, statistics in zip(self.records[-len(projected):], projected):
                row['projected_representation'] = statistics

    def result(self):
        report, records = super().result()
        report.update(comparison='projected minus direct; common C-coarse Hungarian pairs',
            projection_training_only=True)
        denominators = report['representation']['metric_denominators']
        representation = dict(
            definition=('Both arms use the same frozen projection and first-pass final decoder '
                        'features as fixed teacher keys.'),
            correspondence=report['representation']['correspondence'],
            eligibility=report['representation']['eligibility'],
            metric_denominators=dict(denominators))
        for side in ('off', 'on'):
            values = {name: sum(row['projected_representation'][side][name] for row in records)
                      for name in records[0]['projected_representation'][side]}
            for name, denominator in denominators.items():
                count = values[denominator]
                values[name + '_mean'] = values[name + '_sum'] / count if count else None
            representation[side] = values
        representation['delta'] = {name + '_mean': (
            representation['on'][name + '_mean'] - representation['off'][name + '_mean']
            if representation['off'][name + '_mean'] is not None
            and representation['on'][name + '_mean'] is not None else None) for name in denominators}
        report['projected_representation'] = representation
        return report, records
