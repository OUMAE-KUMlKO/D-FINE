"""Matched first-layer receiver adaptation with optional sampled-content weights."""
import torch
from torch import nn

from src.misc import dist_utils
from tools.diagnose_final_sampling_long import classification_record
from tools.evaluate_query_content_ablation import metric_vector
from tools.first_g5_replacement import PairCapture, build_model as build_frozen_model

ARMS = ('control', 'content')
DECODER_PREFIX = 'decoder.decoder.layers.0.'
RECEIVER_PREFIXES = tuple(DECODER_PREFIX + name + '.'
                          for name in ('gateway', 'linear1', 'linear2', 'norm3'))
HEAD_PREFIX = DECODER_PREFIX + 'cross_attn.content_match_head.'
OUTPUT_WEIGHT = HEAD_PREFIX + 'bilinear'
HEAD_SHAPES = {OUTPUT_WEIGHT: (8, 32, 32)}


def set_arm(model, arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown content-match arm: {arm}')
    module = dist_utils.de_parallel(model)
    attention = module.decoder.decoder.layers[0].cross_attn
    if (getattr(attention, 'content_match_head', None) is None
            or len(module.refiner.heads) != 6):
        raise ValueError('Expected the content-match head and six original G5 heads')
    attention.content_match_enabled = arm == 'content'
    module.refiner.first_layer_enabled = True


def configure_trainable(model, arm):
    set_arm(model, arm)
    module = dist_utils.de_parallel(model)
    selected = {}
    for name, parameter in module.named_parameters():
        active = name.startswith(RECEIVER_PREFIXES) or (arm == 'content' and name in HEAD_SHAPES)
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected[name] = parameter
    if not all(any(name.startswith(prefix) for name in selected) for prefix in RECEIVER_PREFIXES):
        raise ValueError('Expected gateway, linear1, linear2 and norm3 of the first decoder layer')
    if arm == 'content' and not set(HEAD_SHAPES).issubset(selected):
        raise ValueError('Missing content-match parameters')
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.eval()
    return selected


def parameter_groups(selected):
    """The nested head prefix must never enter the existing decoder group."""
    groups = {'decoder': [parameter for name, parameter in selected.items()
                          if name.startswith(RECEIVER_PREFIXES)],
              'content': [parameter for name, parameter in selected.items() if name in HEAD_SHAPES]}
    if sum(len(parameters) for parameters in groups.values()) != len(selected):
        raise ValueError('Unexpected parameter outside the receiver/content groups')
    return {name: parameters for name, parameters in groups.items() if parameters}


def optimizer_for(selected):
    groups = [dict(params=parameters, name=name, lr=1e-5 if name == 'decoder' else 1e-4)
              for name, parameters in parameter_groups(selected).items()]
    return torch.optim.AdamW(groups, weight_decay=1.25e-4, betas=(.9, .999))


def clip_groups(selected):
    for name, parameter in selected.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/nonfinite trainable gradient: {name}')
    return {name: float(torch.nn.utils.clip_grad_norm_(parameters, .1))
            for name, parameters in parameter_groups(selected).items()}


def load_source_state(model, source):
    expected = model.state_dict()
    new = {key for key in expected if key.startswith(HEAD_PREFIX)}
    if new != set(HEAD_SHAPES) or set(source) != set(expected) - new:
        raise ValueError('Only the content-match bilinear tensor may be absent from the source')
    for key, shape in HEAD_SHAPES.items():
        if tuple(expected[key].shape) != shape:
            raise ValueError(f'Unexpected content-match tensor shape: {key}')
    if bool(expected[OUTPUT_WEIGHT].count_nonzero()):
        raise ValueError('Expected zero bilinear content-match weights at initialization')
    for key, value in source.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
            raise ValueError(f'Original state mismatch: {key}')
    loaded = model.load_state_dict(source, strict=False)
    if set(loaded.missing_keys) != new or loaded.unexpected_keys:
        raise ValueError(f'Unexpected source load: {loaded}')
    restored = model.state_dict()
    if any(not torch.equal(restored[key], value) for key, value in source.items()):
        raise ValueError('Original tensors were not exactly restored')
    return sorted(new)


def build_model(config, checkpoint):
    # The runner places the retained source ahead of the workspace on sys.path.
    # Its original model is restored strictly before installing the runtime hook.
    from tools.query_content_attention import install_content_match

    cfg, model, provenance = build_frozen_model(config, checkpoint)
    options = cfg.yaml_cfg['DFINEBoundaryScore']
    if (options.get('g5_query_feedback', False) or options.get('second_sampling_stateful', False)
            or not options.get('use_boundary_score') or options.get('query_pool_size') != 1200
            or getattr(model, 'g5_query_feedback_head', None) is not None):
        raise ValueError('Expected unchanged C, sampler and G5 without query feedback')
    source = {key: value.clone() for key, value in model.state_dict().items()}
    if len(source) != 1272:
        raise ValueError('Expected all 1272 original raw state tensors')
    install_content_match(model)
    new = load_source_state(model, source)
    set_arm(model, 'control')
    provenance.update(initialized_new_keys=new, original_tensors=len(source),
        strict_existing_tensors=True, new_parameters=8192, first_g5_enabled=True,
        receiver_prefixes=list(RECEIVER_PREFIXES), content_match_enabled=False)
    return cfg, model, provenance


def load_experiment_state(model, checkpoint, arm):
    if (arm not in ARMS or checkpoint.get('checkpoint_role') != 'query_content_match_pair'
            or checkpoint.get('arm') != arm or checkpoint.get('completed_epochs') != 3
            or checkpoint.get('epoch') != 2 or checkpoint.get('first_g5_enabled') is not True
            or checkpoint.get('content_match_enabled') != (arm == 'content')
            or checkpoint.get('optimizer_updates') != 1212 or checkpoint.get('skipped_updates') != 0):
        raise ValueError('Expected the fixed third-epoch raw endpoint with valid runtime metadata')
    metric_vector(checkpoint['raw_metrics'])
    model.load_state_dict(checkpoint['model'], strict=True)
    set_arm(model, arm)
    return checkpoint['raw_metrics']


class ContentPairCapture(PairCapture):
    """Common C assignment, fixed sampling locations, and final class diagnostics."""
    def observe(self, event, payload):
        super().observe(event, payload)
        if event == 'first_attention':
            self.current['locations'] = payload['locations'].detach().cpu()

    def finish(self, module, inputs, output):
        self.current['final_logits'] = output['pred_logits'].detach().cpu()
        if self.second:
            reference = self.reference[self.batch]
            if not torch.equal(reference['locations'], self.current['locations']):
                raise ValueError('First sampling locations changed between paired arms')
            if self.initial:
                for key, value in (('pre_boxes', self.current['pre_boxes']),
                                   ('first_g5', self.current['first_g5']),
                                   ('final', output['pred_boxes'].detach().cpu()),
                                   ('final_logits', self.current['final_logits'])):
                    if not torch.equal(reference[key], value):
                        raise ValueError(f'Zero-start content match changed initial prediction: {key}')
            classifications = [dict(off=classification_record(reference['final_logits'][i],
                target['labels'], reference['indices'][i]), on=classification_record(
                self.current['final_logits'][i], target['labels'], reference['indices'][i]))
                for i, target in enumerate(self.loader.targets)]
        super().finish(module, inputs, output)
        if self.second:
            for row, classification in zip(self.records[-len(classifications):], classifications):
                row['classification'] = classification

    def result(self):
        report, records = super().result()
        report.update(comparison='content minus control; common C-coarse Hungarian pairs',
            first_g5_stage='First-layer output after the original G5 refinement in both arms',
            first_sampling_locations_equal=True, initial_predictions_equal_required=self.initial)
        areas = torch.tensor([area for row in records
                              for area in row['stages']['final']['matched_gt_area']])
        values = {side: {key: torch.tensor([value for row in records
            for value in row['classification'][side][key]], dtype=torch.float64)
            for key in ('gt_class_score', 'gt_class_rank', 'top1_correct')} for side in ('off', 'on')}
        report['classification'] = {}
        for name, mask in (('all', torch.ones_like(areas, dtype=torch.bool)), ('small', areas < 1024)):
            n = int(mask.sum())
            report['classification'][name] = dict(matched_pairs=n)
            for key in values['off']:
                before, after = values['off'][key][mask], values['on'][key][mask]
                report['classification'][name][key] = dict(
                    off_mean=float(before.mean()) if n else None,
                    on_mean=float(after.mean()) if n else None,
                    delta_mean=float((after - before).mean()) if n else None)
        geometry = {key: torch.tensor([value for row in records
            for value in row['stages']['final'][key]], dtype=torch.float64)
            for key in ('coarse_iou', 'off_iou', 'on_iou')}
        coarse, before_iou, after_iou = (geometry[key] for key in ('coarse_iou', 'off_iou', 'on_iou'))
        small = areas < 1024
        good = (before_iou >= .5) & values['off']['top1_correct'].bool()
        masks = dict(small_coarse_below_0_3=small & (coarse < .3),
            small_coarse_0_3_to_0_5=small & (coarse >= .3) & (coarse < .5),
            small_coarse_0_5_to_0_75=small & (coarse >= .5) & (coarse < .75),
            small_coarse_at_least_0_75=small & (coarse >= .75),
            baseline_final_good=good, small_baseline_final_good=small & good)
        report['subgroup_definition'] = ('Baseline is the first pass (control or OFF); small uses '
            'original GT area <1024; baseline-final-good requires IoU>=0.5 and correct top1 GT class; '
            'IoU improved/worsened fractions use tolerance 1e-6 and matched-pair denominators')
        report['subgroups'] = {}
        for name, mask in masks.items():
            n = int(mask.sum())
            delta = (after_iou - before_iou)[mask]
            row = dict(matched_pairs=n, final_iou=dict(
                off_mean=float(before_iou[mask].mean()) if n else None,
                on_mean=float(after_iou[mask].mean()) if n else None,
                delta_mean=float(delta.mean()) if n else None,
                improved_fraction=float((delta > 1e-6).double().mean()) if n else None,
                worsened_fraction=float((delta < -1e-6).double().mean()) if n else None),
                good_class_flip_count=int((mask & good & ~values['on']['top1_correct'].bool()).sum()),
                classification={})
            for key in values['off']:
                before, after = values['off'][key][mask], values['on'][key][mask]
                row['classification'][key] = dict(off_mean=float(before.mean()) if n else None,
                    on_mean=float(after.mean()) if n else None,
                    delta_mean=float((after - before).mean()) if n else None)
            report['subgroups'][name] = row
        return report, records
