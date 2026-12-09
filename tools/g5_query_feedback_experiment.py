"""Protocol for a matched second-decoder / reused-G5 query feedback experiment."""
from pathlib import Path

import torch

from src.core import YAMLConfig
from src.misc import dist_utils
from tools.diagnose_final_sampling_long import classification_record
from tools.evaluate_query_content_ablation import metric_vector
from tools.first_g5_replacement import PairCapture
from tools.train_pre_reference_grad import HEAD_WEIGHT

ARMS = ('control', 'feedback')
DECODER_PREFIX = 'decoder.decoder.layers.1.'
HEAD_PREFIX = 'g5_query_feedback_head.'
HEAD_SHAPES = {HEAD_PREFIX + key: shape for key, shape in (
    ('query_projection.weight', (64, 256)), ('key_projection.weight', (64, 64)),
    ('value_projection.weight', (64, 64)), ('output_projection.weight', (256, 64)),
    ('edge_embedding.weight', (4, 64)))}
OUTPUT_WEIGHT = HEAD_PREFIX + 'output_projection.weight'


def set_arm(model, arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown feedback arm: {arm}')
    module = dist_utils.de_parallel(model)
    if module.g5_query_feedback_head is None or len(module.refiner.heads) != 6:
        raise ValueError('Expected feedback head and all six original G5 heads')
    module.g5_query_feedback_enabled = arm == 'feedback'
    module.refiner.first_layer_enabled = True


def configure_trainable(model, arm):
    set_arm(model, arm)
    selected = {}
    for name, parameter in dist_utils.de_parallel(model).named_parameters():
        active = name.startswith(DECODER_PREFIX) or (arm == 'feedback' and name in HEAD_SHAPES)
        parameter.requires_grad_(active)
        parameter.grad = None
        if active:
            selected[name] = parameter
    if not any(name.startswith(DECODER_PREFIX) for name in selected):
        raise ValueError('Expected the existing second decoder feature layer')
    if arm == 'feedback' and not set(HEAD_SHAPES).issubset(selected):
        raise ValueError('Missing feedback parameters')
    return selected


def parameter_groups(selected):
    return {name: [p for key, p in selected.items() if key.startswith(prefix)]
            for name, prefix in (('decoder', DECODER_PREFIX), ('feedback', HEAD_PREFIX))
            if any(key.startswith(prefix) for key in selected)}


def optimizer_for(selected):
    groups = [dict(params=params, name=name, lr=1e-5 if name == 'decoder' else 1e-4)
              for name, params in parameter_groups(selected).items()]
    return torch.optim.AdamW(groups, weight_decay=1.25e-4, betas=(.9, .999))


def clip_groups(selected):
    """The feedback gradient must not change the decoder group's clipping factor."""
    for name, parameter in selected.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/nonfinite trainable gradient: {name}')
    return {name: float(torch.nn.utils.clip_grad_norm_(params, .1))
            for name, params in parameter_groups(selected).items()}


def load_source_state(model, source):
    expected = model.state_dict()
    new = {key for key in expected if key.startswith(HEAD_PREFIX)}
    if new != set(HEAD_SHAPES) or set(source) != set(expected)-new:
        raise ValueError('Only the five g5_query_feedback_head tensors may be absent from the source')
    for key, shape in HEAD_SHAPES.items():
        if tuple(expected[key].shape) != shape:
            raise ValueError(f'Unexpected new feedback tensor shape: {key}')
    if bool(expected[OUTPUT_WEIGHT].count_nonzero()):
        raise ValueError('Expected zero output projection at initialization')
    for key, value in source.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
            raise ValueError(f'Original state mismatch: {key}')
    loaded = model.load_state_dict(source, strict=False)
    if set(loaded.missing_keys) != new or loaded.unexpected_keys:
        raise ValueError(f'Unexpected source load: {loaded}')
    if any(not torch.equal(model.state_dict()[key], value) for key, value in source.items()):
        raise ValueError('Original tensors were not exactly restored')
    return sorted(new)


def build_model(config, checkpoint):
    cfg = YAMLConfig(str(config))
    data = cfg.yaml_cfg
    options, decoder = data['DFINEBoundaryScore'], data['DFINETransformer']
    if (not options.get('g5_query_feedback') or options.get('second_sampling', False)
            or options.get('second_sampling_stateful', False) or not options.get('first_sampling')
            or not options.get('use_boundary_score') or options.get('query_pool_size') != 1200
            or decoder['num_queries'] != 300 or decoder['num_layers'] != 6
            or decoder.get('pre_reference_grad', False)
            or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
        raise ValueError('Expected unchanged C, first sampler, six G5 heads and only new query feedback')
    data['HGNetv2']['pretrained'] = False
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (source.get('checkpoint_role') != 'final_box_sampling_frozen_base_long_training'
            or source.get('epoch') != 5 or source.get('completed_epochs') != 6
            or source.get('source_epoch') != 83 or source.get('objective') != 'final_boxes'
            or source.get('trainable_keys') != [HEAD_WEIGHT]
            or len(source['model']) != 1272
            or abs(metric_vector(source['raw_metrics'])[0] - .303033556226) > 1e-8):
        raise ValueError('Expected 23181 best epoch6 raw checkpoint, AP30.303356')
    new = load_source_state(model, source['model'])
    if (not model.first_sampling_enabled or model.second_sampling_enabled
            or model.first_weight_enabled or model.first_sampling_head.query_projection is not None
            or model.first_sampling_head.tangent_projection is not None
            or model.frontend.content_head is not None or model.decoder.pre_reference_grad):
        raise ValueError('Original sampler/C/G5 interface changed')
    set_arm(model, 'control')
    return cfg, model, dict(checkpoint=str(Path(checkpoint).resolve()), component='model',
        source_completed_epochs=90, expected_metrics=source['raw_metrics'],
        initialized_new_keys=new, original_tensors=1272, strict_existing_tensors=True,
        new_parameters=41216, first_g5_enabled=True)


def load_experiment_state(model, checkpoint, arm):
    if (checkpoint.get('checkpoint_role') != 'g5_query_feedback_pair'
            or checkpoint.get('arm') != arm or checkpoint.get('completed_epochs') != 3
            or checkpoint.get('epoch') != 2 or checkpoint.get('first_g5_enabled') is not True
            or checkpoint.get('g5_query_feedback_enabled') != (arm == 'feedback')
            or checkpoint.get('optimizer_updates') != 1212 or checkpoint.get('skipped_updates') != 0):
        raise ValueError('Expected the fixed third-epoch raw endpoint with valid runtime metadata')
    metric_vector(checkpoint['raw_metrics'])
    model.load_state_dict(checkpoint['model'], strict=True)
    set_arm(model, arm)
    return checkpoint['raw_metrics']


class FeedbackPairCapture(PairCapture):
    """Keep common C-coarse GT assignment and class rank beside geometry."""
    def finish(self, module, inputs, output):
        self.current['final_logits'] = output['pred_logits'].detach().cpu()
        if self.second:
            reference = self.reference[self.batch]
            if not torch.equal(reference['first_g5'], self.current['first_g5']):
                raise ValueError('First G5 output changed despite frozen upstream model')
            if getattr(self, 'require_equal_predictions', False):
                for key, value in (('final', output['pred_boxes'].detach().cpu()),
                                   ('final_logits', self.current['final_logits'])):
                    if not torch.equal(reference[key], value):
                        raise ValueError(f'Zero-start feedback changed initial prediction: {key}')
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
        report.update(comparison='second pass minus first pass; common C-coarse Hungarian pairs',
                      first_g5_stage='First-layer output after the unchanged original G5 refinement')
        areas = torch.tensor([area for row in records
                              for area in row['stages']['final']['matched_gt_area']])
        values = {side: {key: torch.tensor([v for row in records
            for v in row['classification'][side][key]], dtype=torch.float64)
            for key in ('gt_class_score', 'gt_class_rank', 'top1_correct')} for side in ('off', 'on')}
        report['classification'] = {}
        for name, mask in (('all', torch.ones_like(areas, dtype=torch.bool)), ('small', areas < 1024)):
            n = int(mask.sum())
            report['classification'][name] = dict(matched_pairs=n)
            for key in values['off']:
                before, after = values['off'][key][mask], values['on'][key][mask]
                report['classification'][name][key] = dict(off_mean=float(before.mean()),
                    on_mean=float(after.mean()), delta_mean=float((after-before).mean()))
        return report, records
