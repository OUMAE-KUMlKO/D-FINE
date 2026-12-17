#!/usr/bin/env python3
"""Paired 200-step native-encoder/C-score gradient decoupling experiment."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_native_anchor_pair as pair
from tools.c_decoupled_score import CDecoupledScoreContext

METHOD = 'native_encoder_vfl_plus_isolated_c_score_vfl'
WEIGHTS = dict(control=0., anchored=1.)
SCORE_PREFIXES = ('frontend.boundary_encoder.', 'frontend.fusion.', 'frontend.delta_projection.')
_build_pair, _run = pair.build_pair, pair.run


def evidence_route():
    route=os.environ.get('C_DECOUPLED_EVIDENCE_GRAD','stopped')
    if route not in ('stopped','live'):
        raise ValueError('C_DECOUPLED_EVIDENCE_GRAD must be stopped or live')
    return route


class SelectedRouteContext(CDecoupledScoreContext):
    def __init__(self,model,criterion,weight=1.):
        super().__init__(model,criterion,weight=weight,detach_evidence=evidence_route()=='stopped')


def diagnostic_path():
    value = os.environ.get('C_DECOUPLED_DIAGNOSTIC')
    if not value:
        raise ValueError('Set C_DECOUPLED_DIAGNOSTIC to the passed decoupled-score probe report')
    return Path(value).resolve()


def build_pair(args, device):
    cfg, models, criteria, frozen, optimizers, metadata = _build_pair(args, device)
    for model in models.values():
        if sum(p.numel() for name, p in model.named_parameters()
               if name.startswith(SCORE_PREFIXES)) != 20832:
            raise ValueError('Expected the original 20,832 C scoring parameters')
        if len(model.state_dict()) != 1284:
            raise ValueError('Decoupling must not add model parameters or buffers')
    metadata.update(method=METHOD, diagnostic_report=str(diagnostic_path()),
        evidence_gradient_route=evidence_route(),
        arm_meanings=dict(control='original corrected-score pool VFL',
            anchored='native-score pool VFL plus corrected-score VFL isolated to the C score MLP'),
        native_score_anchor=False, decoupling_weights=dict(WEIGHTS),
        legacy_anchor_weight_field='decoupling switch: 0 original, 1 native plus isolated C; not score anchoring',
        native_vfl_coefficient=1., isolated_c_vfl_coefficient=1.,
        isolated_parameter_prefixes=list(SCORE_PREFIXES), isolated_parameter_count=20832,
        matching_and_normalization_unchanged=True, original_nonclassification_losses_unchanged=True,
        additional_parameters=0, additional_image_sampling=False, inference_operations_unchanged=True,
        global_gradient_clipping='original joint clip 0.1 retained; gradient scale may indirectly affect other updates')
    if evidence_route()=='live':
        metadata.update(arm_meanings=dict(control='original corrected-score pool VFL',
            anchored='native VFL plus C VFL through boundary evidence; base logits and classifier weight detached'),
            isolated_parameter_prefixes=list(SCORE_PREFIXES)+['frontend.projection.','backbone.','encoder.'],
            isolated_parameter_count=None,score_mlp_parameter_count=20832,
            boundary_evidence_learning_preserved=True)
    return cfg, models, criteria, frozen, optimizers, metadata


def run(args):
    report = json.loads(diagnostic_path().read_text())
    if (not report.get('passed') or not report.get('proceed_to_short_pair')
            or not report.get('all_c_gradients_isolated')
            or not report.get('all_c_parameter_gradients_preserved')
            or report.get('evidence_gradient_route','stopped')!=evidence_route()
            or (evidence_route()=='live' and not report.get('boundary_projection_gradient_preserved'))
            or Path(report['initialization']['checkpoint']).resolve() != args.checkpoint.resolve()):
        raise ValueError('A passed, responsive decoupling probe of the same checkpoint is required')
    if args.phase == 'train':
        preflight = json.loads((args.output / 'preflight.json').read_text())
        metadata = preflight['initialization']
        if (metadata.get('method') != METHOD or metadata.get('decoupling_weights') != WEIGHTS
                or metadata.get('evidence_gradient_route','stopped')!=evidence_route()):
            raise ValueError('Training requires this decoupled-score method\'s own preflight')
    return _run(args)


def main():
    original = (pair.CNativeScoreAnchor, pair.WEIGHTS, pair.build_pair, pair.run, pair.__doc__)
    pair.CNativeScoreAnchor = SelectedRouteContext
    pair.WEIGHTS = dict(WEIGHTS)
    pair.build_pair, pair.run, pair.__doc__ = build_pair, run, __doc__
    try:
        pair.main()
    finally:
        pair.CNativeScoreAnchor, pair.WEIGHTS, pair.build_pair, pair.run, pair.__doc__ = original


if __name__ == '__main__':
    main()
