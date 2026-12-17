"""Observe actual final LQE scores and analyze fixed-box raw-score budgets."""

import torch

from tools.diagnose_c_coarse_geometry_transfer import coverage_masks, overlaps, transition_counts, COVERAGES, THRESHOLDS

LIMITS = ('own_iou_below_0_5', 'global_top300', 'per_class100', 'effective')


class LQEScoreCapture:
    """Hooks only: no score-head or reg_conf recomputation, no distribution cache."""
    def __init__(self, model):
        from src.zoo.dfine.dfine_decoder import LQE
        self.model = model
        self.decoder = model.decoder.decoder
        self.layer_index = int(self.decoder.eval_idx)
        if not 0 <= self.layer_index < len(self.decoder.lqe_layers):
            raise ValueError('Invalid effective decoder LQE index')
        self.lqe = self.decoder.lqe_layers[self.layer_index]
        if not isinstance(self.lqe, LQE):
            raise ValueError('The effective final layer must be the original LQE')
        self.layer_path = f'decoder.decoder.lqe_layers.{self.layer_index}'
        self._handles = []
        self._clear()

    def _clear(self):
        self.raw_logits = self.quality_scalar = self._lqe_output = None
        self.lqe_calls = self.reg_conf_calls = 0

    def _prepare(self, _module, _args):
        if self.model.training or self.decoder.training:
            raise RuntimeError('Score splitting observes evaluation forwards only')
        self._clear()

    def _capture_raw(self, _module, args):
        self.raw_logits = args[0].detach()

    def _capture_quality(self, _module, _args, output):
        self.reg_conf_calls += 1
        self.quality_scalar = output.detach()

    def _capture_lqe(self, _module, _args, output):
        self.lqe_calls += 1
        if (self.raw_logits is None or self.quality_scalar is None or self.reg_conf_calls != 1
                or self.quality_scalar.shape != (*self.raw_logits.shape[:2], 1)
                or not torch.equal(self.raw_logits + self.quality_scalar, output)):
            raise RuntimeError('Observed raw logits plus actual reg_conf scalar do not exactly reconstruct LQE')
        self._lqe_output = output.detach()

    def _attach(self, _module, _args, output):
        if (self.lqe_calls != 1 or self.reg_conf_calls != 1
                or not torch.equal(self._lqe_output, output['pred_logits'])):
            raise RuntimeError('The effective LQE output does not exactly match final model logits')
        if 'lqe_score_split' in output:
            raise RuntimeError('Score split diagnostic key is already installed')
        return dict(output, lqe_score_split=dict(raw_logits=self.raw_logits, quality_scalar=self.quality_scalar))

    def __enter__(self):
        if self._handles:
            raise RuntimeError('LQE score capture is already active')
        self._clear()
        self._handles = [self.model.register_forward_pre_hook(self._prepare),
                         self.lqe.register_forward_pre_hook(self._capture_raw),
                         self.lqe.reg_conf.register_forward_hook(self._capture_quality),
                         self.lqe.register_forward_hook(self._capture_lqe),
                         self.model.register_forward_hook(self._attach)]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._clear()

    def __exit__(self, *_):
        self.close()


def final_record(output, index):
    """Extend the oracle record; both top-k lists are computed on native device."""
    logits = output['pred_logits'][index]
    split = output['lqe_score_split']
    raw = split['raw_logits'][index]
    count = min(300, logits.numel())
    return dict(pred_boxes=output['pred_boxes'][index].detach().cpu(), pred_logits=logits.detach().cpu(),
                top300_indices=logits.sigmoid().flatten().topk(count).indices.detach().cpu(),
                raw_logits=raw.detach().cpu(), quality_scalar=split['quality_scalar'][index].detach().cpu(),
                raw_top300_indices=raw.sigmoid().flatten().topk(count).indices.detach().cpu())


def _membership(top, identities, classes):
    capped = torch.zeros_like(top, dtype=torch.bool)
    for label in (top % classes).unique():
        capped[torch.where(top % classes == label)[0][:100]] = True
    return torch.isin(identities, top), torch.isin(identities, top[capped])


def _ranks(logits, identities):
    ranks = torch.empty(logits.numel(), dtype=torch.long, device=logits.device)
    ranks[logits.sigmoid().flatten().argsort(descending=True, stable=True)] = torch.arange(
        1, logits.numel()+1, device=logits.device)
    return ranks[identities]


def _describe(values):
    values = values.double()
    return dict(mean=float(values.mean()), median=float(values.quantile(.5))) if len(values) else dict(mean=None, median=None)


def summarize_score_split(records):
    """CPU analysis of preserved original/oracle records; boxes stay fixed per case."""
    fixed = {mode: {area: {kind: {threshold: {} for threshold in THRESHOLDS} for kind in COVERAGES}
                    for area in ('all', 'small')} for mode in ('original', 'oracle')}
    chunks = []
    for record in records.values():
        for mode, prediction in record['final'].items():
            raw, quality, normal = prediction['raw_logits'], prediction['quality_scalar'], prediction['pred_logits']
            if quality.shape != (raw.shape[0], 1) or not torch.equal(raw + quality, normal):
                raise RuntimeError('Cached raw/scalar scores no longer exactly reconstruct final logits')
            normal_masks = coverage_masks(prediction['pred_boxes'], normal, record['gt_xyxy'], record['gt_labels'],
                                          top_indices=prediction['top300_indices'])
            raw_masks = coverage_masks(prediction['pred_boxes'], raw, record['gt_xyxy'], record['gt_labels'],
                                       top_indices=prediction['raw_top300_indices'])
            for area, subset in (('all', torch.ones_like(record['gt_small'])), ('small', record['gt_small'])):
                for kind in COVERAGES:
                    for threshold in THRESHOLDS:
                        counts = transition_counts(normal_masks[kind][threshold], raw_masks[kind][threshold], subset)
                        destination = fixed[mode][area][kind][threshold]
                        for key, value in counts.items():
                            if key == 'old_final_already_covered_fraction':
                                continue
                            name = {'old_covered': 'normal_final_covered', 'new_covered': 'raw_covered'}.get(key, key)
                            destination[name] = destination.get(name, 0) + value
        prediction = record['final']['oracle']
        slots, gt = record['swaps']['slots'], record['swaps']['gt_indices']
        labels = record['gt_labels'][gt]
        raw, normal = prediction['raw_logits'], prediction['pred_logits']
        identities = slots * raw.shape[-1] + labels
        iou = overlaps(prediction['pred_boxes'][slots], record['gt_xyxy'])[torch.arange(len(slots)), gt]
        normal_global, normal_capped = _membership(prediction['top300_indices'], identities, raw.shape[-1])
        raw_global, raw_capped = _membership(prediction['raw_top300_indices'], identities, raw.shape[-1])
        limitation = torch.where(iou < .5, 0, torch.where(~normal_global, 1, torch.where(~normal_capped, 2, 3)))
        chunks.append(dict(small=record['gt_small'][gt], limitation=limitation,
            raw_gt_logit=raw[slots, labels], quality_scalar=prediction['quality_scalar'][slots, 0],
            final_gt_logit=normal[slots, labels], raw_gt_rank=_ranks(raw, identities),
            final_gt_rank=_ranks(normal, identities), raw_global=raw_global, raw_capped=raw_capped))
    joined = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
    entrants = {}
    for area, subset in (('all', torch.ones_like(joined['small'])), ('small', joined['small'])):
        groups = {}
        for index, name in enumerate(LIMITS):
            mask = subset & (joined['limitation'] == index)
            count = int(mask.sum())
            row = dict(count=count)
            for key in ('raw_gt_logit', 'quality_scalar', 'final_gt_logit', 'raw_gt_rank', 'final_gt_rank'):
                row[key] = _describe(joined[key][mask])
            row['raw_in_top300'] = int((joined['raw_global'] & mask).sum())
            row['raw_in_capped_top300'] = int((joined['raw_capped'] & mask).sum())
            row['raw_in_top300_fraction'] = row['raw_in_top300']/count if count else None
            row['raw_in_capped_top300_fraction'] = row['raw_in_capped_top300']/count if count else None
            groups[name] = row
        entrants[area] = dict(count=int(subset.sum()), first_limit=groups)
    return dict(entrants=entrants, fixed_box_coverage=fixed,
                score_identity='Actual final logits equal observed raw class logits plus one actual LQE scalar perquery.',
                budget='Stored native-device sigmoid class-query Top300; cap retains its first100 entries perclass.',
                rank='Stable descending sigmoid-score rank on cached tensors; saved native topk determines membership.',
                coverage_direction='Raw scores minus normal final scores with identical boxes, separately for original/oracle selections.',
                interpretation='PerGT coverage, not AP or one-to-one recall. Raw-score gains and losses are both reported; '
                               'this diagnostic does not establish that removing LQE improves the detector.')
