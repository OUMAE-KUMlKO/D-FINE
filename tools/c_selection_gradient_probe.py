"""Diagnostic-only C selection bridge; original detector stop-gradients remain."""
import torch
from torch.nn import functional as F

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext


FINAL_WEIGHTS = dict(loss_vfl=1., loss_bbox=5., loss_giou=2.)


@torch.no_grad()
def plan_cutoff_probe(pool):
    """One GT-free pair per image; exact IoU ties retain original C score order."""
    scores = pool['logits'].detach().amax(-1)
    selected = pool['selected_local'].detach()
    order = scores.argsort(dim=1, descending=True, stable=True)
    count = selected.shape[1]
    if not torch.equal(selected, order[:, :count]):
        raise ValueError('Probe requires original stable C-max Top300 selection')
    labels = pool['logits'].detach().argmax(-1)
    override = selected.clone()
    records = []
    for batch in range(len(selected)):
        outgoing = selected[batch, -1]
        candidates = order[batch, count:]
        candidates = candidates[labels[batch, candidates] == labels[batch, outgoing]]
        if not len(candidates):
            continue
        overlaps = box_iou(
            box_cxcywh_to_xyxy(pool['boxes'][batch, outgoing][None]),
            box_cxcywh_to_xyxy(pool['boxes'][batch, candidates]))[0][0]
        best = overlaps.argmax()
        incoming = candidates[best]
        override[batch, -1] = incoming
        records.append((batch, count-1, outgoing, incoming, overlaps[best]))
    names = ('batch_indices', 'probe_slots', 'out_pool_indices', 'in_pool_indices')
    pairs = {name: selected.new_tensor([int(row[index]) for row in records])
             for index, name in enumerate(names)}
    pairs['pair_iou'] = torch.stack([row[4] for row in records]) if records else scores.new_empty(0)
    return override, pairs


class SelectionGradientProbeContext(QualifiedSwapContext):
    """Prepend a joint content/reference/Q-evidence probe before Q's cache hook.

    Only score_leaves are new gradient leaves. branch_alphas separate the three
    paths for autograd diagnostics; all candidate endpoint values are detached.
    Selected identities remain original, including in numeric endpoint mode.
    """
    def __init__(self, model):
        super().__init__(model)
        self.mode = 'off'
        self.numeric_alpha = 0.

    def _clear(self):
        super()._clear()
        self.pairs = self.selected_override = None
        self.score_leaves = self.alpha = None
        self.branch_alphas = self.directions = {}

    def _regather(self, _module, _args, output):
        if self.mode not in ('off', 'bridge', 'numeric'):
            raise ValueError(f'Unknown probe mode: {self.mode}')
        self.original_output = self.output = output
        self.original_pool = self.pool = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in output['pool'].items()}
        self.selected_override, self.pairs = plan_cutoff_probe(self.original_pool)
        selected = self.original_pool['selected_local']

        def gather(value, indices):
            return value.detach().gather(1, indices[..., None].expand(-1, -1, value.shape[-1]))

        def gather_evidence(indices):
            return gather(self.raw_evidence, indices).reshape(
                *indices.shape, 4, self.frontend.normal, self.frontend.evidence_dim)

        base = dict(content=output['content'].detach(), reference=output['boxes_unact'].detach(),
                    evidence=self.original_pool['selected_boundary_evidence'])
        expected = dict(content=gather(self.original_pool['memory'], selected),
                        reference=gather(self.original_pool['coarse_unact'], selected),
                        evidence=gather_evidence(selected))
        for name in base:
            if not torch.equal(base[name], expected[name]):
                raise RuntimeError(f'Original selected {name} is not the native candidate gather')
        if self.mode == 'off' or not self.pairs['batch_indices'].numel():
            return None
        alternative = dict(content=gather(self.original_pool['memory'], self.selected_override),
            reference=gather(self.original_pool['coarse_unact'], self.selected_override),
            evidence=gather_evidence(self.selected_override))
        batch, slot = self.pairs['batch_indices'], self.pairs['probe_slots']
        self.directions = {name: (alternative[name][batch, slot]-base[name][batch, slot]).detach()
                           for name in base}
        if self.mode == 'bridge':
            scores = self.original_pool['logits'].amax(-1)
            self.score_leaves = torch.stack((scores[batch, self.pairs['out_pool_indices']],
                                            scores[batch, self.pairs['in_pool_indices']]), -1).detach().clone().requires_grad_()
            probability = torch.sigmoid(self.score_leaves[:, 1]-self.score_leaves[:, 0])
            self.alpha = probability-probability.detach()
        else:
            self.alpha = base['content'].new_full((len(batch),), float(self.numeric_alpha))
        self.branch_alphas = {name: self.alpha.clone() for name in base}
        mixed = {}
        for name, value in base.items():
            if self.mode == 'numeric' and self.numeric_alpha == 1.:
                mixed[name] = alternative[name]
            else:
                coefficient = self.branch_alphas[name].reshape(-1, *([1]*(value.ndim-2)))
                mixed[name] = value.clone()
                mixed[name][batch, slot] = value[batch, slot]+coefficient*self.directions[name]
        self.pool = dict(self.original_pool, selected_boundary_evidence=mixed['evidence'])
        self.output = dict(output, pool=self.pool, content=mixed['content'], boxes_unact=mixed['reference'])
        return self.output


@torch.no_grad()
def prepare_fixed_final_loss(outputs, targets, indices, num_boxes, alpha=.75, gamma=2):
    """Freeze matching and every detached VFL quantity at the baseline output."""
    logits, boxes = outputs['pred_logits'].detach(), outputs['pred_boxes'].detach()
    device = logits.device
    indices = [(source.detach().to(device), destination.detach().to(device))
               for source, destination in indices]
    batch = torch.cat([torch.full_like(source, index) for index, (source, _) in enumerate(indices)])
    query = torch.cat([source for source, _ in indices])
    target_boxes = torch.cat([target['boxes'].detach().to(boxes)[destination]
                              for target, (_, destination) in zip(targets, indices)])
    target_labels = torch.cat([target['labels'].detach().to(device)[destination]
                               for target, (_, destination) in zip(targets, indices)])
    classes = torch.full(logits.shape[:2], logits.shape[-1], dtype=torch.long, device=device)
    classes[batch, query] = target_labels
    positive = F.one_hot(classes, num_classes=logits.shape[-1]+1)[..., :-1]
    quality = box_iou(box_cxcywh_to_xyxy(boxes[batch, query]), box_cxcywh_to_xyxy(target_boxes))[0].diag()
    score = logits.new_zeros(logits.shape[:2])
    score[batch, query] = quality.to(score)
    target_score = score[..., None]*positive
    weight = alpha*logits.sigmoid().pow(gamma)*(1-positive)+target_score
    return dict(batch_indices=batch, query_indices=query, target_boxes=target_boxes,
        target_score=target_score, vfl_weight=weight,
        num_boxes=torch.as_tensor(num_boxes, device=device, dtype=logits.dtype).detach().clamp_min(1))


def _with_total(losses):
    return dict(losses, total=sum(losses[key]*weight for key, weight in FINAL_WEIGHTS.items()))


def fixed_final_loss(outputs, fixed):
    """Final VFL1/L1=5/GIoU=2 with baseline targets; no aux/DN/pool losses."""
    logits = outputs['pred_logits']
    boxes = outputs['pred_boxes'][fixed['batch_indices'], fixed['query_indices']]
    target, normalizer = fixed['target_boxes'], fixed['num_boxes']
    vfl = F.binary_cross_entropy_with_logits(logits, fixed['target_score'],
        weight=fixed['vfl_weight'], reduction='none').mean(1).sum()*logits.shape[1]/normalizer
    l1 = F.l1_loss(boxes, target, reduction='none').sum()/normalizer
    giou = (1-generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target)).diag()).sum()/normalizer
    return _with_total(dict(loss_vfl=vfl, loss_bbox=l1, loss_giou=giou))


def dynamic_final_loss(outputs, targets, criterion, num_boxes):
    """Native final-only criterion with freshly recomputed matching/soft targets."""
    if any(criterion.weight_dict.get(key) != value for key, value in FINAL_WEIGHTS.items()):
        raise ValueError('Expected final VFL/L1/GIoU weights1/5/2')
    final = {key: outputs[key] for key in ('pred_logits', 'pred_boxes')}
    with torch.no_grad():
        indices = criterion.matcher(final, targets)['indices']
    losses = criterion.loss_labels_vfl(final, targets, indices, num_boxes)
    losses.update(criterion.loss_boxes(final, targets, indices, num_boxes))
    return _with_total(losses), indices
