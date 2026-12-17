#!/usr/bin/env python3
"""CPU identity-cache class-budget statistics; learned residuals are not cached."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

REPLAY = Path('/cluster/home/zzy/D-FINE/output/c_local_action_replay_20261217/results/records.pt')
SOURCE = Path('/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/results/records.pt')
OUTPUT = Path(__file__).with_suffix('.json')


def distribution(values):
    values = torch.tensor(values, dtype=torch.float64)
    return dict(mean=float(values.mean()), median=float(values.quantile(.5)),
                p90=float(values.quantile(.9)), max=float(values.max()))


def centering_identity_check():
    """Synthetic algebra check only, not an estimate of the learned offsets."""
    classes = torch.tensor([0, 0, 1, 1, 2])
    base = torch.tensor([.8, .6, 1.2, .9, .4], dtype=torch.float64)
    residual = torch.tensor([-.2, .7, -1.1, .4, .3], dtype=torch.float64, requires_grad=True)
    count = torch.bincount(classes, minlength=3)
    means = residual.new_zeros(3).index_add(0, classes, residual)/count
    original = base+residual
    centered = base+residual-means[classes]
    incoming, outgoing = torch.tensor([1, 3]), torch.tensor([0, 2])
    original_gap = original[incoming]-original[outgoing]
    centered_gap = centered[incoming]-centered[outgoing]
    preference = torch.tensor([1., -1.], dtype=torch.float64)
    original_loss = F.softplus(-preference*original_gap).sum()
    centered_loss = F.softplus(-preference*centered_gap).sum()
    original_gradient = torch.autograd.grad(original_loss, residual, retain_graph=True)[0]
    centered_gradient = torch.autograd.grad(centered_loss, residual)[0]
    torch.testing.assert_close(centered_gap, original_gap, rtol=0, atol=1e-14)
    torch.testing.assert_close(centered_loss, original_loss, rtol=0, atol=1e-14)
    torch.testing.assert_close(centered_gradient, original_gradient, rtol=0, atol=1e-14)
    return dict(synthetic_only=True,
        score_gap_max_abs_difference=float((centered_gap-original_gap).detach().abs().max()),
        pair_loss_abs_difference=float((centered_loss-original_loss).detach().abs()),
        residual_gradient_max_abs_difference=float((centered_gradient-original_gradient).abs().max()),
        identity='For c(in)=c(out), [base_in+delta_in-mu_c]-[base_out+delta_out-mu_c] '
                 'equals the original score gap. This also preserves the same-class pair-loss gradient.',
        mean_definition='mu_c = mean residual over all1200 pool candidates whose ORIGINAL C argmax is c, separately per image.',
        only_residual_is_centered=True)


def main():
    torch.set_num_threads(1)
    replay = torch.load(REPLAY, map_location='cpu', weights_only=False)['images']
    source = torch.load(SOURCE, map_location='cpu', weights_only=False)['images']
    assert set(replay)==set(source) and len(replay)==548
    total = {name:torch.zeros(10, dtype=torch.long) for name in ('original','global','retained','removed','added')}
    per_image = {}
    aggregate = dict(replaced=0, retained=0, cross_class_min=0, cross_class_max=0,
                     within_class_min=0, within_class_max=0, class_count_overlap=0)
    for image_id in sorted(replay):
        record, reference = replay[image_id], source[image_id]
        pool, original = reference['pool'], reference['modes']['original']
        old = record['modes']['original']['selected_local']
        new = record['modes']['global']['selected_local']
        for first, second, name in (
            (record['pool_ids'], pool['ids'], 'pool IDs'),
            (record['source_selected'], original['selected_local'], 'source local order'),
            (record['source_selected_ids'], original['selected_ids'], 'source IDs'),
            (old, record['source_selected'], 'original mode order'),
            (record['modes']['original']['selected_ids'], pool['ids'][old], 'original mode IDs'),
            (record['modes']['global']['selected_ids'], pool['ids'][new], 'global mode IDs')):
            assert torch.equal(first, second), (image_id, name)
        assert pool['logits'].shape==(1200, 10) and pool['ids'].unique().numel()==1200
        expected = pool['logits'].amax(-1).argsort(descending=True, stable=True)[:300]
        assert torch.equal(old, expected), (image_id, 'original C order')
        assert old.unique().numel()==new.unique().numel()==300
        classes = pool['logits'].argmax(-1)
        old_mask, new_mask = torch.zeros(1200, dtype=torch.bool), torch.zeros(1200, dtype=torch.bool)
        old_mask[old], new_mask[new] = True, True
        masks = dict(original=old_mask, **{'global':new_mask}, retained=old_mask&new_mask,
                     removed=old_mask&~new_mask, added=new_mask&~old_mask)
        counts = {name:torch.bincount(classes[mask], minlength=10) for name,mask in masks.items()}
        for name in total:
            total[name] += counts[name]
        replaced = int(counts['removed'].sum())
        assert replaced==int(counts['added'].sum())
        difference = counts['global']-counts['original']
        assert torch.equal(difference, counts['added']-counts['removed'])
        cross_min = int(difference.abs().sum())//2
        within_max = int(torch.minimum(counts['removed'], counts['added']).sum())
        within_min = max(0, int((counts['removed']+counts['added']).max())-replaced)
        cross_max = replaced-within_min
        count_overlap = int(torch.minimum(counts['original'], counts['global']).sum())
        retained = int(counts['retained'].sum())
        assert cross_min==replaced-within_max
        assert count_overlap==retained+within_max==300-cross_min
        assert 0<=cross_min<=cross_max<=replaced
        values = dict(replaced=replaced, retained=retained, cross_class_min=cross_min,
            cross_class_max=cross_max, within_class_min=within_min, within_class_max=within_max,
            class_count_overlap=count_overlap)
        for name,value in values.items():
            aggregate[name] += value
        per_image[str(image_id)] = dict(values, class_distribution_total_variation=cross_min/300,
            counts={name:value.tolist() for name,value in counts.items()}, class_count_delta=difference.tolist())
    assert aggregate['replaced']==35688 and int(total['original'].sum())==int(total['global'].sum())==548*300
    classes = {str(label):dict(original=int(total['original'][label]), global_selected=int(total['global'][label]),
        delta=int(total['global'][label]-total['original'][label]), retained=int(total['retained'][label]),
        removed=int(total['removed'][label]), added=int(total['added'][label])) for label in range(10)}
    replacements = aggregate['replaced']
    fractions = {key:aggregate[key]/replacements for key in
                 ('cross_class_min','cross_class_max','within_class_min','within_class_max')}
    report = dict(images=548, replay_cache=str(REPLAY), source_class_cache=str(SOURCE),
        identities_and_original_selection_exact=True,
        class_definition='Original corrected C pool logits argmax; no GT labels/frequencies used.',
        aggregate=aggregate, fractions_of_35688_replacements=fractions,
        per_image_total_variation=distribution([row['class_distribution_total_variation'] for row in per_image.values()]),
        aggregate_class_distribution_total_variation=float((total['global']-total['original']).abs().sum())/(2*548*300),
        mean_replaced_per_image=replacements/548,
        mean_actual_identity_retained_per_image=aggregate['retained']/548,
        mean_class_count_overlap_per_image=aggregate['class_count_overlap']/548,
        bound_definition='For each image let R=removed=added, r_c/a_c their class counts. '
            'cross_min=sum|a_c-r_c|/2; within_max=sum min(r_c,a_c); '
            'within_min=max(0,max_c(r_c+a_c)-R); cross_max=R-within_min. '
            'Bounds are summed per image, never pairing candidates across images.',
        bound_interpretation='There is no observed removed-to-added correspondence. These are sharp bounds over possible '
            'bijections, not counts of causal swap actions. Class-count overlap includes retained IDs plus maximum '
            'possible same-class replacements; it is not candidate-identity retention.',
        class_centering=centering_identity_check(),
        residual_scores_available=False,
        cannot_infer='Current replay cache has identities and scalar summaries, not full learned per-candidate scores. '
            'It cannot determine per-class residual means, their explained variance, centered selection or AP. '
            'Budget changes alone do not prove class-offset drift; within-class tail changes can also move budgets.',
        classes=classes, per_image=per_image)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key:report[key] for key in ('aggregate','fractions_of_35688_replacements',
        'per_image_total_variation','aggregate_class_distribution_total_variation',
        'mean_replaced_per_image','mean_actual_identity_retained_per_image',
        'mean_class_count_overlap_per_image','class_centering','classes')}, indent=2))


if __name__=='__main__':
    main()
