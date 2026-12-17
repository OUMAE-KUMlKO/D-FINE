#!/usr/bin/env python3
"""Observe final LQE score components in the unchanged full-validation candidate-swap oracle."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import sys
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import diagnose_c_qualified_swap_oracle as base
from tools import evaluate_c_reranking_strength as provider
from tools.c_oracle_score_split import LQEScoreCapture, final_record as split_final_record, summarize_score_split

METHOD = 'original_and_oracle_selection_final_lqe_raw_score_split'


def verify_reference_records(records, reference):
    """Every old record field must match; only new score observations may be added."""
    def check(actual, expected, path):
        if isinstance(expected, torch.Tensor):
            if (not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype
                    or not torch.equal(actual, expected)):
                raise RuntimeError(f'24968 reference mismatch: {path}')
        elif isinstance(expected, dict):
            if not isinstance(actual, dict) or not expected.keys() <= actual.keys():
                raise RuntimeError(f'24968 reference fields missing: {path}')
            for key, value in expected.items():
                check(actual[key], value, f'{path}.{key}')
        elif actual != expected:
            raise RuntimeError(f'24968 reference mismatch: {path}')

    if records.keys() != reference.keys():
        raise RuntimeError('24968 reference image identities differ')
    for image_id, record in reference.items():
        check(records[image_id], record, f'image{image_id}')
    return dict(images=len(records), all_reference_fields_exact=True)


@contextmanager
def instrument_driver(args):
    original_build, original_write = provider.build_model, provider.write_json
    original_record, original_summary = base.final_record, base.summarize
    captures, initialization = [], {}

    def build_model(build_args):
        cfg, model, metadata = original_build(build_args)
        capture = LQEScoreCapture(model)
        captures.append(capture)
        capture.__enter__()
        metadata = dict(metadata, method=METHOD, source_entry=str(Path(__file__).resolve()),
                        score_split_module=str(ROOT/'tools/c_oracle_score_split.py'),
                        score_split_network_recomputation=False)
        initialization.update(metadata)
        return cfg, model, metadata

    def summarize(records):
        reference = torch.load(args.oracle_cache, map_location='cpu', weights_only=False)
        if (len(reference['images']) != 548 or reference['initialization']['epoch'] != 85
                or reference['initialization']['expected_metrics'] != initialization['expected_metrics']):
            raise ValueError('Expected the unchanged original-EMA24968 oracle cache covering548 images')
        exact = verify_reference_records(records, reference['images'])
        summary = original_summary(records)
        # The reused driver still reads by_gt_size.small.gt_count here.
        summary['score_split'] = summarize_score_split(records)
        summary['oracle_reference'] = dict(cache=str(args.oracle_cache.resolve()), **exact)
        return summary

    def write_json(path, report):
        if Path(path).name == 'report.json':
            report = dict(report, method=METHOD, source_entry=str(Path(__file__).resolve()),
                oracle_cache=str(args.oracle_cache.resolve()), oracle24968_records_exact=True,
                actual_raw_plus_quality_equals_final_logits=True,
                additional_network_forward_for_score_split=False,
                fixed_box_raw_score_counterfactual=True, ap_evaluated=False,
                interpretation=report['interpretation']+' Raw-versus-final scoring holds each selection\'s final boxes fixed; '
                    'this read-only counterfactual is not AP, a deployable model, or proof that LQE is harmful.')
        return original_write(path, report)

    provider.build_model, provider.write_json = build_model, write_json
    base.final_record, base.summarize = split_final_record, summarize
    try:
        yield
    finally:
        provider.build_model, provider.write_json = original_build, original_write
        base.final_record, base.summarize = original_record, original_summary
        for capture in reversed(captures):
            capture.close()


def run(args):
    with instrument_driver(args):
        base.run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output', 'baseline-cache', 'oracle-cache'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
