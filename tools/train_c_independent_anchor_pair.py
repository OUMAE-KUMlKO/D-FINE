#!/usr/bin/env python3
"""Reuse the validated C anchor pair, changing only the base VFL matching."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_native_anchor_pair as pair
from tools.c_independent_score_anchor import CIndependentScoreAnchor

_build_pair = pair.build_pair


def build_pair(args, device):
    result = _build_pair(args, device)
    result[-1].update(base_matching='independent_pool_hungarian',
                      corrected_matching='original_pool_hungarian',
                      method='C native-score anchoring with independent base targets')
    return result


def main():
    pair.CNativeScoreAnchor = CIndependentScoreAnchor
    pair.build_pair = build_pair
    pair.main()


if __name__ == '__main__':
    main()
