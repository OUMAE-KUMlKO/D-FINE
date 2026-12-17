import unittest

from tools.profile_g5_wide_scoring import scoring_bound


def test_scoring_bound_uses_six_disjoint_heads_and_excludes_nested_ranges():
    times = {'forward': 100., 'forward_and_postprocess': 102.}
    for layer in range(6):
        times[f'layer{layer}/head'] = 10.
        times[f'layer{layer}/score_head'] = 2.
        times[f'layer{layer}/query_projection'] = .5
        times[f'layer{layer}/score_linear_in'] = 1.8
    result = scoring_bound(times)
    assert result['six_heads_ms'] == 60.
    assert result['score_head_ms'] == 12.
    assert result['score_plus_query_ms'] == 15.
    assert result['score_share_of_heads_pct'] == 20.
    assert result['score_only_zero_cost_forward_upper_bound_pct'] == 12.
    assert result['score_plus_query_zero_cost_forward_upper_bound_pct'] == 15.


def test_scoring_bound_does_not_describe_half_width_as_zero_cost():
    times = {'forward': 100., 'forward_and_postprocess': 100.}
    for layer in range(6):
        times[f'layer{layer}/head'] = 10.
        times[f'layer{layer}/score_head'] = 2.
        times[f'layer{layer}/query_projection'] = .5
    assert scoring_bound(times)['score_only_ideal_half_time_forward_gain_pct'] == 6.


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(test) for test in (
        test_scoring_bound_uses_six_disjoint_heads_and_excludes_nested_ranges,
        test_scoring_bound_does_not_describe_half_width_as_zero_cost,
    ))
