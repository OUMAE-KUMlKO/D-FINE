"""Instantaneous Ws amplitude on one unchanged ON/OFF pair of model forwards.

All RMS values reduce the channel dimension per query. Differences are computed
after copying activations to CPU float64; ratios clamp their RMS denominator to
1e-12. ``activation_delta_ratio`` uses the ON activation as its denominator.
The caller disables Ws only for the OFF forward and supplies deduplicated image
records to ``summarize_amplitude``.
"""
import torch
from torch.nn import functional as F


EPSILON = 1e-12
AMPLITUDE_METRICS = (
    'base_projection_rms', 'ws_projection_rms', 'ws_to_base_ratio',
    'activation_on_rms', 'activation_delta_rms', 'activation_delta_ratio',
    'content_on_rms', 'content_off_rms', 'content_delta_rms',
    'content_delta_to_on_ratio', 'query_rms', 'content_delta_to_query_ratio',
)
STAGE_METRICS = (
    'gate_mean', 'gate_rms', 'gate_min', 'gate_max',
    'gate_fraction_below_0_01', 'gate_fraction_below_0_1',
    'gated_delta_rms', 'gate_delta_gain', 'output_delta_gain',
    'predicted_content_delta_rms', 'projection_roundoff_rms',
    'activation_delta_zero', 'gated_delta_zero',
)


def _rms(value):
    return value.square().mean(-1).sqrt()


class SpatialAmplitudeCapture:
    """Read-only hooks for exactly one ON then one OFF content-head invocation.

    Usage: enter the context, run ON, call ``begin_off()``, run OFF under
    ``disabled_branch(model, 'spatial')``, then call ``result()``. Results are
    detached CPU float64 tensors with shape [batch, selected queries]. Hooks are
    removed on both normal exit and exceptions; model weights are never changed.
    ``decompose=True`` also observes the gate and actual gated hidden tensor to
    separate the gate's RMS transfer from the output projection's RMS transfer.
    """

    def __init__(self, head, decompose=False):
        if getattr(head, 'spatial_projection', None) is None:
            raise ValueError('Amplitude capture requires a spatial content projection')
        self.head = head
        self.decompose = decompose
        self.phase = None
        self.handles = []
        self.values = {'on': {}, 'off': {}}

    def __enter__(self):
        if self.phase is not None:
            raise RuntimeError('Amplitude capture contexts cannot be reused')
        self.phase = 'on'
        try:
            for name, module in (('base', self.head.input_projection),
                                 ('ws', self.head.spatial_projection),
                                 ('activation', self.head.activation)):
                def hook(_module, _inputs, output, name=name):
                    if self.phase == 'on' or name == 'activation':
                        self._record(name, output)
                self.handles.append(module.register_forward_hook(hook))
            if self.decompose:
                self.handles.append(self.head.query_gate.register_forward_hook(self._gate_hook))
                self.handles.append(self.head.output_projection.register_forward_pre_hook(self._gated_hook))
            self.handles.append(self.head.register_forward_hook(self._head_hook))
        except Exception:
            self._remove_hooks()
            raise
        return self

    def _record(self, name, value):
        if name in self.values[self.phase]:
            raise RuntimeError(f'Expected exactly one {self.phase} call for {name}')
        if not isinstance(value, torch.Tensor) or value.ndim != 3:
            raise ValueError(f'{name} must have shape [batch, queries, channels]')
        value = value.detach().to(device='cpu', dtype=torch.float64, copy=True)
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite {self.phase} {name} in amplitude capture')
        self.values[self.phase][name] = value

    def _gate_hook(self, _module, _inputs, output):
        # Match the real head's 2*sigmoid in its native dtype/device before the
        # CPU float64 copy; applying sigmoid after that copy changes rounding.
        self._record('gate', 2 * output.detach().sigmoid())

    def _gated_hook(self, _module, inputs):
        self._record('gated', inputs[0])

    def _head_hook(self, _module, inputs, output):
        self._record('content', output)
        if self.phase == 'on':
            if len(inputs) < 2:
                raise ValueError('Content head query must be provided as its second input')
            self._record('query', inputs[1])

    def _validate(self, phase):
        expected = {'base', 'ws', 'activation', 'content', 'query'} if phase == 'on' else {
            'activation', 'content'}
        if self.decompose:
            expected |= {'gate', 'gated'}
        if set(self.values[phase]) != expected:
            raise RuntimeError(f'Expected exactly one complete {phase} content-head forward')

    def begin_off(self):
        if self.phase != 'on':
            raise RuntimeError('begin_off requires a completed ON forward')
        self._validate('on')
        self.phase = 'off'

    def result(self):
        if self.phase != 'off':
            raise RuntimeError('Amplitude capture requires both ON and OFF forwards')
        self._validate('on')
        self._validate('off')
        on, off = self.values['on'], self.values['off']
        shape = on['query'].shape[:2]
        if any(value.shape[:2] != shape for values in self.values.values() for value in values.values()):
            raise ValueError('ON/OFF amplitude batch and query dimensions must agree')
        if (on['base'].shape != on['ws'].shape or on['base'].shape != on['activation'].shape
                or on['activation'].shape != off['activation'].shape
                or on['content'].shape != off['content'].shape
                or on['content'].shape != on['query'].shape):
            raise ValueError('ON/OFF amplitude channel dimensions must agree')
        result = dict(
            base_projection_rms=_rms(on['base']), ws_projection_rms=_rms(on['ws']),
            activation_on_rms=_rms(on['activation']),
            activation_delta_rms=_rms(on['activation'] - off['activation']),
            content_on_rms=_rms(on['content']), content_off_rms=_rms(off['content']),
            content_delta_rms=_rms(on['content'] - off['content']), query_rms=_rms(on['query']),
        )
        for name, numerator, denominator in (
                ('ws_to_base_ratio', 'ws_projection_rms', 'base_projection_rms'),
                ('activation_delta_ratio', 'activation_delta_rms', 'activation_on_rms'),
                ('content_delta_to_on_ratio', 'content_delta_rms', 'content_on_rms'),
                ('content_delta_to_query_ratio', 'content_delta_rms', 'query_rms')):
            result[name] = result[numerator] / result[denominator].clamp_min(EPSILON)
        if self.decompose:
            if any(values[name].shape != on['activation'].shape
                   for values in self.values.values() for name in ('gate', 'gated')):
                raise ValueError('ON/OFF gate and gated channel dimensions must agree with activation')
            if not torch.equal(on['gate'], off['gate']):
                raise ValueError('ON/OFF gate values must be identical for stage decomposition')
            weight = self.head.output_projection.weight.detach().to(device='cpu', dtype=torch.float64)
            if weight.shape != (on['content'].shape[-1], on['gated'].shape[-1]):
                raise ValueError('Output projection dimensions must match gated and content channels')
            delta_gated = on['gated'] - off['gated']
            prediction = F.linear(delta_gated, weight, bias=None)
            gate = on['gate']
            result.update(
                gate_mean=gate.mean(-1), gate_rms=_rms(gate),
                gate_min=gate.amin(-1), gate_max=gate.amax(-1),
                gate_fraction_below_0_01=(gate < .01).double().mean(-1),
                gate_fraction_below_0_1=(gate < .1).double().mean(-1),
                gated_delta_rms=_rms(delta_gated),
                predicted_content_delta_rms=_rms(prediction),
                projection_roundoff_rms=_rms(on['content'] - off['content'] - prediction),
            )
            result['gate_delta_gain'] = result['gated_delta_rms'] / result['activation_delta_rms'].clamp_min(EPSILON)
            result['output_delta_gain'] = result['content_delta_rms'] / result['gated_delta_rms'].clamp_min(EPSILON)
            result['activation_delta_zero'] = (result['activation_delta_rms'] <= EPSILON).double()
            result['gated_delta_zero'] = (result['gated_delta_rms'] <= EPSILON).double()
        if any(not torch.isfinite(value).all() for value in result.values()):
            raise ValueError('Nonfinite derived amplitude metric')
        return result

    def _remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __exit__(self, exc_type, _exc_value, _traceback):
        self._remove_hooks()
        if exc_type is None:
            if self.phase != 'off':
                raise RuntimeError('Amplitude capture requires both ON and OFF forwards')
            self._validate('on')
            self._validate('off')


def _distribution(values):
    if not values.numel():
        return dict(mean=None, median=None, p90=None, p99=None, max=None)
    return dict(mean=values.mean().item(), median=values.quantile(.5).item(),
                p90=values.quantile(.9).item(), p99=values.quantile(.99).item(),
                max=values.max().item())


def summarize_amplitude(records, decompose=False):
    """Pool unique-image query amplitudes using the supplied fixed GT assignment.

    ``amplitude`` contains a length-Q list per metric for every selected query
    (300 in the diagnostic model). Matched groups index those lists using
    ``query_indices``; their size groups use aligned ``matched_gt_area`` in
    original annotation pixels. Empty groups have count zero and null statistics.
    Set ``decompose=True`` for records with the additional ``STAGE_METRICS``.
    """
    metrics = AMPLITUDE_METRICS + STAGE_METRICS if decompose else AMPLITUDE_METRICS
    all_values = {key: [] for key in metrics}
    matched_values = {key: [] for key in metrics}
    matched_areas = []
    for record in records:
        amplitude = record['amplitude']
        if set(amplitude) != set(metrics):
            raise ValueError('Image amplitude must contain all documented metrics')
        count = len(amplitude['query_rms'])
        indices, areas = record['query_indices'], record['matched_gt_area']
        if len(indices) != len(areas) or any(index < 0 or index >= count for index in indices):
            raise ValueError('Matched query indices and GT areas must align with the query amplitudes')
        matched_areas.extend(areas)
        for key in metrics:
            values = amplitude[key]
            if len(values) != count:
                raise ValueError('Image amplitude metric lengths must agree')
            all_values[key].extend(values)
            matched_values[key].extend(values[index] for index in indices)
    all_values = {key: torch.tensor(values, dtype=torch.float64) for key, values in all_values.items()}
    matched_values = {key: torch.tensor(values, dtype=torch.float64) for key, values in matched_values.items()}
    areas = torch.tensor(matched_areas, dtype=torch.float64)
    if (not torch.isfinite(areas).all()
            or any(not torch.isfinite(values).all() for values in all_values.values())):
        raise ValueError('Amplitude summary requires finite measurements and GT areas')
    groups = dict(all_queries=dict(
        count=len(all_values['query_rms']),
        metrics={key: _distribution(values) for key, values in all_values.items()}))
    masks = dict(matched_pairs=torch.ones(len(areas), dtype=torch.bool),
                 matched_small=areas < 32**2,
                 matched_medium=(areas >= 32**2) & (areas < 96**2),
                 matched_large=areas >= 96**2)
    for name, mask in masks.items():
        groups[name] = dict(count=int(mask.sum()), metrics={
            key: _distribution(values[mask]) for key, values in matched_values.items()})
    summary = dict(
        unique_images=len(records), epsilon=EPSILON,
        definitions=dict(
            rms='per-query root mean square over channels; CPU float64',
            all_queries='all selected queries per image (300 in this model), including unmatched queries',
            matched_pairs='only the fixed query_indices/GT pairs supplied by image_geometry_record',
            sizes='original annotation area: small <1024, medium [1024,9216), large >=9216',
            delta='RMS of the ON-minus-OFF vector, not the difference of two RMS values',
            ratios='per-query numerator / max(denominator, 1e-12), then pooled for distribution statistics',
            ws_to_base_ratio='ws_projection_rms / base_projection_rms',
            activation_delta_ratio='activation_delta_rms / activation_on_rms',
            content_delta_to_on_ratio='content_delta_rms / content_on_rms',
            content_delta_to_query_ratio='content_delta_rms / query_rms',
        ), groups=groups)
    if decompose:
        summary['definitions'].update(
            gate='2*sigmoid(query_gate logits), reconstructed on the original device/dtype before CPU float64; identical ON/OFF',
            gate_mean='mean of gate across hidden channels per query',
            gate_rms='RMS of gate across hidden channels per query',
            gate_min='minimum gate across hidden channels per query',
            gate_max='maximum gate across hidden channels per query',
            gate_fraction_below_0_01='fraction of hidden channels with gate < 0.01 per query',
            gate_fraction_below_0_1='fraction of hidden channels with gate < 0.1 per query',
            gated_delta_rms='RMS of actual ON-minus-OFF input vectors captured before output_projection',
            gate_delta_gain='gated_delta_rms / max(activation_delta_rms, 1e-12); effective change transfer, not mean gate',
            output_delta_gain='content_delta_rms / max(gated_delta_rms, 1e-12); per-channel RMS transfer (32 to 256 channels in this model), not an L2 norm ratio',
            predicted_content_delta_rms='RMS of F.linear(actual gated ON-minus-OFF, output weight, bias=None) in CPU float64; shared bias cancels',
            projection_roundoff_rms='RMS of actual content ON-minus-OFF minus the CPU float64 linear prediction',
            activation_delta_zero='1 if activation_delta_rms <= 1e-12, else 0; gate_delta_gain denominator at/below the clamp threshold',
            gated_delta_zero='1 if gated_delta_rms <= 1e-12, else 0; output_delta_gain denominator at/below the clamp threshold',
        )
    return summary
