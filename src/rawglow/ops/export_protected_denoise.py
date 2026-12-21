"""Export an experimental protected denoise candidate, never automatic delivery."""
from __future__ import annotations

import argparse
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np
import tifffile

from rawglow.core.candidate_quality import measure_candidate_change
from rawglow.core.contrast_shadow_curve import lift_contrast_shadows_uint16, validate_contrast_curve
from rawglow.core.denoise_protection import protect_denoise_highlights
from rawglow.ops.review_exposure_candidates import _load_tiff_with_profile


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_protected_denoise(source, candidate, output, *, start, full, aligned,
                            shadow_gain=None, curve_settings=None):
    """New directory only; a success report requires exact TIFF readback.

    Caller attests alignment. Embedded profiles must match except timestamp.
    A failed write may leave diagnostic output, but never a success report.
    Thresholds are explicit; source noise is retained in protected highlights.
    Optional shadow gain is a separately selected exposure policy, never a
    denoise-quality decision. It is applied after highlight protection.
    Explicit curve_settings selects the native contrast plateau renderer and
    requires shadow_gain; gain is its normalized strength, not RAW EV or RGB
    multiplication. None retains the original shadow renderer/report contract.
    """
    if aligned is not True:
        raise ValueError('explicit geometric alignment attestation required')
    if shadow_gain is not None:
        if isinstance(shadow_gain, (bool, np.bool_)) or not isinstance(shadow_gain, Real):
            raise ValueError('shadow_gain must be a finite number in [1,4]')
        try:
            shadow_gain = float(shadow_gain)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError('shadow_gain must be a finite number in [1,4]') from error
        if not np.isfinite(shadow_gain) or not 1 <= shadow_gain <= 4:
            raise ValueError('shadow_gain must be a finite number in [1,4]')
    if curve_settings is not None:
        if shadow_gain is None:
            raise ValueError('curve_settings requires explicit shadow_gain')
        curve_settings = validate_contrast_curve(curve_settings)
    source, candidate = Path(source).resolve(strict=True), Path(candidate).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('output directory must be new')
    a, profile, source_evidence = _load_tiff_with_profile(source)
    b, other_profile, candidate_evidence = _load_tiff_with_profile(candidate)
    if profile[:24]+profile[36:] != other_profile[:24]+other_profile[36:]:
        raise ValueError('ICC profiles differ beyond export timestamp')
    protected = protect_denoise_highlights(a, b, start=start, full=full)
    qc_options = ({} if curve_settings is None else
                  {'bright_luma_threshold': curve_settings['highlight']})
    denoise_only_evidence = None
    if shadow_gain is not None:
        denoise_only_evidence = measure_candidate_change(a, protected, **qc_options)
        if curve_settings is None:
            from rawglow.studio_color import lift_scene_shadows_uint16
            protected = lift_scene_shadows_uint16(
                protected, shadow_gain, soft_gamut=True)
        else:
            protected = lift_contrast_shadows_uint16(
                protected, shadow_gain, curve_settings=curve_settings)
    if protected.dtype != np.uint16 or protected.shape != a.shape:
        raise RuntimeError('computed output must retain native uint16 RGB dimensions')
    output.mkdir(exist_ok=False)
    target = output/'image.tif'
    with target.open('xb') as stream:
        tifffile.imwrite(stream, protected, photometric='rgb',
                         extratags=[(34675, 'B', len(profile), profile, False)])
    reread, saved_profile, output_evidence = _load_tiff_with_profile(target)
    if saved_profile != profile or not np.array_equal(reread, protected):
        raise RuntimeError('protected TIFF readback differs from computed pixels or ICC')
    if (_digest(source) != source_evidence['sha256']
            or _digest(candidate) != candidate_evidence['sha256']):
        raise RuntimeError('input changed during export')
    report = {
        'schema_version': 1, 'state': 'complete_pending_review',
        'quality_approved': False, 'manual_review_required': True,
        'alignment_evidence': 'caller_attestation_not_inferred',
        'policy': {'start': float(start), 'full': float(full)},
        'files': {'source': source_evidence, 'candidate': candidate_evidence,
                  'output': {'path': 'image.tif', **output_evidence}},
        'before': measure_candidate_change(a, b, **qc_options),
        'after': measure_candidate_change(a, reread, **qc_options),
        'limitations': ['retains_source_highlight_noise', 'not_universal_clipping_repair',
                        'no_noise_texture_or_aesthetic_approval']}
    if shadow_gain is not None:
        report['policy']['shadow_gain'] = float(shadow_gain)
        report['policy']['order'] = ['protect_denoise_highlights', 'shadow_lift']
        report['denoise_only'] = denoise_only_evidence
        report['limitations'].append('shadow_lift_can_amplify_remaining_noise')
    if curve_settings is not None:
        report['policy']['order'] = ['protect_denoise_highlights',
                                     'lift_contrast_shadows_uint16']
        a_toe, b_shoulder, c_highlight, m_slope = (
            curve_settings[key] for key in
            ('toe_end', 'shoulder_start', 'highlight', 'min_slope'))
        strength = (shadow_gain-1)/3
        report['render_curve'] = {
            'mode': 'contrast_plateau', 'settings': curve_settings,
            'gain_semantics': 'normalized strength (gain-1)/3, not RAW EV',
            'protocol': {
                'schema_version': 1,
                'input': 'protected_denoise_uint16',
                'luma_proxy': 'encoded Rec.709 RGB, not physical luminance',
                'luma_coefficients': [.2126, .7152, .0722],
                'strength': strength,
                'delta': strength*(1-m_slope)*(c_highlight-b_shoulder)/1.5,
                'delta_formula': '(gain-1)/3*(1-min_slope)*(highlight-shoulder_start)/1.5',
                'smoothstep': 's(t)=t*t*(3-2*t)',
                'window': 's(clip(y/toe_end,0,1))*(1-s(clip((y-shoulder_start)/(highlight-shoulder_start),0,1)))',
                'rise_interval': [0, a_toe],
                'plateau_interval': [a_toe, b_shoulder],
                'fall_interval': [b_shoulder, c_highlight],
                'curve': 'F(y)=y+delta*window(y)',
                'rgb_rule': 'shared scalar F(y)/y, not RGB multiplication by gain',
                'headroom_ceiling': float(.999-4*np.finfo(np.float32).eps),
                'headroom_rule': 'scalar capped by max(1,ceiling/max(R,G,B))',
                'identity_rule': 'curve input y>=highlight or black copied exactly',
                'slope_bound': 'unquantized grayscale F prime >= min_slope; plateau F prime = 1',
                'quantization': 'np.rint(normalized RGB*65535) to uint16',
                'qc_reference': 'original_source',
                'bright_luma_threshold': c_highlight,
            },
        }
        report['limitations'].extend([
            'curve_slope_bound_is_unquantized_grayscale_only',
            'curve_gamut_and_quantization_can_change_coloured_gradients',
        ])
    with (output/'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=float, required=True)
    parser.add_argument('--full', type=float, required=True)
    parser.add_argument('--aligned', action='store_true', required=True)
    parser.add_argument('--shadow-gain', type=float)
    parser.add_argument('--curve-settings', type=Path,
                        help='opt-in JSON with toe_end, shoulder_start, highlight, min_slope; requires shadow-gain')
    args = vars(parser.parse_args())
    if args['curve_settings'] is not None:
        args['curve_settings'] = json.loads(args['curve_settings'].read_text())
    result = export_protected_denoise(**args)
    print(json.dumps({'state': result['state'], 'output': result['files']['output']}))


if __name__ == '__main__':
    main()
