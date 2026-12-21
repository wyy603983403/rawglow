import hashlib
import json
import sys

import numpy as np
import pytest
import tifffile
from rawglow.ops.export_protected_denoise import export_protected_denoise
from PIL import ImageCms

CURVE_SETTINGS = {'toe_end': .08, 'shoulder_start': .30,
                  'highlight': .60, 'min_slope': .65}


def inputs(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    a = np.full((24,24,3), 32000, np.uint16)
    a[:12,:,0] = 65000
    b = a.copy(); b[:12,:,0] = 65535; b[12:] = 30000
    paths = [tmp_path/'source.tif', tmp_path/'candidate.tif']
    for p, pixels in zip(paths, (a,b)):
        tifffile.imwrite(p, pixels, photometric='rgb',
                         extratags=[(34675,'B',len(profile),profile,False)])
    return paths, a, b, profile


def test_exact_output_bound_to_report_and_no_overwrite(tmp_path):
    paths,a,b,profile = inputs(tmp_path)
    originals = [p.read_bytes() for p in paths]
    out = tmp_path/'protected'
    report = export_protected_denoise(*paths,out,start=.9,full=.97,aligned=True)
    with tifffile.TiffFile(out/'image.tif') as tf:
        result=tf.asarray()
        assert bytes(tf.pages[0].tags[34675].value)==profile
    assert np.array_equal(result[:12],a[:12])
    assert np.array_equal(result[12:],b[12:])
    assert report['before']['counts']['new_near_saturated_pixels']>0
    assert report['after']['counts']['new_near_saturated_pixels']==0
    assert report['files']['output']['sha256']==hashlib.sha256((out/'image.tif').read_bytes()).hexdigest()
    assert json.loads((out/'report.json').read_text())==report
    assert [p.read_bytes() for p in paths]==originals
    assert not report['quality_approved']
    with pytest.raises(FileExistsError):
        export_protected_denoise(*paths,out,start=.9,full=.97,aligned=True)


@pytest.mark.parametrize('aligned,start,full',[(False,.9,.97),(True,.97,.9),(1,.9,.97)])
def test_invalid_policy_leaves_no_output(tmp_path,aligned,start,full):
    paths,*_ = inputs(tmp_path)
    out=tmp_path/'protected'
    with pytest.raises(ValueError):
        export_protected_denoise(*paths,out,start=start,full=full,aligned=aligned)
    assert not out.exists()


def test_failed_readback_never_has_success_report(tmp_path,monkeypatch):
    import rawglow.ops.export_protected_denoise as module
    paths,*_ = inputs(tmp_path)
    original=module._load_tiff_with_profile
    def corrupt_output(path):
        arr,profile,evidence=original(path)
        if path.name=='image.tif':
            arr[0,0,0]=0
        return arr,profile,evidence
    monkeypatch.setattr(module,'_load_tiff_with_profile',corrupt_output)
    out=tmp_path/'protected'
    with pytest.raises(RuntimeError,match='readback'):
        export_protected_denoise(*paths,out,start=.9,full=.97,aligned=True)
    assert not (out/'report.json').exists()


@pytest.mark.parametrize('gain',[1,1.3])
def test_shadow_follows_protection_and_preserves_profile(tmp_path,gain):
    from rawglow.core.denoise_protection import protect_denoise_highlights
    from rawglow.studio_color import lift_scene_shadows
    paths,a,b,profile=inputs(tmp_path)
    expected=protect_denoise_highlights(a,b,start=.9,full=.97)
    expected=np.round(lift_scene_shadows(expected.astype(np.float32)/65535,
                      gain,soft_gamut=True)*65535).astype(np.uint16)
    out=tmp_path/'combined'
    report=export_protected_denoise(*paths,out,start=.9,full=.97,
                                    aligned=True,shadow_gain=gain)
    with tifffile.TiffFile(out/'image.tif') as tf:
        assert np.array_equal(tf.asarray(),expected)
        assert bytes(tf.pages[0].tags[34675].value)==profile
    assert report['policy']['order']==['protect_denoise_highlights','shadow_lift']
    assert report['denoise_only']['counts']['new_near_saturated_pixels']==0
    assert not report['quality_approved']


@pytest.mark.parametrize('gain',[True,float('nan'),float('inf'),.9,4.1,'1.3'])
def test_invalid_shadow_policy_creates_nothing(tmp_path,gain):
    paths,*_=inputs(tmp_path)
    out=tmp_path/'combined'
    with pytest.raises(ValueError,match='shadow_gain'):
        export_protected_denoise(*paths,out,start=.9,full=.97,
                                 aligned=True,shadow_gain=gain)
    assert not out.exists()


def contrast_inputs(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    a = np.empty((24, 24, 3), np.uint16)
    b = np.empty_like(a)
    a[:4], b[:4] = [65535, 800, 300], [64000, 1000, 300]
    a[4:8], b[4:8] = [65000, 9000, 9000], [65535, 10000, 10000]
    a[6:8], b[6:8] = [61000, 4000, 2000], [50000, 3000, 1500]
    a[8:12], b[8:12] = [0, 60000, 0], [0, 55000, 0]
    a[12:18], b[12:18] = 52000, 45000
    a[18:], b[18:] = 13107, 10000
    paths = [tmp_path/'source.tif', tmp_path/'candidate.tif']
    for path, pixels in zip(paths, (a, b)):
        tifffile.imwrite(path, pixels, photometric='rgb',
                         extratags=[(34675, 'B', len(profile), profile, False)])
    return paths, a, b, profile


@pytest.mark.parametrize('gain', [1, 1.3, 4])
def test_contrast_curve_after_protection_has_native_exact_output_and_source_qc(tmp_path, gain):
    from rawglow.core.candidate_quality import measure_candidate_change
    from rawglow.core.contrast_shadow_curve import lift_contrast_shadows_uint16
    from rawglow.core.denoise_protection import protect_denoise_highlights
    paths, source, candidate, profile = contrast_inputs(tmp_path)
    originals = [path.read_bytes() for path in paths]
    settings = CURVE_SETTINGS.copy()
    denoise_only = protect_denoise_highlights(source, candidate, start=.9, full=.97)
    expected = lift_contrast_shadows_uint16(
        denoise_only, gain, curve_settings=settings)
    out = tmp_path/'contrast'
    report = export_protected_denoise(
        *paths, out, start=.9, full=.97, aligned=True,
        shadow_gain=gain, curve_settings=settings)
    with tifffile.TiffFile(out/'image.tif') as tiff:
        result = tiff.asarray()
        assert result.dtype == np.uint16 and result.shape == source.shape
        np.testing.assert_array_equal(result, expected)
        assert bytes(tiff.pages[0].tags[34675].value) == profile
    assert [path.read_bytes() for path in paths] == originals
    assert settings == CURVE_SETTINGS
    assert report['policy']['order'] == [
        'protect_denoise_highlights', 'lift_contrast_shadows_uint16']
    for key, image in [('before', candidate), ('denoise_only', denoise_only),
                       ('after', expected)]:
        assert report[key] == measure_candidate_change(
            source, image, bright_luma_threshold=settings['highlight'])
        bright = report[key]['source_bright_pixels']
        assert bright['luma_threshold'] == settings['highlight']
        assert bright['pixel_count'] == 240
        assert bright['mean_absolute_rgb_change'] > 0
    # The curve copies its bright INPUT. Denoise changes there still appear in
    # final QC against the original source; they must not disappear from QC.
    assert report['after']['source_bright_pixels'] == report['denoise_only']['source_bright_pixels']
    assert report['before']['counts']['new_near_saturated_pixels'] > 0
    assert report['after']['counts']['new_near_saturated_pixels'] == 0
    np.testing.assert_array_equal(result[:4], source[:4])
    # An independent plateau calculation checks gain semantics and rounding.
    delta = (gain-1)/3*(1-settings['min_slope'])*(.6-.3)/1.5
    assert np.all(result[18:] == np.rint(10000+delta*65535))
    if gain > 1:
        wrong_order = protect_denoise_highlights(
            source, lift_contrast_shadows_uint16(candidate, gain, curve_settings=settings),
            start=.9, full=.97)
        # Source max is in the protection ramp while encoded Y is below .6.
        assert not np.array_equal(result[6:8], wrong_order[6:8])
    record = report['render_curve']
    assert record['mode'] == 'contrast_plateau'
    assert record['settings'] == settings
    assert record['gain_semantics'] == 'normalized strength (gain-1)/3, not RAW EV'
    protocol = record['protocol']
    assert protocol['luma_coefficients'] == [.2126, .7152, .0722]
    assert protocol['strength'] == (gain-1)/3
    assert protocol['delta'] == delta
    assert protocol['input'] == 'protected_denoise_uint16'
    assert protocol['qc_reference'] == 'original_source'
    assert protocol['bright_luma_threshold'] == settings['highlight']
    assert protocol['headroom_ceiling'] == .999-4*np.finfo(np.float32).eps
    assert json.loads((out/'report.json').read_text()) == report
    assert report['files']['output']['sha256'] == hashlib.sha256(
        (out/'image.tif').read_bytes()).hexdigest()
    assert report['state'] == 'complete_pending_review'
    assert report['manual_review_required'] is True
    assert report['quality_approved'] is False
    with pytest.raises(FileExistsError):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=gain, curve_settings=settings)


@pytest.mark.parametrize('gain', [None, 1, 1.3])
def test_explicit_none_retains_legacy_pixels_and_report_semantics(tmp_path, gain):
    paths, *_ = inputs(tmp_path)
    options = {'start': .9, 'full': .97, 'aligned': True, 'shadow_gain': gain}
    implicit = export_protected_denoise(*paths, tmp_path/'implicit', **options)
    explicit = export_protected_denoise(
        *paths, tmp_path/'explicit', curve_settings=None, **options)
    assert (tmp_path/'implicit'/'image.tif').read_bytes() == (
        tmp_path/'explicit'/'image.tif').read_bytes()
    assert implicit == explicit
    assert explicit['schema_version'] == 1 and 'render_curve' not in explicit
    for key in ['before', 'after', *(['denoise_only'] if gain is not None else [])]:
        assert 'source_bright_pixels' not in explicit[key]
    if gain is None:
        assert explicit['policy'] == {'start': .9, 'full': .97}
        assert 'denoise_only' not in explicit
    else:
        assert explicit['policy']['order'] == ['protect_denoise_highlights', 'shadow_lift']


@pytest.mark.parametrize('settings', [
    {}, [], 'contrast', {**CURVE_SETTINGS, 'extra': .1},
    {key: value for key, value in CURVE_SETTINGS.items() if key != 'toe_end'},
    {**CURVE_SETTINGS, 'toe_end': True},
    {**CURVE_SETTINGS, 'min_slope': np.bool_(True)},
    {**CURVE_SETTINGS, 'min_slope': '0.65'},
    {**CURVE_SETTINGS, 'toe_end': float('nan')},
    {**CURVE_SETTINGS, 'shoulder_start': float('inf')},
    {**CURVE_SETTINGS, 'toe_end': 10**400},
    {**CURVE_SETTINGS, 'toe_end': 0},
    {**CURVE_SETTINGS, 'toe_end': .31},
    {**CURVE_SETTINGS, 'shoulder_start': .6},
    {**CURVE_SETTINGS, 'highlight': .61},
    {**CURVE_SETTINGS, 'min_slope': 0},
    {**CURVE_SETTINGS, 'min_slope': 1},
])
def test_invalid_explicit_curve_leaves_no_output(tmp_path, settings):
    paths, *_ = inputs(tmp_path)
    out = tmp_path/'contrast'
    with pytest.raises(ValueError, match='curve|contrast|toe_end|min_slope'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=settings)
    assert not out.exists()


def test_curve_settings_requires_explicit_gain_before_reading_inputs(tmp_path):
    out = tmp_path/'contrast'
    with pytest.raises(ValueError, match='requires explicit shadow_gain'):
        export_protected_denoise(tmp_path/'missing-a', tmp_path/'missing-b', out,
                                 start=.9, full=.97, aligned=True,
                                 curve_settings=CURVE_SETTINGS)
    assert not out.exists()


@pytest.mark.parametrize('gain', [True, np.bool_(True), float('nan'), float('inf'),
                                .9, 4.1, '1.3', 10**400])
def test_curve_invalid_gain_leaves_no_output(tmp_path, gain):
    paths, *_ = inputs(tmp_path)
    out = tmp_path/'contrast'
    with pytest.raises(ValueError, match='shadow_gain'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=gain, curve_settings=CURVE_SETTINGS)
    assert not out.exists()


@pytest.mark.parametrize('violation', ['shape', 'dtype', 'icc'])
def test_curve_input_contract_fails_before_output(tmp_path, violation):
    paths, _, candidate, profile = contrast_inputs(tmp_path)
    if violation == 'shape':
        candidate = candidate[:23]
    elif violation == 'dtype':
        candidate = (candidate/257).astype(np.uint8)
    else:
        altered = bytearray(profile)
        altered[48:52] = b'TEST'  # Manufacturer header, beyond the ignored timestamp.
        profile = bytes(altered)
    tifffile.imwrite(paths[1], candidate, photometric='rgb',
                     extratags=[(34675, 'B', len(profile), profile, False)])
    out = tmp_path/'contrast'
    with pytest.raises(ValueError, match='matching|16-bit|ICC profiles differ'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=CURVE_SETTINGS)
    assert not out.exists()


@pytest.mark.parametrize('corruption', ['pixels', 'profile'])
def test_curve_failed_readback_never_has_success_report(tmp_path, monkeypatch, corruption):
    import rawglow.ops.export_protected_denoise as module
    paths, *_ = contrast_inputs(tmp_path)
    original = module._load_tiff_with_profile
    def corrupt_output(path):
        pixels, profile, evidence = original(path)
        if path.name == 'image.tif':
            if corruption == 'pixels':
                pixels[0, 0, 0] = 0
            else:
                profile += b'corrupted'
        return pixels, profile, evidence
    monkeypatch.setattr(module, '_load_tiff_with_profile', corrupt_output)
    out = tmp_path/'contrast'
    with pytest.raises(RuntimeError, match='readback'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=CURVE_SETTINGS)
    assert not (out/'report.json').exists()


@pytest.mark.parametrize('changed_input', ['source.tif', 'candidate.tif'])
def test_curve_input_hash_mismatch_never_has_success_report(tmp_path, monkeypatch, changed_input):
    import rawglow.ops.export_protected_denoise as module
    paths, *_ = contrast_inputs(tmp_path)
    original = module._digest
    monkeypatch.setattr(module, '_digest', lambda path:
                        'changed' if path.name == changed_input else original(path))
    out = tmp_path/'contrast'
    with pytest.raises(RuntimeError, match='input changed'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=CURVE_SETTINGS)
    assert not (out/'report.json').exists()


@pytest.mark.parametrize('corruption', ['resize', 'float'])
def test_curve_requires_native_uint16_computed_output(tmp_path, monkeypatch, corruption):
    import rawglow.ops.export_protected_denoise as module
    paths, *_ = contrast_inputs(tmp_path)
    def broken_curve(pixels, gain, *, curve_settings):
        return pixels[:1] if corruption == 'resize' else pixels.astype(np.float32)/65535
    monkeypatch.setattr(module, 'lift_contrast_shadows_uint16', broken_curve)
    out = tmp_path/'contrast'
    with pytest.raises(RuntimeError, match='native uint16'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=CURVE_SETTINGS)
    assert not out.exists()


def test_curve_write_failure_never_has_success_report(tmp_path, monkeypatch):
    import rawglow.ops.export_protected_denoise as module
    paths, *_ = contrast_inputs(tmp_path)
    def failed_write(*args, **kwargs):
        raise OSError('injected write failure')
    monkeypatch.setattr(module.tifffile, 'imwrite', failed_write)
    out = tmp_path/'contrast'
    with pytest.raises(OSError, match='write failure'):
        export_protected_denoise(*paths, out, start=.9, full=.97, aligned=True,
                                 shadow_gain=1.3, curve_settings=CURVE_SETTINGS)
    assert not (out/'report.json').exists()


def test_curve_cli_reads_explicit_json(tmp_path, monkeypatch, capsys):
    import rawglow.ops.export_protected_denoise as module
    paths, *_ = contrast_inputs(tmp_path)
    settings_path = tmp_path/'curve.json'
    settings_path.write_text(json.dumps(CURVE_SETTINGS))
    out = tmp_path/'contrast'
    monkeypatch.setattr(sys, 'argv', ['export_protected_denoise', '--source', str(paths[0]),
        '--candidate', str(paths[1]), '--output', str(out), '--start', '.9', '--full', '.97',
        '--aligned', '--shadow-gain', '1.3', '--curve-settings', str(settings_path)])
    module.main()
    report = json.loads((out/'report.json').read_text())
    assert report['render_curve']['settings'] == CURVE_SETTINGS
    assert json.loads(capsys.readouterr().out)['state'] == 'complete_pending_review'


@pytest.mark.parametrize('settings_json, gain_option', [
    ('{"toe_end": .08}', ['--shadow-gain', '1.3']),
    ('{}', ['--shadow-gain', '1.3']),
    (json.dumps(CURVE_SETTINGS), []),
])
def test_invalid_curve_cli_creates_nothing(tmp_path, monkeypatch, settings_json, gain_option):
    import rawglow.ops.export_protected_denoise as module
    settings_path = tmp_path/'curve.json'
    settings_path.write_text(settings_json)
    out = tmp_path/'contrast'
    monkeypatch.setattr(sys, 'argv', ['export_protected_denoise', '--source', str(tmp_path/'a'),
        '--candidate', str(tmp_path/'b'), '--output', str(out), '--start', '.9', '--full', '.97',
        '--aligned', '--curve-settings', str(settings_path), *gain_option])
    with pytest.raises(ValueError):
        module.main()
    assert not out.exists()
