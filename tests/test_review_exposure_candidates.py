import json

import numpy as np
import pytest
import tifffile
from rawglow.ops.review_exposure_candidates import review_manifest
from PIL import ImageCms


def setup(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    for name, value in [('source', 13000), ('lift', 26000)]:
        tifffile.imwrite(tmp_path/(name+'.tif'), np.full((8, 8, 3), value, np.uint16),
                         photometric='rgb', extratags=[(34675, 'B', len(profile), profile, False)])
    manifest = {'schema_version': 1, 'aligned': True, 'source': 'source.tif',
                'candidates': [{'name': 'lift', 'path': 'lift.tif'}],
                'regions': {'face': [1, 1, 4, 4]}, 'targets': {'face': .4},
                'budgets': {'new_near_white_fraction': .001,
                            'new_near_saturated_fraction': .0002}}
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    return path, tmp_path/'report.json', manifest


def test_real_tiff_review_and_no_overwrite(tmp_path):
    manifest, report, _ = setup(tmp_path)
    before = (tmp_path/'source.tif').read_bytes()
    result = review_manifest(manifest, report)
    assert result['selected'] == 'lift'
    assert result['state'] == 'complete_pending_review'
    assert not result['quality_approved']
    assert len(result['files']['lift']['sha256']) == 64
    assert json.loads(report.read_text()) == result
    assert (tmp_path/'source.tif').read_bytes() == before
    with pytest.raises(FileExistsError):
        review_manifest(manifest, report)


def test_optional_native_diagnostics_do_not_change_selection(tmp_path):
    path, report, manifest = setup(tmp_path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    for name, value in [('source', 13000), ('lift', 26000)]:
        tifffile.imwrite(tmp_path/(name+'.tif'), np.full((32,32,3),value,np.uint16),
                         photometric='rgb', extratags=[(34675,'B',len(profile),profile,False)])
    manifest['diagnostic_regions'] = {'texture': [2,2,24,24]}
    path.write_text(json.dumps(manifest))
    result = review_manifest(path, report)
    diagnostic = result['paired_region_evidence']
    assert not diagnostic['affects_selection']
    assert result['selected'] == 'lift' and not result['quality_approved']
    assert diagnostic['candidates']['baseline']['texture']['paired_mean_absolute_rgb_change'] == 0
    assert diagnostic['candidates']['lift']['texture']['supported_pixels'] == 400
    assert json.loads(report.read_text()) == result


@pytest.mark.parametrize('regions', [[], {'x':[0,0,19,20]}, {'x':[0,0,20,20]},
                                    {'x':[False,0,20,20]}])
def test_invalid_native_diagnostics_fail_before_report(tmp_path, regions):
    path, report, manifest = setup(tmp_path)
    manifest['diagnostic_regions'] = regions
    path.write_text(json.dumps(manifest))
    with pytest.raises(TypeError if isinstance(regions, list) else ValueError):
        review_manifest(path, report)
    assert not report.exists()


def test_robust_manifest_uses_verified_tiffs(tmp_path):
    path, report, manifest = setup(tmp_path)
    policy = {'regions': manifest.pop('regions'), 'targets': manifest.pop('targets')}
    manifest.update(selection_policy='robust-near-best', variants={'first': policy,
                    'shifted': {'regions': {'face': [2,2,4,4]}, 'targets': {'face': .4}}},
                    min_improvement=.01, max_regret=.005)
    path.write_text(json.dumps(manifest))
    result = review_manifest(path, report)
    assert result['selected'] == 'lift'
    assert result['selection_policy'] == 'robust-near-best'
    assert len(result['files']) == 2
    assert not result['quality_approved']
    assert json.loads(report.read_text()) == result


def test_optional_structure_diagnostics_preserve_selection_and_default_report(tmp_path):
    path, report, manifest = setup(tmp_path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    for name, value in [('source', 13000), ('lift', 26000)]:
        image = np.full((64,64,3),value,np.uint16)
        image[:,32:] += 5000
        tifffile.imwrite(tmp_path/(name+'.tif'),image,photometric='rgb',
                         extratags=[(34675,'B',len(profile),profile,False)])
    manifest['diagnostic_regions'] = {'edge': [0,0,64,64]}
    path.write_text(json.dumps(manifest))
    original = review_manifest(path, report)
    assert 'paired_structure_evidence' not in original
    manifest['structure_diagnostics'] = {'edge_threshold':.005,'min_edge_pixels':32}
    path.write_text(json.dumps(manifest))
    revised = review_manifest(path,tmp_path/'structure.json')
    diagnostics = revised.pop('paired_structure_evidence')
    assert revised == original
    assert not diagnostics['affects_selection']
    assert diagnostics['candidates']['baseline']['edge']['state'] == 'measured'
    assert not diagnostics['candidates']['lift']['edge']['quality_approved']


@pytest.mark.parametrize('settings', [None, {}, {'edge_threshold':.005,'min_edge_pixels':0},
                                    {'edge_threshold':.005,'min_edge_pixels':32}])
def test_invalid_or_unbound_structure_diagnostics_no_report(tmp_path, settings):
    path, report, manifest = setup(tmp_path)
    manifest['structure_diagnostics'] = settings
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        review_manifest(path,report)
    assert not report.exists()


@pytest.mark.parametrize('extra', [{'selection_policy':'unknown'},
                                  {'variants':{}}, {'selection_policy':'robust-near-best'}])
def test_ambiguous_policy_fails_before_report(tmp_path, extra):
    path, report, manifest = setup(tmp_path)
    manifest.update(extra)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        review_manifest(path, report)
    assert not report.exists()


@pytest.mark.parametrize('field,value', [('aligned', False), ('schema_version', 2),
                                        ('candidates', [])])
def test_invalid_manifest_no_report(tmp_path, field, value):
    path, report, manifest = setup(tmp_path)
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        review_manifest(path, report)
    assert not report.exists()


@pytest.mark.parametrize('kind', ['missing_icc', '8bit', 'orientation', 'shape', 'profile'])
def test_incompatible_tiff_fails_without_success_report(tmp_path, kind):
    path, report, _ = setup(tmp_path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    tags = [(34675, 'B', len(profile), profile, False)]
    dtype, shape = np.uint16, (8, 8, 3)
    if kind == 'missing_icc':
        tags = []
    elif kind == '8bit':
        dtype = np.uint8
    elif kind == 'orientation':
        tags.append((274, 'H', 1, 6, False))
    elif kind == 'shape':
        shape = (7, 8, 3)
    elif kind == 'profile':
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('LAB')).tobytes()
        tags = [(34675, 'B', len(profile), profile, False)]
    tifffile.imwrite(tmp_path/'lift.tif', np.zeros(shape, dtype), photometric='rgb', extratags=tags)
    with pytest.raises(ValueError):
        review_manifest(path, report)
    assert not report.exists()
