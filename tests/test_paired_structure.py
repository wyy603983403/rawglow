import cv2
import numpy as np
import pytest
from rawglow.core.paired_structure import measure_paired_structure, validate_structure_settings


def image():
    a = np.full((80, 96, 3), .35)
    a[:, 48:] = .65
    return a


def measure(a, b, **extra):
    return measure_paired_structure(a, b, support=extra.pop('support', np.ones(a.shape[:2], bool)),
                                   edge_threshold=.005, min_edge_pixels=64, **extra)


def test_identity_without_mutation_and_fixed_native_support():
    a = image().astype(np.float32)
    mask = np.ones(a.shape[:2], bool)
    before = a.copy()
    r = measure(a, a, support=mask)
    assert r['supported_pixels'] == 70*86
    assert r['all_scales_supported'] and r['state'] == 'measured'
    for scale in r['scales'].values():
        e = scale['edge_evidence']
        assert e['gradient_projection_ratio'] == pytest.approx(1)
        assert e['gradient_vector_change_rms'] == 0
        assert e['direction_reversal_fraction'] == 0
        assert scale['low_frequency_chroma_change_mean_255'] == 0
    assert not r['quality_approved'] and not r['automatic_apply']
    assert mask.all() and np.array_equal(a, before)


def test_blur_attenuates_source_edges_and_cannot_approve_texture():
    a = image()
    b = cv2.GaussianBlur(a, (15, 15), 3)
    r = measure(a, b)
    assert r['scales']['fine']['edge_evidence']['gradient_projection_ratio'] < .8
    assert r['scales']['coarse']['edge_evidence']['gradient_projection_ratio'] < 1
    assert not r['quality_approved']


def test_candidate_edges_cannot_replace_source_support():
    a = image()
    b = a.copy()
    b[:30, :20] = .9
    r, identity = measure(a, b), measure(a, a)
    for name, row in r['scales'].items():
        assert row['source_edge_pixels'] == identity['scales'][name]['source_edge_pixels']
        assert row['edge_evidence']['gradient_projection_ratio'] == pytest.approx(1)


def test_contrast_increase_and_reversal_have_signed_projection():
    a = image()
    for b, ratio, reversals in ((.5+1.5*(a-.5), 1.5, 0), (1-a, -1, 1)):
        for row in measure(a, b)['scales'].values():
            e = row['edge_evidence']
            assert e['gradient_projection_ratio'] == pytest.approx(ratio)
            assert e['direction_reversal_fraction'] == reversals


def test_isoluminant_colour_shift_is_not_hidden_by_unchanged_edges():
    a = image()
    b = a+np.array([.03, -.03*.2126/.7152, 0])
    for row in measure(a, b)['scales'].values():
        assert row['edge_evidence']['gradient_projection_ratio'] == pytest.approx(1)
        assert row['low_frequency_chroma_change_mean_255'] > 1
        assert row['low_frequency_luma_change_mean_255'] == pytest.approx(0, abs=1e-12)


def test_holes_are_eroded_to_keep_filter_inside_support():
    a = image()
    mask = np.ones(a.shape[:2], bool)
    mask[35:45, 40:55] = False
    r = measure(a, a, support=mask)
    assert r['supported_pixels'] == 70*86-20*25
    assert not mask[35:45, 40:55].any()


def test_insufficient_support_and_source_edges_are_distinct():
    a = image()
    assert measure(a, a, support=np.zeros(a.shape[:2], bool))['state'] == 'insufficient_support'
    r = measure(np.full_like(a, .5), np.full_like(a, .6))
    assert r['state'] == 'insufficient_source_edges'
    assert not r['all_scales_supported']
    assert all(x['edge_evidence'] is None for x in r['scales'].values())


@pytest.mark.parametrize('bad', [np.nan, -1., 1.01])
def test_invalid_pixel_outside_support_is_not_hidden(bad):
    a = image(); b = a.copy(); b[0, 0, 0] = bad
    mask = np.ones(a.shape[:2], bool); mask[0, 0] = False
    with pytest.raises(ValueError):
        measure(a, b, support=mask)


@pytest.mark.parametrize('a,b,mask', [
    (np.zeros((19, 30, 3)), np.zeros((19, 30, 3)), np.ones((19, 30), bool)),
    (np.zeros((30, 30, 3)), np.zeros((31, 30, 3)), np.ones((30, 30), bool)),
    (np.zeros((30, 30, 3), np.uint16), np.zeros((30, 30, 3)), np.ones((30, 30), bool)),
    (np.zeros((30, 30, 3)), np.zeros((30, 30, 3)), np.ones((30, 30))),
])
def test_invalid_crop_or_support(a, b, mask):
    with pytest.raises(ValueError):
        measure(a, b, support=mask)


@pytest.mark.parametrize('settings', [None, {}, {'edge_threshold':.005},
    {'edge_threshold':True,'min_edge_pixels':64}, {'edge_threshold':0.,'min_edge_pixels':64},
    {'edge_threshold':float('nan'),'min_edge_pixels':64},
    {'edge_threshold':1e-200,'min_edge_pixels':64},
    {'edge_threshold':.005,'min_edge_pixels':False}, {'edge_threshold':.005,'min_edge_pixels':64.},
    {'edge_threshold':.005,'min_edge_pixels':0},
    {'edge_threshold':.005,'min_edge_pixels':64,'approve':True},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        validate_structure_settings(settings)
