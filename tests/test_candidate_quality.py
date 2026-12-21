import numpy as np
import pytest
from rawglow.core.candidate_quality import (
    measure_candidate_change,
    rank_exposure_candidates,
    rank_region_variants,
    rank_robust_candidates,
)


def stability(candidates, **options):
    defaults = {'variants': {
        'left': {'regions': {'face': (0, 0, 2, 2)}, 'targets': {'face': .4}},
        'right': {'regions': {'face': (2, 0, 2, 2)}, 'targets': {'face': .4}}},
        'min_improvement': .01, 'min_margin': .005,
        'max_new_near_white_fraction': .01, 'max_new_near_saturated_fraction': .01}
    defaults.update(options)
    return rank_region_variants(np.full((4, 4, 3), .2), candidates, **defaults)


def robust(candidates, **options):
    variants = {name: {'regions': {'face': rect}, 'targets': {'face': .4}}
                for name, rect in [('left',(0,0,2,2)), ('right',(2,0,2,2))]}
    defaults = {'min_improvement': .01, 'max_regret': .005,
                'max_new_near_white_fraction': .01, 'max_new_near_saturated_fraction': .01}
    defaults.update(options)
    return rank_robust_candidates(np.full((4,4,3),.2),candidates,variants=variants,**defaults)


def test_robust_near_tie_does_not_revert_useful_change():
    a=np.full((4,4,3),.4)
    b=np.full_like(a,.399)
    result=robust([('a',a),('b',b)])
    assert result['selected']=='b'  # Near equal target benefit, less RGB change.
    assert not result['quality_approved']
    assert robust([('b',b),('a',a)])['selected']=='b'


def test_robust_needs_improvement_in_every_region_variant():
    a=np.full((4,4,3),.2);a[:,:2]=.4
    assert robust([('left_only',a)])['selected']=='baseline'


def test_robust_does_not_allow_highlight_loss_or_target_regression():
    a=np.full((4,4,3),.4);a[0,0,0]=1
    assert robust([('damaged',a),('too_bright',np.full_like(a,.8))])['selected']=='baseline'


def test_robust_rejects_small_gain_and_outside_near_best_set():
    assert robust([('tiny',np.full((4,4,3),.203))])['selected']=='baseline'
    r=robust([('best',np.full((4,4,3),.4)),('less',np.full((4,4,3),.3))])
    assert r['selected']=='best'
    assert any('outside_near_best_set' in v for v in r['candidates'][1]['reasons'])


@pytest.mark.parametrize('regret',[0,True,float('nan'),-1])
def test_robust_validates_regret(regret):
    with pytest.raises(ValueError):
        robust([],max_regret=regret)


def test_stability_accepts_clear_consistent_improvement():
    result = stability([('good', np.full((4, 4, 3), .4))])
    assert result['selected'] == 'good'
    assert not result['quality_approved']


def test_stability_rejects_region_dependent_winner():
    left = np.full((4, 4, 3), .2)
    left[:, :2] = .4
    result = stability([('left', left), ('right', left[:, ::-1])])
    assert result['selected'] == 'baseline'
    assert result['reasons'] == ['region_sensitive_selection']


def test_stability_rejects_negligible_improvement():
    result = stability([('tiny', np.full((4, 4, 3), .203))])
    assert result['selected'] == 'baseline'
    assert 'insufficient_improvement:left' in result['reasons']


def test_stability_rejects_near_tied_candidates():
    result = stability([('a', np.full((4, 4, 3), .4)),
                        ('b', np.full((4, 4, 3), .399))])
    assert result['selected'] == 'baseline'
    assert 'ambiguous_margin:left' in result['reasons']


@pytest.mark.parametrize('value', [0, -1, True, float('nan'), float('inf')])
def test_stability_thresholds_are_explicit_and_valid(value):
    with pytest.raises(ValueError):
        stability([], min_improvement=value)


def test_stability_requires_multiple_variants():
    with pytest.raises(ValueError):
        stability([], variants={})


def rank(source, candidates, **kwargs):
    options = {'regions': {'face': (0, 0, 2, 2)}, 'targets': {'face': .4},
               'max_new_near_white_fraction': .01, 'max_new_near_saturated_fraction': .01}
    options.update(kwargs)
    return rank_exposure_candidates(source, candidates, **options)


def test_rank_prefers_target_over_brightest():
    source = np.full((4, 4, 3), .2)
    r = rank(source, [('bright', np.full_like(source, .7)),
                      ('balanced', np.full_like(source, .4))])
    assert r['selected'] == 'balanced'
    assert r['manual_review_required'] and not r['quality_approved']
    assert r['candidates'][1]['reasons'] == ['region_target_regression:face']


def test_exact_noop_keeps_baseline_even_if_name_sorts_first():
    source = np.full((4, 4, 3), .2)
    assert rank(source, [('a', source.copy())])['selected'] == 'baseline'


def test_nonclipped_sky_change_is_rejected_but_local_candidate_survives():
    source = np.full((4, 4, 3), .2)
    source[2:] = [.2, .4, .7]
    local = source.copy()
    local[:2, :2] = .4
    global_lift = local.copy()
    global_lift[2:] += .1
    r = rank(source, [('global', global_lift), ('local', local)],
             preserve_regions={'sky': (0, 2, 4, 2)}, preserve_budgets={'sky': .03})
    assert r['selected'] == 'local'
    assert 'preserved_region_change:sky' in r['candidates'][1]['reasons']
    assert r['candidates'][1]['evidence']['counts']['new_near_white'] == 0


@pytest.mark.parametrize('regions,budgets', [({'sky': (0, 2, 4, 2)}, {}),
                                            ({}, {'sky': .1}),
                                            ({'face': (0, 2, 4, 2)}, {'face': .1}),
                                            ({'sky': (0, 2, 4, 2)}, {'sky': float('nan')})])
def test_invalid_preserved_region_policy(regions, budgets):
    with pytest.raises(ValueError):
        rank(np.zeros((4, 4, 3)), [], preserve_regions=regions, preserve_budgets=budgets)


def test_rank_rejects_background_washout_even_if_face_reaches_target():
    source = np.full((4, 4, 3), .2)
    candidate = np.full_like(source, .4)
    candidate[-1] = .99
    r = rank(source, [('washed', candidate)])
    assert r['selected'] == 'baseline'
    assert 'global_new_near_white_budget' in r['candidates'][1]['reasons']


def test_regional_damage_rejected_despite_large_global_budgets():
    source = np.full((4, 4, 3), .2)
    candidate = np.full_like(source, .4)
    candidate[0, 0, 0] = 1
    r = rank(source, [('local_loss', candidate)], max_new_near_saturated_fraction=1,
             max_new_near_white_fraction=1)
    assert r['selected'] == 'baseline'
    assert 'region_highlight_loss:face' in r['candidates'][1]['reasons']


def test_equal_target_error_prefers_less_total_change_independent_of_order():
    source = np.full((4, 4, 3), .2)
    local = source.copy()
    local[:2, :2] = .4
    global_lift = np.full_like(source, .4)
    candidates = [('global', global_lift), ('local', local)]
    assert rank(source, candidates)['selected'] == 'local'
    assert rank(source, reversed(candidates))['selected'] == 'local'


def test_one_face_improvement_cannot_hide_another_regression():
    source = np.full((4, 4, 3), .2)
    candidate = np.full_like(source, .4)
    candidate[2:, 2:] = .7
    r = rank(source, [('mixed', candidate)], regions={'a': (0, 0, 2, 2), 'b': (2, 2, 2, 2)},
             targets={'a': .4, 'b': .4})
    assert r['selected'] == 'baseline'
    assert 'region_target_regression:b' in r['candidates'][1]['reasons']


@pytest.mark.parametrize('names', [['baseline'], ['x','x'], ['']])
def test_invalid_candidate_names(names):
    a = np.full((4, 4, 3), .2)
    with pytest.raises(ValueError):
        rank(a, [(name, a) for name in names])


@pytest.mark.parametrize('kwargs', [{'regions': {}}, {'targets': {}},
                                     {'targets': {'face': np.nan}},
                                     {'max_new_near_white_fraction': -1},
                                     {'max_new_near_saturated_fraction': True}])
def test_rank_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        rank(np.zeros((4, 4, 3)), [], **kwargs)


def test_identity_and_nonmutation():
    a = np.arange(105, dtype=np.uint16).reshape(5, 7, 3)
    saved = a.copy()
    report = measure_candidate_change(a, a, tile_size=2)
    assert not any(report['counts'].values())
    assert report['mean_absolute_rgb_change'] == 0
    assert report['highlight_hotspots'] == []
    assert report['manual_review_required'] and not report['quality_approved']
    np.testing.assert_array_equal(a, saved)


def test_small_region_loss_is_not_diluted_by_background():
    a = np.full((100, 100, 3), .5)
    b = a.copy()
    b[20:22, 30:32] = 1
    r = measure_candidate_change(a, b, regions={'face': (30, 20, 2, 2),
                                               'background': (0, 0, 10, 10)})
    assert r['new_near_white_fraction'] == .0004
    face = r['regions']['face']
    assert face['xywh'] == [30, 20, 2, 2]
    assert face['evidence']['new_near_white_fraction'] == 1
    assert r['regions']['background']['evidence']['new_near_white_fraction'] == 0


def test_overlapping_regions_are_independent_not_added_to_total():
    a = np.zeros((4, 4, 3))
    b = np.ones_like(a)
    r = measure_candidate_change(a, b, regions={'one': (0, 0, 4, 4), 'two': (1, 1, 2, 2)})
    assert r['counts']['new_near_white'] == 16
    assert r['regions']['one']['evidence']['counts']['new_near_white'] == 16
    assert r['regions']['two']['evidence']['counts']['new_near_white'] == 4


@pytest.mark.parametrize('regions', [[], {'': (0, 0, 1, 1)}, {'face': (-1, 0, 1, 1)},
                                     {'face': (0, 0, 0, 1)}, {'face': (0, 0, 3, 1)},
                                     {'face': (0, 0, 1)}, {'face': (True, 0, 1, 1)},
                                     {'face': (0., 0, 1, 1)}])
def test_invalid_regions_fail_instead_of_silently_clipping(regions):
    with pytest.raises(ValueError):
        measure_candidate_change(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), regions=regions)


def test_new_damage_not_hidden_by_recovering_another_pixel():
    a = np.full((2, 2, 3), .5)
    a[0, 0] = 1
    b = a.copy()
    b[0, 0] = .5
    b[1, 1] = 1
    r = measure_candidate_change(a, b, tile_size=1)
    assert r['counts']['source_near_white'] == r['counts']['candidate_near_white'] == 1
    assert r['counts']['new_near_white'] == 1
    assert r['counts']['new_endpoint_channels'] == 3
    assert r['highlight_hotspots'][0]['x'] == r['highlight_hotspots'][0]['y'] == 1


def test_saturated_red_is_not_white():
    a = np.zeros((3, 3, 3), np.uint16)
    b = a.copy()
    b[2, 2, 0] = 65534
    r = measure_candidate_change(a, b)
    assert r['counts']['new_near_saturated_channels'] == 1
    assert r['counts']['new_near_saturated_pixels'] == 1
    assert r['counts']['new_endpoint_channels'] == 0
    assert r['counts']['new_near_white'] == 0


def test_encoding_equivalence_and_tile_invariant_counts():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 65536, (19, 23, 3), dtype=np.uint16)
    b = np.minimum(a.astype(np.uint32)+4000, 65535).astype(np.uint16)
    ref = measure_candidate_change(a, b, tile_size=128)
    for size in (1, 7, 32):
        r = measure_candidate_change(a/65535, b/65535, tile_size=size)
        assert r['counts'] == ref['counts']
        assert r['mean_luma_change'] == pytest.approx(ref['mean_luma_change'])
        assert len(r['highlight_hotspots']) <= 8


@pytest.mark.parametrize('value', [np.nan, np.inf, -.001, 1.001])
def test_invalid_value_in_last_tile_rejected(value):
    a = np.zeros((10, 10, 3))
    a[-1, -1, -1] = value
    with pytest.raises(ValueError):
        measure_candidate_change(np.zeros_like(a), a, tile_size=3)


@pytest.mark.parametrize('size', [0, -1, True, 1.5])
def test_invalid_tile_size(size):
    with pytest.raises(ValueError):
        measure_candidate_change(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), tile_size=size)


@pytest.mark.parametrize('shape,dtype', [((0, 2, 3), float), ((2, 2), float),
                                        ((2, 2, 4), float), ((2, 2, 3), np.uint8)])
def test_invalid_input(shape, dtype):
    with pytest.raises(ValueError):
        measure_candidate_change(np.zeros(shape, dtype), np.zeros(shape, dtype))
