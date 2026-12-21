import numpy as np
import pytest
from rawglow.core.candidate_quality import measure_candidate_change, rank_exposure_candidates


def test_support_is_source_based_and_tile_independent():
    a=np.full((24,24,3),.2);a[:12]=.8
    b=a.copy();b[:12]=.75;b[12:]=.9
    first=measure_candidate_change(a,b,bright_luma_threshold=.6,tile_size=5)['source_bright_pixels']
    second=measure_candidate_change(a,b,bright_luma_threshold=.6,tile_size=24)['source_bright_pixels']
    assert first['pixel_count']==288
    assert first['mean_absolute_rgb_change']==pytest.approx(.05)
    assert first['mean_absolute_rgb_change']==pytest.approx(second['mean_absolute_rgb_change'])
    assert np.all(a[12:]==.2) and np.all(b[12:]==.9)


def test_bright_budget_rejects_otherwise_better_candidate():
    a=np.full((24,24,3),.2);a[:12]=.8
    global_lift=a+.04
    shadows=a.copy();shadows[12:]+=.035
    report=rank_exposure_candidates(a,[('global',global_lift),('shadows',shadows)],
        regions={'dark':[0,12,24,12]},targets={'dark':.24},
        max_new_near_white_fraction=0,max_new_near_saturated_fraction=0,
        bright_luma_threshold=.6,bright_change_budget=.005)
    assert report['selected']=='shadows'
    assert 'source_bright_pixel_change' in report['candidates'][1]['reasons']


def test_empty_bright_support_is_explicit():
    a=np.zeros((12,12,3))
    result=measure_candidate_change(a,a,bright_luma_threshold=.6)['source_bright_pixels']
    assert result['pixel_count']==0 and result['mean_absolute_rgb_change'] is None


@pytest.mark.parametrize('value',[True,-.1,1.1,float('nan')])
def test_invalid_bright_threshold(value):
    a=np.zeros((12,12,3))
    with pytest.raises(ValueError):
        measure_candidate_change(a,a,bright_luma_threshold=value)


def test_budget_cannot_be_silently_ignored():
    a=np.zeros((12,12,3))
    with pytest.raises(ValueError,match='together'):
        rank_exposure_candidates(a,[],regions={'dark':[0,0,12,12]},targets={'dark':.1},
            max_new_near_white_fraction=0,max_new_near_saturated_fraction=0,
            bright_change_budget=.005)
