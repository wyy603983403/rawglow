import numpy as np
import pytest
from rawglow.core import candidate_quality as quality


def policies():
    return {
        'a': {'regions': {'face': [2,3,12,14]}, 'targets': {'face': .4}},
        'b': {'regions': {'face': [3,3,12,14]}, 'targets': {'face': .41}},
        'c': {'regions': {'renamed': [2,3,12,14]}, 'targets': {'renamed': .42}},
    }


@pytest.mark.parametrize('dtype',[np.float32,np.uint16])
@pytest.mark.parametrize('strided',[False,True])
def test_shared_reports_equal_independent_full_measurements(dtype,strided):
    source=np.random.default_rng(21).uniform(.1,.8,(32,45,3))
    source[0,0]=.99
    source=(np.round(source*65535).astype(dtype) if dtype==np.uint16 else source.astype(dtype))
    if strided:
        source=source[:,::-1]
    normalized=source.astype(np.float64)/(65535 if dtype==np.uint16 else 1)
    candidates=[('safe',normalized.copy()),('clip',np.minimum(normalized*1.04,1))]
    candidates[0][1][3:18,2:18]*=1.02
    options={'max_new_near_white_fraction':0,'max_new_near_saturated_fraction':0,
             'bright_luma_threshold':.6,'bright_change_budget':.003,
             'preserve_regions':{'sky':[25,0,10,10]},'preserve_budgets':{'sky':.001}}
    expected={name:quality.rank_exposure_candidates(source,candidates,**policy,**options)
              for name,policy in policies().items()}
    result=quality.rank_region_variants(source,candidates,variants=policies(),
                                       min_improvement=.01,min_margin=.005,**options)
    assert result['variants']==expected
    first=result['variants']['a']['candidates'][0]['evidence']
    other=result['variants']['c']['candidates'][0]['evidence']
    first['counts']['new_near_white']=123
    assert other['counts']['new_near_white']==0


def test_full_frame_scanned_once_per_pair_and_cache_does_not_survive_calls(monkeypatch):
    source=np.full((32,45,3),.2)
    candidate=np.full_like(source,.4)
    original=quality.measure_candidate_change
    full=[]
    def counted(a,b,**kwargs):
        if np.asarray(a).shape==source.shape:
            full.append(1)
        return original(a,b,**kwargs)
    monkeypatch.setattr(quality,'measure_candidate_change',counted)
    options={'variants':policies(),'min_improvement':.01,'min_margin':.005,
             'max_new_near_white_fraction':0,'max_new_near_saturated_fraction':0}
    quality.rank_region_variants(source,[('c',candidate)],**options)
    assert len(full)==2
    candidate[-1,-1]=np.nan  # Invalid pixel outside every measurement ROI.
    with pytest.raises(ValueError,match='finite'):
        quality.rank_region_variants(source,[('c',candidate)],**options)


def test_later_variant_invalid_rectangle_is_not_hidden_by_cache():
    variants=policies()
    variants['b']['regions']['face']=[44,0,12,14]
    source=np.full((32,45,3),.2)
    with pytest.raises(ValueError,match='fit completely'):
        quality.rank_region_variants(source,[('c',source)],variants=variants,
            min_improvement=.01,min_margin=.005,
            max_new_near_white_fraction=0,max_new_near_saturated_fraction=0)
