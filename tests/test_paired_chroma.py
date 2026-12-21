import numpy as np
import pytest
from rawglow.core.paired_chroma import measure_paired_chroma


def test_identity_and_no_input_mutation():
    source=np.random.default_rng(5).uniform(.1,.8,(40,40,3)).astype(np.float32)
    mask=np.ones((40,40),bool)
    original=source.copy()
    report=measure_paired_chroma(source,source,support=mask)
    assert report['source']==report['candidate']
    assert report['supported_pixels']==36*36
    assert report['paired_mean_absolute_rgb_change']==0
    assert mask.all() and np.array_equal(source,original)
    assert not report['automatic_apply']


def test_candidate_cannot_change_support_or_obtain_approval_by_blurring():
    source=np.random.default_rng(9).uniform(.5,.8,(40,40,3))
    candidate=np.full_like(source,.65)
    report=measure_paired_chroma(source,candidate,support=np.ones((40,40),bool))
    assert report['supported_pixels']==1296
    assert report['source']['chroma_residual_median_255']>0
    assert report['candidate']['chroma_residual_median_255']==pytest.approx(0,abs=1e-12)
    assert not report['quality_approved']


def test_sparse_support_abstains():
    source=np.zeros((40,40,3))
    report=measure_paired_chroma(source,source,support=np.zeros((40,40),bool))
    assert report['state']=='insufficient_support' and report['source'] is None


@pytest.mark.parametrize('bad',[np.zeros((40,40)),np.ones((30,30),bool)])
def test_invalid_support(bad):
    with pytest.raises(ValueError):
        measure_paired_chroma(np.zeros((40,40,3)),np.zeros((40,40,3)),support=bad)


def test_invalid_candidate_outside_support_still_fails():
    a=np.zeros((40,40,3));b=a.copy();b[0,0]=np.nan
    with pytest.raises(ValueError):
        measure_paired_chroma(a,b,support=np.ones((40,40),bool))
