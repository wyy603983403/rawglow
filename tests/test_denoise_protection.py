import numpy as np
import pytest
from rawglow.core.denoise_protection import protect_denoise_highlights


@pytest.mark.parametrize('dtype',[np.uint16,np.float32,np.float64])
def test_endpoints_identity_and_tile_equivalence(dtype):
    scale=65535 if dtype==np.uint16 else 1
    a=(np.random.default_rng(4).random((23,17,3))*scale).astype(dtype)
    b=np.zeros_like(a)
    before=a.copy()
    result=protect_denoise_highlights(a,b,start=.5,full=.8,tile_rows=3)
    peak=a.astype(np.float64).max(axis=-1)/scale
    assert np.array_equal(result[peak>=.8],a[peak>=.8])
    assert np.array_equal(result[peak<=.5],b[peak<=.5])
    assert np.array_equal(result,protect_denoise_highlights(a,b,start=.5,full=.8,tile_rows=19))
    assert np.array_equal(a,before)
    assert np.array_equal(a,protect_denoise_highlights(a,a,start=.5,full=.8))


def test_does_not_pretend_to_prevent_clipping_below_threshold():
    a=np.full((2,2,3),.5)
    b=np.ones_like(a)
    assert np.array_equal(protect_denoise_highlights(a,b,start=.9,full=.97),b)


def test_even_protected_candidate_pixels_must_be_valid():
    with pytest.raises(ValueError):
        protect_denoise_highlights(np.ones((2,2,3)),np.full((2,2,3),np.nan),start=.9,full=.97)


def test_transition_uses_one_smooth_weight_for_all_channels():
    source=np.array([[[.6,.2,.1],[.7,.3,.2],[.8,.4,.3]]])
    candidate=np.full_like(source,.1)
    original_candidate=candidate.copy()
    result=protect_denoise_highlights(source,candidate,start=.6,full=.8)
    np.testing.assert_allclose(result[0,1],(source[0,1]+candidate[0,1])/2)
    assert np.array_equal(result[0,0],candidate[0,0])
    assert np.array_equal(result[0,2],source[0,2])
    assert np.array_equal(candidate,original_candidate)
    assert np.all(result>=np.minimum(source,candidate))
    assert np.all(result<=np.maximum(source,candidate))


@pytest.mark.parametrize('start,full',[(.9,.9),(.97,.9),(-.1,.9),(.9,1.1),(True,.97)])
def test_invalid_thresholds(start,full):
    with pytest.raises(ValueError):
        protect_denoise_highlights(np.zeros((2,2,3)),np.zeros((2,2,3)),start=start,full=full)
