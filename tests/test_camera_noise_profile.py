import copy
import struct

import pytest
from rawglow.core.camera_noise_profile import denoiseprofile_v12_parameters, exact_camera_noise_profile


def catalog():
    return {'version':0, 'noiseprofiles':[{'maker':'Sony', 'models':[
        {'model':'ILCE-7M2', 'profiles':[{'name':'test ISO400', 'iso':400,
                                      'a':[.01,.02,.03], 'b':[0.,.001,.002]}]}]}]}


def test_exact_match_normalizes_case_without_aliasing_or_mutation():
    data = catalog()
    before = copy.deepcopy(data)
    result = exact_camera_noise_profile(data,maker=' SONY ',model='ilce-7m2',iso=400.)
    assert result['state']=='matched' and not result['quality_approved']
    result['profile']['a'][0]=99
    assert data==before


@pytest.mark.parametrize('maker,model,iso,reason',[
    ('Sony','ILCE-7M2',399.9,'exact_iso_profile_unavailable'),
    ('Sony','ILCE-7M2',500,'exact_iso_profile_unavailable'),
    ('Sony','ILCE-7M2',100000,'exact_iso_profile_unavailable'),
    ('Sony','ILCE-7M3',400,'camera_profile_unavailable'),
    ('Canon','ILCE-7M2',400,'camera_profile_unavailable')])
def test_no_fuzzy_match_rounding_or_fallback(maker,model,iso,reason):
    result=exact_camera_noise_profile(catalog(),maker=maker,model=model,iso=iso)
    assert result['reason']==reason and result['profile'] is None


def test_duplicate_exact_profiles_are_ambiguous():
    data=catalog()
    profiles=data['noiseprofiles'][0]['models'][0]['profiles']
    profiles.append(copy.deepcopy(profiles[0]))
    result=exact_camera_noise_profile(data,maker='Sony',model='ILCE-7M2',iso=400)
    assert result['reason']=='ambiguous_exact_profile'


def test_duplicate_camera_is_ambiguous_even_with_only_one_exact_iso():
    data=catalog()
    models=data['noiseprofiles'][0]['models']
    other=copy.deepcopy(models[0])
    other['profiles'][0]['iso']=800
    models.append(other)
    result=exact_camera_noise_profile(data,maker='Sony',model='ILCE-7M2',iso=400)
    assert result['reason']=='ambiguous_camera_profiles'
    assert result['profile'] is None


@pytest.mark.parametrize('iso',[True,0,-1,float('nan'),float('inf'),'400'])
def test_invalid_iso(iso):
    with pytest.raises(ValueError):
        exact_camera_noise_profile(catalog(),maker='Sony',model='ILCE-7M2',iso=iso)


@pytest.mark.parametrize('key,values',[('a',[0,1,1]),('a',[-1,1,1]),
    ('b',[float('nan'),0,0]),('b',[True,0,0]),('a',[1,2])])
def test_reject_invalid_coefficients(key,values):
    data=catalog()
    data['noiseprofiles'][0]['models'][0]['profiles'][0][key]=values
    with pytest.raises(ValueError):
        exact_camera_noise_profile(data,maker='Sony',model='ILCE-7M2',iso=400)


def test_wavelet_parameters_have_pinned_layout_and_independent_controls():
    match=exact_camera_noise_profile(catalog(),maker='Sony',model='ILCE-7M2',iso=400)
    before=copy.deepcopy(match)
    blob=denoiseprofile_v12_parameters(match,strength=.6,luminance=.15,chroma=.5)
    assert len(blob)==416 and match==before
    values=struct.unpack('<14fi84f5i',blob)
    assert values[2]==pytest.approx(.6)
    assert values[8:14]==pytest.approx([.01,.02,.03,0,.001,.002])
    assert values[14]==1
    assert values[57+28:57+35]==pytest.approx([.15]*7)
    assert values[57+35:57+42]==pytest.approx([.5]*7)
    assert values[-5:]==(1,1,1,1,0)


@pytest.mark.parametrize('field,value',[('strength',0),('strength',True),
    ('strength',float('inf')),('luminance',-.1),('chroma',1.1)])
def test_invalid_wavelet_controls(field,value):
    match=exact_camera_noise_profile(catalog(),maker='Sony',model='ILCE-7M2',iso=400)
    controls={'strength':.6,'luminance':.15,'chroma':.5,field:value}
    with pytest.raises(ValueError):
        denoiseprofile_v12_parameters(match,**controls)


def test_wavelet_rejects_unmatched_or_mutated_iso():
    for iso in (401,400):
        match=exact_camera_noise_profile(catalog(),maker='Sony',model='ILCE-7M2',iso=iso)
        if match['profile']:
            match['profile']['iso']=500
        with pytest.raises(ValueError):
            denoiseprofile_v12_parameters(match,strength=.6,luminance=.15,chroma=.5)


@pytest.mark.parametrize('value',[1e100,1e-100])
def test_coefficients_must_survive_float32_conversion(value):
    match=exact_camera_noise_profile(catalog(),maker='Sony',model='ILCE-7M2',iso=400)
    match['profile']['a'][0]=value
    with pytest.raises(ValueError):
        denoiseprofile_v12_parameters(match,strength=.6,luminance=.15,chroma=.5)
