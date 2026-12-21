import pytest
from rawglow.noise_profile import inspect_noise_profile


def database():
    return {'version': 0, 'noiseprofiles': [{'maker': 'Sony', 'models': [
        {'model': 'ILCE-7M2', 'profiles': [{'iso': 400, 'a': [1, 2, 3], 'b': [0, 0, 0]}]}]}]}


def test_exact_match_does_not_authorize_denoise():
    result = inspect_noise_profile(database(), make=' SONY ', model='ILCE-7M2', iso=400)
    assert result['status'] == 'exact_profile_available'
    assert not result['automatic_apply'] and not result['runtime_activation_verified']


def test_missing_iso_and_different_camera_do_not_fall_back():
    assert inspect_noise_profile(database(), make='Sony', model='ILCE-7M2', iso=401)['status'] == 'iso_not_exact'
    assert inspect_noise_profile(database(), make='Sony', model='ILCE-7M3', iso=400)['status'] == 'camera_not_found'


@pytest.mark.parametrize('iso', [True, 0, -1, float('nan'), '400'])
def test_invalid_iso_rejected(iso):
    with pytest.raises(ValueError):
        inspect_noise_profile(database(), make='Sony', model='ILCE-7M2', iso=iso)


def test_duplicate_profile_is_not_silently_selected():
    data = database()
    profiles = data['noiseprofiles'][0]['models'][0]['profiles']
    profiles.append(profiles[0].copy())
    with pytest.raises(ValueError, match='duplicate'):
        inspect_noise_profile(data, make='Sony', model='ILCE-7M2', iso=400)


@pytest.mark.parametrize('version', [False, 0.0, 1, '0', None])
def test_unknown_schema_rejected(version):
    data = database()
    data['version'] = version
    with pytest.raises(ValueError, match='schema'):
        inspect_noise_profile(data, make='Sony', model='ILCE-7M2', iso=400)


@pytest.mark.parametrize('coefficients', [None, '123', [1, 2], [True, 2, 3], [1, float('nan'), 3]])
def test_invalid_coefficients_rejected(coefficients):
    data = database()
    data['noiseprofiles'][0]['models'][0]['profiles'][0]['a'] = coefficients
    with pytest.raises(ValueError, match='coefficients'):
        inspect_noise_profile(data, make='Sony', model='ILCE-7M2', iso=400)


def test_ambiguous_camera_rejected():
    data = database()
    models = data['noiseprofiles'][0]['models']
    models.append(models[0].copy())
    with pytest.raises(ValueError, match='ambiguous'):
        inspect_noise_profile(data, make='Sony', model='ILCE-7M2', iso=400)
