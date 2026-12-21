"""Exact camera/ISO noise-profile evidence, not a denoising strength policy."""
import math
import struct
from numbers import Real


def exact_camera_noise_profile(catalog, *, maker, model, iso):
    """Read an installed Darktable noiseprofiles.json-shaped catalog.

    Only case/outer whitespace normalization is allowed; no fuzzy camera
    matching, ISO rounding, extrapolation or silent generic fallback. This
    helper does not implement Darktable's interpolation or metadata aliases.
    The caller must establish camera metadata and effective ISO independently.
    """
    if any(not isinstance(v, str) or not v.strip() for v in (maker, model)):
        raise ValueError('nonempty maker and model required')
    if isinstance(iso, bool) or not isinstance(iso, Real) or not math.isfinite(iso) or iso <= 0:
        raise ValueError('positive finite ISO required')
    if (not isinstance(catalog, dict) or type(catalog.get('version')) is not int
            or catalog['version'] != 0 or not isinstance(catalog.get('noiseprofiles'), list)):
        raise ValueError('supported version-0 noise catalog required')
    result = {'state': 'needs_review', 'profile': None,
              'requested': {'maker': maker, 'model': model, 'iso': float(iso)},
              'manual_review_required': True, 'quality_approved': False}
    matches = []
    camera_count = 0
    for manufacturer in catalog['noiseprofiles']:
        if not isinstance(manufacturer, dict) or not isinstance(manufacturer.get('maker'), str):
            raise TypeError('malformed catalog manufacturer')
        if manufacturer['maker'].strip().casefold() != maker.strip().casefold():
            continue
        if not isinstance(manufacturer.get('models'), list):
            raise TypeError('malformed catalog models')
        for camera in manufacturer['models']:
            if not isinstance(camera, dict) or not isinstance(camera.get('model'), str):
                raise TypeError('malformed catalog camera')
            if camera['model'].strip().casefold() != model.strip().casefold():
                continue
            camera_count += 1
            if not isinstance(camera.get('profiles'), list):
                raise TypeError('malformed camera profiles')
            for profile in camera['profiles']:
                if not isinstance(profile, dict):
                    raise TypeError('malformed noise profile')
                value = profile.get('iso')
                if (isinstance(value, bool) or not isinstance(value, Real)
                        or not math.isfinite(value) or value <= 0):
                    raise ValueError('invalid catalog ISO')
                if value == iso:
                    matches.append(profile)
    if camera_count > 1:
        return {**result, 'reason': 'ambiguous_camera_profiles'}
    if len(matches) != 1:
        reason = ('ambiguous_exact_profile' if matches else
                  'exact_iso_profile_unavailable' if camera_count else 'camera_profile_unavailable')
        return {**result, 'reason': reason}
    profile = matches[0]
    if not isinstance(profile.get('name'), str) or not profile['name'].strip():
        raise ValueError('profile name required')
    coefficients = {}
    for key in ('a', 'b'):
        values = profile.get(key)
        if (not isinstance(values, list) or len(values) != 3
                or any(isinstance(v, bool) or not isinstance(v, Real)
                       or not math.isfinite(v) or v < 0 or (key == 'a' and v == 0)
                       for v in values)):
            raise ValueError('three finite physical noise coefficients required')
        coefficients[key] = [float(v) for v in values]
    return {**result, 'state': 'matched', 'reason': 'exact_camera_and_iso',
            'profile': {'name': profile['name'], 'iso': float(iso), **coefficients}}


def denoiseprofile_v12_parameters(match, *, strength, luminance, chroma):
    """Serialize pinned Darktable 5.6.2 wavelet research parameters (416 bytes).

    Source: release-5.6.2/src/iop/denoiseprofile.c, module12/init_presets.
    Does not edit a database or choose a policy. Callers must verify executable
    version, module ordering, blend parameters and exported history separately.
    Explicit coefficients avoid generic fallback; highlight ISO compensation
    is disabled, so callers must establish effective ISO before matching.
    """
    for value, low, high in ((strength,.001,1000), (luminance,0,1), (chroma,0,1)):
        if (isinstance(value,bool) or not isinstance(value,Real)
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError('finite explicit wavelet controls required')
    if not isinstance(match,dict) or match.get('state')!='matched':
        raise ValueError('an exact matched camera profile is required')
    profile = match.get('profile')
    requested = match.get('requested')
    if not isinstance(profile,dict) or not isinstance(requested,dict):
        raise TypeError('profile and requested metadata required')
    # Revalidate mutable caller data rather than trusting a prior result flag.
    verified = exact_camera_noise_profile(
        {'version':0,'noiseprofiles':[{'maker':requested.get('maker'), 'models':[
            {'model':requested.get('model'), 'profiles':[profile]}]}]},
        maker=requested.get('maker'),model=requested.get('model'),iso=requested.get('iso'))
    if verified['state']!='matched':
        raise ValueError('profile ISO no longer matches requested ISO')
    profile = verified['profile']
    x = [band/6 for _ in range(6) for band in range(7)]
    y = [luminance if channel==4 else chroma if channel==5 else .5
         for channel in range(6) for _ in range(7)]
    try:
        blob = struct.pack('<14fi84f5i',
                           1.,7.,strength,0.,0.,0.,.1,1., *profile['a'],*profile['b'],
                           1,*x,*y,1,1,1,1,0)
    except OverflowError as error:
        raise ValueError('coefficients exceed float32 representation') from error
    floats = struct.unpack('<14f',blob[:56])
    if not all(math.isfinite(v) for v in floats) or min(floats[8:11]) <= 0:
        raise ValueError('coefficients exceed finite float32 representation')
    return blob
