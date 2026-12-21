"""True ICC float RGB conversion, never Pillow RGB/u8 or profile relabeling.

Public LCMS ABI: github.com/mm2/Little-CMS/blob/lcms2.17/include/lcms2.h
Unbounded results are returned, not clipped or interpreted as sensor WB.
"""

import ctypes as ct
import ctypes.util
import hashlib
import struct
from contextlib import ExitStack
from functools import lru_cache

import numpy as np

TYPE_RGB_FLT = (1 << 22) | (4 << 16) | (3 << 3) | 4


def srgb_profile_bytes():
    from PIL import ImageCms
    return validate_rgb_profile(ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())


def _python_lcms2():
    """python-lcms2's low-level module: Little CMS for hosts without an exported C ABI."""
    try:
        from lcms2 import _lcms2
    except ImportError:
        return None
    return _lcms2 if _lcms2.get_version() >= 2090 else None


def _library():
    """Installed LCMS, or Pillow's exported bundled ABI; no u8 fallback."""
    try:
        path = ctypes.util.find_library('lcms2')
        if path is None:
            from PIL import _imagingcms
            path = _imagingcms.__file__
        lib = ct.CDLL(path)
        signatures = {
            'cmsGetEncodedCMMversion': ([], ct.c_uint32),
            'cmsCreateContext': ([ct.c_void_p, ct.c_void_p], ct.c_void_p),
            'cmsDeleteContext': ([ct.c_void_p], None),
            'cmsOpenProfileFromMemTHR': ([ct.c_void_p, ct.c_void_p, ct.c_uint32], ct.c_void_p),
            'cmsCloseProfile': ([ct.c_void_p], ct.c_int),
            'cmsIsIntentSupported': ([ct.c_void_p, ct.c_uint32, ct.c_uint32], ct.c_int),
            'cmsCreateTransformTHR': ([ct.c_void_p, ct.c_void_p, ct.c_uint32,
                                       ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_uint32], ct.c_void_p),
            'cmsDeleteTransform': ([ct.c_void_p], None),
            'cmsDoTransform': ([ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint32], None),
        }
        for name, (args, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, result
        if lib.cmsGetEncodedCMMversion() < 2090:
            raise RuntimeError('Little CMS 2.9 or later required')
        return lib
    except (OSError, AttributeError, ImportError) as error:
        raise RuntimeError('Little CMS float32 ICC ABI unavailable; refusing u8 fallback') from error


def validate_rgb_profile(profile):
    """Bound size/class/tag offsets before passing bytes to a native parser."""
    if (not isinstance(profile, bytes) or not 132 <= len(profile) <= 4 * 1024 * 1024
            or int.from_bytes(profile[:4], 'big') != len(profile)
            or profile[36:40] != b'acsp' or profile[16:20] != b'RGB '
            or profile[12:16] not in (b'scnr', b'mntr', b'spac')
            or profile[20:24] not in (b'XYZ ', b'Lab ')):
        raise ValueError('valid RGB input/display/colour-space ICC required')
    count = int.from_bytes(profile[128:132], 'big')
    end = 132 + count * 12
    if not count or count > 4096 or end > len(profile):
        raise ValueError('invalid ICC tag table')
    tags, intervals = set(), []
    for position in range(132, end, 12):
        tag = profile[position:position + 4]
        offset = int.from_bytes(profile[position + 4:position + 8], 'big')
        size = int.from_bytes(profile[position + 8:position + 12], 'big')
        if tag in tags or offset < end or offset % 4 or size < 8 or offset + size > len(profile):
            raise ValueError('invalid ICC tag bounds/duplicate')
        tags.add(tag)
        intervals.append((offset, offset + size))
    previous = None
    for interval in sorted(intervals):
        if previous is not None and interval[0] < previous[1] and interval != previous:
            raise ValueError('partially overlapping ICC tags')
        previous = interval
    return profile


class _xyY(ct.Structure):
    _fields_ = [('x', ct.c_double), ('y', ct.c_double), ('Y', ct.c_double)]


class _Primaries(ct.Structure):
    _fields_ = [('red', _xyY), ('green', _xyY), ('blue', _xyY)]


@lru_cache(maxsize=1)
def _darktable_srgb_reference():
    """Rebuild the public Darktable 5.6.2 v2 RGB recipe, not its text label.

    colorspaces.h uses D65=(.31271,.32902), NOT LCMS sRGB's (.3127,.3290).
    colorspaces.c uses IEC primaries, LCMS curve type4 and profile version2.4.
    cmsSaveProfileToMem serializes the curve as the v2 table. Exact tag bytes
    establish the whole curve, not just endpoints/a fitted gamma/tolerance.
    The reference is not assigned to output pixels; actual source ICC stays.
    """
    module = _python_lcms2() if _ctypes_unavailable() else None
    if module is not None:
        handle = module.profile_create_rgb(
            (.31271, .32902, 1.), ((.64, .33, 1.), (.30, .60, 1.), (.15, .06, 1.)),
            [(4, (2.4, 1/1.055, .055/1.055, 1/12.92, .04045))] * 3)
        module.profile_set_header(handle, version=2.4)
        return validate_rgb_profile(module.profile_to_bytes(handle))
    lib = _library()
    signatures = {
        'cmsBuildParametricToneCurve': ([ct.c_void_p, ct.c_int, ct.POINTER(ct.c_double)], ct.c_void_p),
        'cmsFreeToneCurve': ([ct.c_void_p], None),
        'cmsCreateRGBProfileTHR': ([ct.c_void_p, ct.POINTER(_xyY), ct.POINTER(_Primaries),
                                     ct.POINTER(ct.c_void_p)], ct.c_void_p),
        'cmsSetProfileVersion': ([ct.c_void_p, ct.c_double], None),
        'cmsSaveProfileToMem': ([ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint32)], ct.c_int),
    }
    try:
        for name, (args, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, result
    except AttributeError as error:
        raise RuntimeError('Little CMS reference-profile ABI unavailable') from error
    with ExitStack() as stack:
        context = lib.cmsCreateContext(None, None)
        if not context:
            raise RuntimeError('Little CMS reference context creation failed')
        stack.callback(lib.cmsDeleteContext, context)
        parameters = (ct.c_double * 5)(2.4, 1/1.055, .055/1.055, 1/12.92, .04045)
        curve = lib.cmsBuildParametricToneCurve(context, 4, parameters)
        if not curve:
            raise RuntimeError('Little CMS sRGB reference curve creation failed')
        stack.callback(lib.cmsFreeToneCurve, curve)
        white = _xyY(.31271, .32902, 1.)
        primaries = _Primaries(_xyY(.64, .33, 1.), _xyY(.30, .60, 1.), _xyY(.15, .06, 1.))
        curves = (ct.c_void_p * 3)(curve, curve, curve)
        handle = lib.cmsCreateRGBProfileTHR(context, ct.byref(white), ct.byref(primaries), curves)
        if not handle:
            raise RuntimeError('Little CMS sRGB reference profile creation failed')
        stack.callback(lib.cmsCloseProfile, handle)
        lib.cmsSetProfileVersion(handle, 2.4)
        size = ct.c_uint32()
        if not lib.cmsSaveProfileToMem(handle, None, ct.byref(size)) or not 132 <= size.value <= 4*1024**2:
            raise RuntimeError('Little CMS sRGB reference size invalid')
        buffer = ct.create_string_buffer(size.value)
        if not lib.cmsSaveProfileToMem(handle, buffer, ct.byref(size)):
            raise RuntimeError('Little CMS sRGB reference serialization failed')
        return validate_rgb_profile(bytes(buffer[:size.value]))


def _profile_tags(profile):
    validate_rgb_profile(profile)
    tags = {}
    for index in range(int.from_bytes(profile[128:132], 'big')):
        name, offset, size = struct.unpack_from('>4sII', profile, 132+12*index)
        tags[name] = profile[offset:offset+size]
    return tags


def native_srgb_certificate(profile):
    """Exact supported producer encoding; never infer from description/gamma.

    Only full matrix/TRC/white/CAT bytes and semantic header fields equal to
    an explicitly generated reference qualify. Unknown tags, LUTs, black
    point offsets, altered curves/primaries/CICP/attributes cannot bypass CMM.
    Text/timestamps/IDs/embedded flag are not encoding. References need not
    be exactly equivalent to one another; output preserves the actual ICC.
    Returns None for valid, unsupported encoding, not for a parser/ABI error.
    """
    tags = _profile_tags(profile)
    colour = {b'rXYZ', b'gXYZ', b'bXYZ', b'rTRC', b'gTRC', b'bTRC', b'wtpt', b'chad'}
    text = {b'desc', b'cprt', b'dmnd', b'dmdd'}
    if (set(tags)-colour-text-{b'cicp', b'chrm'} or not colour <= set(tags)
            or profile[56:64] != bytes(8) or profile[100:128] != bytes(28)
            or int.from_bytes(profile[44:48], 'big') & ~1
            or int.from_bytes(profile[64:68], 'big') > 3):
        return None
    if b'cicp' in tags and tags[b'cicp'] != b'cicp'+bytes(4)+bytes((1, 13, 0, 1)):
        return None
    # All unknown encoding is still converted by LCMS or held by its range
    # gate. No allclose/one-ULP/image-tuned gamut tolerance is used here.
    for recipe, reference in (('lcms_builtin_srgb', srgb_profile_bytes()),
                               ('darktable_5_6_2_srgb_v2', _darktable_srgb_reference())):
        reference_tags = _profile_tags(reference)
        if (profile[8:24] == reference[8:24] and profile[68:80] == reference[68:80]
                and all(tags[name] == reference_tags.get(name) for name in colour)
                and (b'chrm' not in tags or tags[b'chrm'] == reference_tags.get(b'chrm'))):
            encoded = b''.join(name+tags[name] for name in sorted(colour))
            return {'schema_version': 1, 'recipe': recipe, 'match': 'exact_colour_tags_and_header',
                    'encoding_sha256': hashlib.sha256(encoded).hexdigest(),
                    'profile_sha256': hashlib.sha256(profile).hexdigest(),
                    'reference_colour_tags_sha256': hashlib.sha256(encoded).hexdigest(),
                    'description_used': False, 'pixel_conversion': False,
                    'actual_icc_preserved': True, 'canonical_relabel': False,
                    'model_quality_approved': False}
    return None


def convert_rgb_float(rgb, source_profile, destination_profile):
    """Relative-colorimetric float32 conversion with bounded strip memory.

    No black-point compensation, preoptimized CLUT, clipping or invented WB.
    Each conversion owns its LCMS context and handles, including on failure.
    """
    validate_rgb_profile(source_profile)
    validate_rgb_profile(destination_profile)
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise ValueError('nonempty float32 HxWx3 RGB required')
    module = _python_lcms2() if _ctypes_unavailable() else None
    if module is not None:
        return _convert_with_python_lcms2(module, rgb, source_profile, destination_profile)
    lib = _library()
    output = np.empty(rgb.shape, np.float32)
    with ExitStack() as stack:
        context = lib.cmsCreateContext(None, None)
        if not context:
            raise RuntimeError('Little CMS context creation failed')
        stack.callback(lib.cmsDeleteContext, context)
        buffers = [ct.create_string_buffer(p) for p in (source_profile, destination_profile)]
        profiles = []
        for buffer, profile, direction in zip(buffers, (source_profile, destination_profile), (0, 1)):
            handle = lib.cmsOpenProfileFromMemTHR(context, buffer, len(profile))
            if not handle:
                raise ValueError('Little CMS rejected RGB ICC')
            stack.callback(lib.cmsCloseProfile, handle)
            profiles.append(handle)
            if not lib.cmsIsIntentSupported(handle, 1, direction):
                raise ValueError('ICC does not support relative-colorimetric conversion')
        transform = lib.cmsCreateTransformTHR(context, profiles[0], TYPE_RGB_FLT,
            profiles[1], TYPE_RGB_FLT, 1, 0x0040 | 0x0100)
        if not transform:
            raise ValueError('Little CMS float RGB transform creation failed')
        stack.callback(lib.cmsDeleteTransform, transform)
        for top in range(0, rgb.shape[0], 64):
            strip = np.ascontiguousarray(rgb[top:top + 64])
            if not np.isfinite(strip).all():
                raise ValueError('non-finite ICC input')
            target = output[top:top + 64]
            pixels = strip.shape[0] * strip.shape[1]
            if pixels > 0xffffffff:
                raise ValueError('ICC strip exceeds ABI pixel count')
            lib.cmsDoTransform(transform, strip.ctypes.data, target.ctypes.data, pixels)
            if not np.isfinite(target).all():
                raise RuntimeError('non-finite ICC conversion result')
    return output, {'engine': 'Little CMS', 'encoded_version': lib.cmsGetEncodedCMMversion(),
                    'format': 'RGB float32', 'intent': 'relative_colorimetric',
                    'black_point_compensation': False, 'preoptimized_clut': False,
                    'u8_intermediate': False, 'clipped': False}


@lru_cache(maxsize=1)
def _ctypes_unavailable():
    """True when no exported Little CMS C ABI can be loaded (e.g. Windows wheels)."""
    try:
        _library()
    except RuntimeError:
        return True
    return False


def _convert_with_python_lcms2(module, rgb, source_profile, destination_profile):
    """Same relative-colorimetric float32 transform through python-lcms2's binding."""
    profiles = []
    for profile, direction in ((source_profile, 0), (destination_profile, 1)):
        try:
            handle = module.profile_open(profile)
        except ValueError as error:
            raise ValueError('Little CMS rejected RGB ICC') from error
        if not module.profile_is_intent_supported(handle, 1, direction):
            raise ValueError('ICC does not support relative-colorimetric conversion')
        profiles.append(handle)
    transform = module.transform_create(profiles[0], profiles[1], TYPE_RGB_FLT, TYPE_RGB_FLT,
                                        1, 0x0040 | 0x0100)
    output = np.empty(rgb.shape, np.float32)
    for top in range(0, rgb.shape[0], 64):
        strip = np.ascontiguousarray(rgb[top:top + 64])
        if not np.isfinite(strip).all():
            raise ValueError('non-finite ICC input')
        target = np.empty(strip.shape, np.float32)
        module.transform_apply(transform, strip, target)
        if not np.isfinite(target).all():
            raise RuntimeError('non-finite ICC conversion result')
        output[top:top + 64] = target
    return output, {'engine': 'Little CMS (python-lcms2)', 'encoded_version': module.get_version(),
                    'format': 'RGB float32', 'intent': 'relative_colorimetric',
                    'black_point_compensation': False, 'preoptimized_clut': False,
                    'u8_intermediate': False, 'clipped': False}
