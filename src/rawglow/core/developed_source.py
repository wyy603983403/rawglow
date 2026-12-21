"""Original RAW identity and actual developed colour for pipeline entrypoints."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from rawglow.core.float_color import (
    convert_rgb_float,
    native_srgb_certificate,
    srgb_profile_bytes,
    validate_rgb_profile,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def _tiff_description(path):
    with tifffile.TiffFile(path) as image:
        if len(image.pages) != 1:
            raise ValueError('single-page developed RGB TIFF required')
        page = image.pages[0]
        if (page.dtype != np.dtype('uint16') or len(page.shape) != 3 or page.shape[2] != 3
                or page.photometric != 2 or page.planarconfig != 1
                or any(size <= 0 for size in page.shape)):
            raise ValueError('developed source must be contiguous uint16 RGB, without alpha')
        tag = page.tags.get(34675)
        if tag is None:
            raise ValueError('developed source is missing actual ICC; refusing to guess sRGB')
        profile = validate_rgb_profile(bytes(tag.value))
        return tuple(page.shape), profile


def read_capture_metadata(path, fallback):
    """Read original TIFF-based RAW EXIF without optional exifread/rawpy.

    Only container metadata is accessed, not RAW pixels or its embedded JPEG.
    Other containers retain the existing reader. Missing values stay unknown;
    contradictory ISO fields cannot authorize a noise/profile decision.
    """
    try:
        image = tifffile.TiffFile(path)
    except tifffile.TiffFileError:
        return fallback(str(path))
    with image:
        tags = image.pages[0].tags
        exif_tag = tags.get(34665)
        exif = exif_tag.value if exif_tag is not None else {}
        if not isinstance(exif, dict):
            raise TypeError('invalid original EXIF IFD')

        def tag_value(number):
            tag = tags.get(number)
            return tag.value if tag is not None else None

        def rational(name):
            value = exif.get(name)
            if value is None:
                return None
            if (not isinstance(value, (tuple, list)) or len(value) != 2
                    or any(type(v) is not int or v <= 0 for v in value)):
                raise ValueError('invalid original EXIF rational: ' + name)
            return value[0] / value[1]

        iso = exif.get('ISOSpeedRatings')
        make = tag_value(271)
        if iso is None and isinstance(make, str) and make.strip().lower().startswith('panasonic'):
            # RW2 keeps ISO in Panasonic's own IFD0 tag 0x0017, not in the EXIF IFD.
            iso = tag_value(23)
        effective_iso = exif.get('RecommendedExposureIndex')
        if iso is not None and effective_iso is not None and iso != effective_iso:
            raise ValueError('ambiguous original ISO; requires explicit sensitivity interpretation')
        direct = {'make': make, 'model': tag_value(272),
                  'iso': iso, 'lens': exif.get('LensModel'),
                  'focal_mm': rational('FocalLength'), 'aperture': rational('FNumber'),
                  'exposure_s': rational('ExposureTime'),
                  'datetime_original': exif.get('DateTimeOriginal'),
                  'metadata_source': 'original_TIFF_EXIF'}
        if not any(direct.get(k) is not None for k in ('make', 'model', 'iso')):
            return fallback(str(path))
        return direct


@dataclass(frozen=True)
class DevelopedSourceContext:
    """Bound capture evidence, not approval to change WB/lens or adopt output.

    Rendered RGB is not an undeveloped sensor frame. Unknown optics/WB
    histories never authorize a second automatic warp or gray-world WB.
    """

    original: Path
    developed: Path
    original_sha256: str
    developed_sha256: str
    metadata_json: str
    shape: tuple
    input_icc: bytes
    working_icc: bytes
    encoding_certificate_json: str

    @property
    def metadata(self):
        return json.loads(self.metadata_json)

    @property
    def encoding_certificate(self):
        return json.loads(self.encoding_certificate_json)

    @property
    def icc_policy(self):
        return ('verified_native_srgb_encoding_float32' if self.encoding_certificate is not None
                else 'actual_icc_to_srgb_float32')

    def verify(self, processing_path):
        if Path(processing_path).resolve(strict=True) != self.developed:
            raise ValueError('source context does not match processing input')
        for path, expected in ((self.original, self.original_sha256), (self.developed, self.developed_sha256)):
            if file_sha256(path) != expected:
                raise ValueError('source context file changed: ' + path.name)

    def audit(self):
        return {'schema_version': 1, 'original': str(self.original),
                'original_sha256': self.original_sha256, 'developed': str(self.developed),
                'developed_sha256': self.developed_sha256, 'capture_metadata': self.metadata,
                'metadata_source': 'original_capture', 'native_dimensions': [self.shape[1], self.shape[0]],
                'input_bit_depth': 16, 'input_icc_sha256': hashlib.sha256(self.input_icc).hexdigest(),
                'working_icc_sha256': hashlib.sha256(self.working_icc).hexdigest(),
                'working_space': ('native_sRGB_encoding_float32' if self.encoding_certificate is not None
                                  else 'encoded_sRGB_float32'),
                'icc_policy': self.icc_policy, 'encoding_certificate': self.encoding_certificate,
                'raw_stage': 'already_rendered',
                'white_balance_history': 'not_verified', 'optics_history': 'not_verified',
                'automatic_secondary_wb': False, 'automatic_secondary_optics': False,
                'automatic_apply': False, 'quality_approved': False}

    def decode(self, processing_path):
        self.verify(processing_path)
        shape, profile = _tiff_description(self.developed)
        if shape != self.shape or profile != self.input_icc:
            raise ValueError('source context TIFF description changed')
        with tifffile.TiffFile(self.developed) as image:
            pixels = image.pages[0].asarray()
        rgb = pixels.astype(np.float32)
        del pixels
        rgb /= 65535.
        certificate = self.encoding_certificate
        if certificate is not None:
            # Exact producer encoding has already been proved. Retain pixels
            # AND original ICC rather than converting/relabeling to another
            # D65/matrix/curve implementation. This is not a gamut exemption.
            if self.working_icc != self.input_icc:
                raise ValueError('native encoding must preserve actual source ICC')
            if native_srgb_certificate(profile) != certificate:
                raise ValueError('native encoding certificate does not match actual ICC')
            converted = rgb
            audit = {'engine': 'verified_native_encoding', 'format': 'RGB float32',
                     'pixel_conversion': False, 'encoding_certificate': certificate,
                     'u8_intermediate': False, 'clipped': False}
        else:
            # A public/frozen dataclass is not proof that its working profile
            # was bound by this module. Never convert an unknown source to an
            # arbitrary bounded RGB profile and call it the sRGB model lane.
            target_certificate = native_srgb_certificate(self.working_icc)
            if (target_certificate is None
                    or target_certificate['recipe'] != 'lcms_builtin_srgb'):
                raise ValueError('unrecognized output encoding for canonical sRGB model lane')
            converted, audit = convert_rgb_float(rgb, self.input_icc, self.working_icc)
            del rgb
        # Current model/grade lane assumes bounded encoded sRGB. Preserve a
        # wide-gamut master rather than silently clip it to fit that lane.
        tolerance = 1. / 65535.
        minimum, maximum = float(converted.min()), float(converted.max())
        audit.update(minimum=minimum, maximum=maximum,
                     source_profile_sha256=hashlib.sha256(self.input_icc).hexdigest(),
                     destination_profile_sha256=hashlib.sha256(self.working_icc).hexdigest())
        if minimum < -tolerance or maximum > 1. + tolerance:
            raise ValueError('ICC conversion exceeds bounded sRGB model gamut; preserve master for wide-gamut review')
        audit['roundoff_bounded'] = bool(minimum < 0 or maximum > 1)
        if audit['roundoff_bounded']:
            np.clip(converted, 0, 1, out=converted)
        self.verify(processing_path)
        return converted, audit


def bind_developed_source(original, developed, *, metadata_reader, expected_original_sha256=None):
    """Bind files before reading original EXIF; reject changing inputs."""
    original, developed = Path(original).resolve(strict=True), Path(developed).resolve(strict=True)
    if not original.is_file() or not developed.is_file() or original.samefile(developed):
        raise ValueError('distinct original and developed source files required')
    before = file_sha256(original), file_sha256(developed)
    if expected_original_sha256 is not None and before[0] != expected_original_sha256:
        raise ValueError('original capture changed during external development')
    metadata = read_capture_metadata(original, metadata_reader)
    if not isinstance(metadata, dict):
        raise TypeError('original metadata reader must return a dictionary')
    # Missing EXIF remains missing: no invented camera/ISO/focal defaults.
    for key in ('iso', 'focal_mm', 'aperture', 'exposure_s'):
        value = metadata.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value <= 0):
            raise ValueError('invalid original capture metadata: ' + key)
    for key in ('make', 'model', 'lens'):
        if metadata.get(key) is not None and not isinstance(metadata[key], str):
            raise ValueError('invalid original capture metadata: ' + key)
    encoded_metadata = json.dumps(metadata, sort_keys=True, allow_nan=False)
    shape, profile = _tiff_description(developed)
    working_icc = srgb_profile_bytes()
    certificate = native_srgb_certificate(profile)
    if certificate is not None:
        working_icc = profile
    context = DevelopedSourceContext(original, developed, *before, encoded_metadata,
                                     shape, profile, working_icc, json.dumps(certificate, sort_keys=True))
    context.verify(developed)
    return context
