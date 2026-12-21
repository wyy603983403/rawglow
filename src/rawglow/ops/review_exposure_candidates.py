"""Review pre-rendered, aligned 16-bit TIFF exposure candidates; never deliver images."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import ImageCms

from rawglow.core.candidate_quality import rank_exposure_candidates, rank_robust_candidates
from rawglow.core.paired_chroma import measure_paired_chroma
from rawglow.core.paired_structure import measure_paired_structure, validate_structure_settings


def _load_tiff_with_profile(path):
    # Hash and decode the same bytes, avoiding a second read of changing input.
    blob = path.read_bytes()
    with tifffile.TiffFile(io.BytesIO(blob)) as tiff:
        if len(tiff.pages) != 1:
            raise ValueError('expected a single-page TIFF')
        page = tiff.pages[0]
        orientation = page.tags.get('Orientation')
        if orientation is not None and orientation.value != 1:
            raise ValueError('TIFF must already have normalized orientation')
        if page.photometric != tifffile.PHOTOMETRIC.RGB:
            raise ValueError('expected RGB TIFF')
        tag = page.tags.get(34675)
        if tag is None:
            raise ValueError('embedded ICC profile required')
        profile = bytes(tag.value)
        if len(profile) < 128 or profile[16:20] != b'RGB ':
            raise ValueError('expected an RGB ICC profile')
        ImageCms.ImageCmsProfile(io.BytesIO(profile))  # Validate with LittleCMS.
        image = page.asarray()
        if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('expected 16-bit three-channel RGB TIFF')
    # Date/time fields differ across otherwise identical Darktable exports.
    evidence = {'sha256': hashlib.sha256(blob).hexdigest(),
                'icc_sha256': hashlib.sha256(profile).hexdigest(),
                'shape': list(image.shape), 'dtype': str(image.dtype)}
    return image, profile, evidence


def _load_tiff(path):
    image, profile, evidence = _load_tiff_with_profile(path)
    return image, profile[:24]+profile[36:], evidence


def review_manifest(manifest_path, report_path):
    """Paths in the JSON manifest resolve relative to that file, not process cwd.

    The manifest must explicitly attest geometric alignment; matching dimensions
    alone cannot establish correspondence. Evidence hashes bind results to files.
    Existing reports and inputs are never overwritten; no RAW/settings changes.
    """
    manifest_path = Path(manifest_path).resolve(strict=True)
    report_path = Path(report_path)
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError('report already exists')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1 or manifest.get('aligned') is not True:
        raise ValueError('schema1 and explicit aligned=true required')
    selection = manifest.get('selection_policy', 'single-region-policy')
    if selection not in ('single-region-policy', 'robust-near-best'):
        raise ValueError('unknown selection_policy')
    if selection == 'robust-near-best':
        if 'regions' in manifest or 'targets' in manifest:
            raise ValueError('robust policy requires variants instead of top-level regions/targets')
        if not all(k in manifest for k in ('variants', 'min_improvement', 'max_regret')):
            raise ValueError('robust policy requires variants and explicit thresholds')
    elif any(k in manifest for k in ('variants', 'min_improvement', 'max_regret')):
        raise ValueError('variant settings require explicit robust-near-best policy')
    entries = manifest['candidates']
    if not isinstance(entries, list) or not entries:
        raise ValueError('at least one rendered candidate is required')

    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('TIFF path must be a nonempty string')
        path = (manifest_path.parent/value).resolve(strict=True)
        if path.suffix.lower() not in ('.tif', '.tiff') or not path.is_file():
            raise ValueError('candidate inputs must be TIFF files')
        return path

    source_path = resolve(manifest['source'])
    paths = [(entry['name'], resolve(entry['path'])) for entry in entries]
    source, profile, source_evidence = _load_tiff(source_path)
    files = {'baseline': source_evidence}
    diagnostic_regions = manifest.get('diagnostic_regions', {})
    if not isinstance(diagnostic_regions, dict):
        raise TypeError('diagnostic_regions must map names to native xywh rectangles')
    for name, rect in diagnostic_regions.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(rect, list)
                or len(rect) != 4 or any(type(v) is not int for v in rect)):
            raise ValueError('diagnostic regions require names and integer xywh')
        x, y, w, h = rect
        if (x < 0 or y < 0 or not 20 <= w <= 1024 or not 20 <= h <= 1024
                or x+w > source.shape[1] or y+h > source.shape[0]):
            raise ValueError('diagnostic regions must be in bounds with dimensions 20..1024')

    structure_settings = None
    if 'structure_diagnostics' in manifest:
        structure_settings = validate_structure_settings(manifest['structure_diagnostics'])
        if not diagnostic_regions:
            raise ValueError('structure diagnostics require native diagnostic_regions')

    def diagnostics(image):
        if image.shape != source.shape:
            raise ValueError('diagnostic inputs must have matching dimensions')
        return {name: measure_paired_chroma(
            source[y:y+h, x:x+w].astype(np.float32)/65535,
            image[y:y+h, x:x+w].astype(np.float32)/65535,
            support=np.ones((h, w), dtype=bool))
            for name, (x, y, w, h) in diagnostic_regions.items()}

    paired = {'baseline': diagnostics(source)} if diagnostic_regions else {}

    def structure(image):
        if image.shape != source.shape:
            raise ValueError('diagnostic inputs must have matching dimensions')
        return {name: measure_paired_structure(
            source[y:y+h, x:x+w].astype(np.float32)/65535,
            image[y:y+h, x:x+w].astype(np.float32)/65535,
            support=np.ones((h, w), dtype=bool), **structure_settings)
            for name, (x, y, w, h) in diagnostic_regions.items()}

    paired_structure = {'baseline': structure(source)} if structure_settings is not None else {}

    def candidates():
        for name, path in paths:
            image, candidate_profile, evidence = _load_tiff(path)
            if candidate_profile != profile:
                raise ValueError('ICC profiles differ beyond export timestamp')
            files[name] = evidence
            if diagnostic_regions:
                paired[name] = diagnostics(image)
            if structure_settings is not None:
                paired_structure[name] = structure(image)
            yield name, image

    options = {
        'max_new_near_white_fraction': manifest['budgets']['new_near_white_fraction'],
        'max_new_near_saturated_fraction': manifest['budgets']['new_near_saturated_fraction'],
        'preserve_regions': manifest.get('preserve_regions'),
        'preserve_budgets': manifest.get('preserve_budgets')}
    for key in ('bright_luma_threshold', 'bright_change_budget'):
        if key in manifest['budgets']:
            options[key] = manifest['budgets'][key]
    if selection == 'robust-near-best':
        result = rank_robust_candidates(source, candidates(), variants=manifest['variants'],
                                        min_improvement=manifest['min_improvement'],
                                        max_regret=manifest['max_regret'], **options)
    else:
        result = rank_exposure_candidates(source, candidates(), regions=manifest['regions'],
                                          targets=manifest['targets'], **options)
    result['selection_policy'] = selection
    if diagnostic_regions:
        result['paired_region_evidence'] = {
            'regions': diagnostic_regions, 'candidates': paired,
            'affects_selection': False,
            'scope': 'diagnostics only; residual reduction can also remove texture'}
    if structure_settings is not None:
        result['paired_structure_evidence'] = {
            'affects_selection': False, 'settings': structure_settings,
            'scope': 'source-defined native edge diagnostics; not texture or aesthetic approval',
            'candidates': paired_structure}
    result.update(files=files, state='complete_pending_review',
                  alignment_evidence='caller_attestation_not_inferred',
                  scope='pre-rendered TIFF ranking; excludes RAW rendering and visual acceptance')
    with report_path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = review_manifest(args.manifest, args.report)
    print(json.dumps({'selected': result['selected'], 'state': result['state']}))


if __name__ == '__main__':
    main()
