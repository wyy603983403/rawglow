"""Darktable 5.6.2 native optical correction in a private per-image library.

Layout and automatic per-image defaults follow release-5.6.2/src/iop/lens.cc.
Sony triple validation follows release-5.6.2/src/common/exif.cc. The native
lane requests embedded metadata first; darktable selects Lensfun when embedded
parameters are unavailable. History insertion alone is not execution evidence.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import struct
import subprocess
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from rawglow.export_evidence import inspect_cpu_export_log

MODULE_VERSION = 10
PARAMS_SIZE = 356
_PARAMS = struct.Struct('<3i5fi128s128si7fifi5f')
_EXPOSURE = struct.Struct('<i4f2i')
_TAGS = ('DistortionCorrParams', 'ChromaticAberrationCorrParams', 'VignettingCorrParams')
POLICY = {'policy': 'darktable-5.6.2-lens-v10-embedded-first-v1',
          'module': MODULE_VERSION, 'embedded_metadata_first': True,
          'library': 'private_per_image', 'initialization_long_edge': 32,
          'fallback': 'darktable_lensfun', 'missing_calibration': 'explicit_failure',
          'corrections': ['distortion', 'vignetting', 'TCA']}


class LensCorrectionError(RuntimeError):
    """An image cannot silently pass through failed native optical correction."""

    def __init__(self, reason, audit):
        super().__init__(reason)
        self.lens_correction = {**audit, 'status': 'not_corrected',
                                'failure_reason': reason, 'quality_approved': False}


def read_lens_metadata(source):
    """Read Sony TIFF IFD arrays only; never decode RAW pixels or MakerNotes.

    Numeric tag IDs are exactly the Sony SubImage1/IFD0 tags read by upstream
    exif.cc. Other embedded formats remain darktable's own autodetection job.
    """
    import tifffile

    result = {}
    try:
        image = tifffile.TiffFile(source)
    except tifffile.TiffFileError:
        return {'reader_reason': 'non_TIFF_container_embedded_status_unknown'}
    with image:
        root = image.pages[0]
        make = root.tags.get(271)
        result['IFD0:Make'] = make.value if make is not None else None
        pages = [('IFD0', root)]
        if root.subifds:
            pages.insert(0, ('SubIFD', root.pages[0]))
        for group, page in pages:
            for tag, name in zip((0x7037, 0x7035, 0x7032), _TAGS):
                value = page.tags.get(tag)
                if value is not None:
                    result[group + ':' + name] = value.value
    return result


def sony_embedded_status(metadata):
    """Use SubIFD/IFD0 arrays with count headers, never MakerNotes lookalikes."""
    if not isinstance(metadata, dict):
        raise TypeError('grouped EXIF metadata dictionary required')
    missing = {'available': False, 'reason': 'Sony_correction_triple_absent', 'group': None}
    for group in ('SubIFD', 'IFD0'):
        keys = [group + ':' + tag for tag in _TAGS]
        if not any(key in metadata for key in keys):
            continue
        if not all(key in metadata for key in keys):
            missing = {'available': False, 'reason': 'incomplete_Sony_correction_triple', 'group': group}
            continue
        arrays = []
        try:
            for key in keys:
                raw = metadata[key]
                values = raw.split() if isinstance(raw, str) else raw
                if not isinstance(values, (list, tuple)):
                    raise TypeError('correction array required')
                if any(isinstance(value, bool) for value in values):
                    raise ValueError('integer correction coefficients required')
                arrays.append([int(value) for value in values])
            dist, ca, vig = arrays
            nc = dist[0]
            # The v2 spline uses nc-1, so at least two knots are usable.
            valid = (2 <= nc <= 16 and ca[0] == 2 * nc and vig[0] == nc
                     and len(dist) >= nc + 1 and len(ca) >= 2 * nc + 1 and len(vig) >= nc + 1)
        except (ValueError, TypeError, IndexError):
            valid = False
        if not valid:
            return {'available': False, 'reason': 'invalid_Sony_correction_counts', 'group': group}
        return {'available': True, 'reason': None, 'group': group, 'knots': nc,
                'nonzero_coefficients': {'distortion': any(dist[1:nc + 1]),
                                         'TCA': any(ca[1:2 * nc + 1]),
                                         'vignetting': any(vig[1:nc + 1])}}
    return missing


def lens_v10_parameters(method='embedded_metadata', *, vignette_only=False):
    """Request all corrections and let darktable reload image-specific defaults.

    has_been_set=FALSE is intentional: upstream commit_params uses the current
    image's default_params, preserving the requested method. It also falls back
    from method0 to Lensfun when darktable has no usable embedded metadata.
    Camera/focal/crop/autoscale are thus not guessed from this placeholder blob.
    """
    if method not in ('embedded_metadata', 'lensfun'):
        raise ValueError('explicit embedded_metadata or lensfun method required')
    if vignette_only and method != 'embedded_metadata':
        raise ValueError('isolated vignette measurement requires valid embedded metadata')
    # For all-correction mode, FALSE lets upstream derive Lensfun names/scale.
    # For the Sony vignette-only measurement, TRUE preserves flags=2; none of
    # the Lensfun focal/camera placeholders are consulted by metadata method0.
    blob = _PARAMS.pack(0 if method == 'embedded_metadata' else 1, 2 if vignette_only else 7, 0,
                        1., 0., 0., 0., 1000., 1, b'', b'', 0,
                        1., 1., 1., 1., 1., 1., 1., 1, 1., int(vignette_only),
                        0., .5, .5, 0., 0.)
    if len(blob) != PARAMS_SIZE:
        raise RuntimeError('unexpected lens module10 ABI size')
    return blob


def add_lens_to_library(library, metadata, *, vignette_only=False, prefer_embedded=False):
    """Mutate ONLY caller's new, one-image SQLite library; never an owner library.

    All other history bytes are retained. This helper does not export a photo,
    approve calibration, open a RAW, change product defaults or create a PR.
    """
    library = Path(library).resolve(strict=True)
    if not library.is_file():
        raise ValueError('caller-owned candidate library copy required')
    embedded = sony_embedded_status(metadata)
    method = 'embedded_metadata' if embedded['available'] or prefer_embedded else 'lensfun'
    params = lens_v10_parameters(method, vignette_only=vignette_only)
    with closing(sqlite3.connect(library)) as db, db:  # closed: Windows locks open files
        images = db.execute('select id, history_end from images').fetchall()
        if len(images) != 1:
            raise ValueError('fresh one-image research library required')
        imgid, end = images[0]
        rows = db.execute('select num,operation from history where imgid=? order by num', (imgid,)).fetchall()
        if [row[0] for row in rows] != list(range(end)):
            raise ValueError('fresh contiguous history without a redo tail required')
        if any(row[1] == 'lens' for row in rows):
            raise ValueError('baseline already has lens history; use an uncorrected library')
        template = db.execute('select blendop_params,blendop_version from history '
                              'where imgid=? and operation=? and enabled=1 and multi_priority=0',
                              (imgid, 'exposure')).fetchall()
        if len(template) != 1:
            raise ValueError('one default exposure blend template required')
        blend, blend_version = template[0]
        if (blend_version != 14 or not isinstance(blend, bytes) or len(blend) != 420
                or struct.unpack_from('<i', blend)[0] != 0):
            raise ValueError('unmasked baseline blend version14 required')
        db.execute('insert into history (imgid,num,module,operation,op_params,enabled,'
                   'blendop_params,blendop_version,multi_priority,multi_name,multi_name_hand_edited) '
                   'values (?,?,?,?,?,?,?,?,?,?,?)',
                   (imgid, end, MODULE_VERSION, 'lens', params, 1, blend, 14, 0, '', 0))
        db.execute('update images set history_end=? where id=?', (end + 1, imgid))
        db.commit()
    return {'requested': True, 'module': MODULE_VERSION, 'params_bytes': len(params),
            'params_sha256': hashlib.sha256(params).hexdigest(), 'history_num': end,
            'method_requested': method, 'embedded_metadata': embedded,
            'selection_reason': 'valid_Sony_embedded_parameters' if embedded['available'] else embedded['reason'],
            'fallback_to_lensfun': (None if prefer_embedded and not embedded['available']
                                   else not embedded['available']),
            'image_defaults_reload_requested': not vignette_only,
            'corrections_requested': ['vignetting'] if vignette_only else ['distortion', 'vignetting', 'TCA'],
            'status': 'configured_not_rendered', 'failure_reason': 'export_not_yet_checked',
            'runtime_method_directly_observed': False, 'quality_approved': False}


def remove_lens_from_library(library):
    """Undo :func:`add_lens_to_library`: drop the trailing lens history entry."""
    with closing(sqlite3.connect(Path(library).resolve(strict=True))) as db, db:  # closed: Windows locks open files
        imgid, end = db.execute('select id, history_end from images').fetchone()
        last = db.execute('select num, operation from history where imgid=? and num=?',
                          (imgid, end - 1)).fetchone()
        if last is None or last[1] != 'lens':
            raise ValueError('trailing lens history entry expected')
        db.execute('delete from history where imgid=? and num=?', (imgid, end - 1))
        db.execute('update images set history_end=? where id=?', (end - 1, imgid))
        db.commit()


def reduce_exposure_in_library(library, ev):
    """Lower the default exposure of the one image in the private library by ``ev``.

    Layout: release-5.6.2/src/iop/exposure.c, module version 7. Only the exposure
    value changes; black level and both compensation switches stay as darktable set them.
    """
    if not 0 < ev <= 3:
        raise ValueError('exposure reduction must be in (0, 3] EV')
    with closing(sqlite3.connect(Path(library).resolve(strict=True))) as db, db:  # closed: Windows locks open files
        rows = db.execute("select rowid, module, op_params from history "
                          "where operation='exposure' and enabled=1").fetchall()
        if len(rows) != 1 or rows[0][1] != 7 or len(rows[0][2]) != _EXPOSURE.size:
            raise ValueError('one default exposure entry of module version 7 required')
        values = list(_EXPOSURE.unpack(rows[0][2]))
        if values[0] != 0:
            raise ValueError('manual exposure mode required')
        before, values[2] = values[2], values[2] - ev
        db.execute('update history set op_params=? where rowid=?', (_EXPOSURE.pack(*values), rows[0][0]))
        db.commit()
    return {'default_ev': round(before, 4), 'used_ev': round(values[2], 4)}


def verify_exposure_loaded(log):
    clean = re.sub(r'\x1b\[[0-9;]*m', '', log)
    if re.search(r'\[history\] successfully loaded module exposure from history\s+'
                 r'blendop v\. 14:\s*version ok\s*params ok\s+'
                 r'params v\. 7:\s*version ok\s*params ok', clean) is None:
        raise ValueError('reduced exposure was not confirmed loaded by darktable')


def export_lens_corrected(source, destination, *, options, timeout=None,
                          exporter=None, runner=None, profiled_denoise=None, reduce_ev=None):
    """Initialize 32px privately, add lens10, then develop at native resolution.

    Copies protect the original RAW and adjacent sidecar. A Sony metadata
    triple is recorded independently of the actual CPU execution log. When
    Sony parameters are absent a 32px Lensfun probe must show a pixel change;
    non-Sony embedded formats are left to darktable's metadata-first selector,
    and require the same probe instead of claiming a known effective method.
    ``reduce_ev`` develops darker than darktable's default (see :mod:`bright_faces`).
    """
    import numpy as np
    import tifffile

    from .darktable import export_image

    exporter = export_image if exporter is None else exporter
    runner = subprocess.run if runner is None else runner
    if (not options.isolated or options.library != ':memory:' or not options.disable_opencl
            or options.bit_depth != 16 or options.width is not None or options.height is not None
            or options.style or options.apply_custom_presets):
        raise ValueError('native lens correction requires isolated native CPU RGB16 options')
    source, destination = Path(source), Path(destination)
    audit = {'requested': True, 'policy': POLICY, 'status': 'not_corrected',
             'failure_reason': 'development_not_completed', 'quality_approved': False}
    try:
        with tempfile.TemporaryDirectory(prefix='lens-', dir=destination.parent) as temporary:
            directory = Path(temporary)
            raw = directory / source.name
            # Same bytes, except DNG raw data darktable cannot decode (Apple ProRAW).
            from .dng_transcode import copy_for_darktable

            transcode = copy_for_darktable(source, raw)
            metadata = read_lens_metadata(raw)
            embedded = sony_embedded_status(metadata)
            # Known missing/invalid Sony ARW arrays use Lensfun explicitly.
            # Other formats retain upstream embedded-first autodetection,
            # including Sony DNG round trips containing standard DNG opcodes.
            sony = str(metadata.get('IFD0:Make') or '').strip().upper() == 'SONY'
            known_lensfun = not embedded['available'] and (
                (sony and source.suffix.lower() == '.arw') or embedded['group'] is not None)
            library = directory / 'library.db'
            private = replace(options, isolated=False, library=str(library))
            logs = {}

            def render(target, *, initial=False, probe=False):
                name = 'initialize' if initial else 'probe' if probe else 'native'
                config, cache = directory / (name + '-config'), directory / (name + '-cache')
                config.mkdir()
                cache.mkdir()

                def run(command, **kwargs):
                    if not initial and not probe:
                        at = command.index('--core')
                        command[at:at] = ['--width', '0', '--height', '0']
                    command += ['--configdir', str(config), '--cachedir', str(cache),
                                '--conf', 'write_sidecar_files=never', '-d', 'pipe', '-d', 'perf',
                                '-d', 'params', '-d', 'verbose']
                    result = runner(command, **kwargs)
                    logs[name] = result.stdout + result.stderr
                    return result

                selected = replace(private, width=32, height=32) if initial or probe else private
                exporter(raw, target, options=selected, timeout=timeout, runner=run)

            initial = directory / 'initialize.tif'
            render(initial, initial=True)
            audit = add_lens_to_library(library, metadata, prefer_embedded=not known_lensfun)
            audit['fallback_to_lensfun'] = True if known_lensfun else False if embedded['available'] else None
            if not embedded['available']:
                probe = directory / 'probe.tif'
                render(probe, probe=True)
                before, after = tifffile.imread(initial), tifffile.imread(probe)
                if before.dtype != np.uint16 or after.dtype != np.uint16 or before.shape != after.shape:
                    raise ValueError('native lens calibration probe geometry/bit depth differs')
                changed = int(np.count_nonzero(np.any(before != after, axis=2)))
                probe_audit = lens_export_audit(logs['probe'], audit, changed_pixel_count=changed)
                audit['calibration_probe'] = {
                    'shape': list(before.shape), 'changed_pixel_count': changed,
                    'scope': '32px rendered effect; not individual calibration quality approval'}
                if probe_audit['status'] != 'lens_executed_pixel_change_observed':
                    # No usable calibration (lens missing from Lensfun or no measurable
                    # effect): develop without lens correction and say so in the audit.
                    remove_lens_from_library(library)
                    audit.update(status='not_corrected', lens_applied=False,
                                 failure_reason='no_lens_calibration_effect_confirmed: '
                                 + str(probe_audit['failure_reason']))
            if profiled_denoise is not None:
                from . import native_profiled_denoise

                native_profiled_denoise.insert_history(library, profiled_denoise)
            exposure = None if reduce_ev is None else reduce_exposure_in_library(library, reduce_ev)
            render(destination)
            if exposure is not None:
                verify_exposure_loaded(logs['native'])
                audit['exposure'] = exposure
            if transcode is not None:
                audit['source_transcode'] = transcode
            if audit.get('lens_applied') is False:
                if profiled_denoise is not None:
                    audit['profiled_denoise'] = native_profiled_denoise.verify_export(logs['native'])
                return audit
            audit = lens_export_audit(logs['native'], audit)
            if not audit['status'].startswith('lens_executed'):
                raise LensCorrectionError(str(audit['failure_reason']), audit)
            audit.update(status='lens_executed', failure_reason=None,
                         pixel_effect_measured=not embedded['available'],
                         effective_method=('embedded_metadata' if embedded['available'] else
                                           'lensfun' if known_lensfun else 'darktable_embedded_or_lensfun'),
                         method_basis='IFD evidence and upstream auto-selection; CPU lens10 execution',
                         quality_approved=False)
            if transcode is not None:
                audit['source_transcode'] = transcode
            if profiled_denoise is not None:
                audit['profiled_denoise'] = native_profiled_denoise.verify_export(logs['native'])
            return audit
    except LensCorrectionError:
        raise
    except Exception as error:
        raise LensCorrectionError(f'{type(error).__name__}: {error}', audit) from error


def lens_export_audit(log, request, *, changed_pixel_count=None):
    """Report execution/effect separately; Lensfun can execute with no profile.

    The mode follows source metadata and upstream default-selection rules, not
    an instrumented read of darktable's private runtime object. A pixel change
    is an effect observation, not proof that all three optical faults improved.
    """
    result = dict(request)
    result.update(status='not_corrected', failure_reason='complete_CPU_export_not_observed')
    execution = inspect_cpu_export_log(log)
    result['processed_modules'] = execution['processed_modules']
    if execution['status'] != 'complete_cpu_export':
        return result
    if execution['processed_modules'].count('lens') != 1:
        result['failure_reason'] = 'lens_module_not_executed_exactly_once'
        return result
    clean = re.sub(r'\x1b\[[0-9;]*m', '', log)
    pattern = (r'\[history\] successfully loaded module lens from history\s+'
               r'blendop v\. 14:\s*version ok\s*params ok\s+'
               r'params v\. 10:\s*version ok\s*params ok')
    if re.search(pattern, clean) is None:
        result['failure_reason'] = 'lens_module10_parameters_not_confirmed_loaded'
        return result
    result.update(status='lens_executed_effect_unmeasured', failure_reason='pixel_comparison_not_available')
    if changed_pixel_count is not None:
        if type(changed_pixel_count) is not int or changed_pixel_count < 0:
            raise ValueError('actual nonnegative changed-pixel count required')
        result['changed_pixel_count'] = changed_pixel_count
        if changed_pixel_count:
            result.update(status='lens_executed_pixel_change_observed', failure_reason=None)
        else:
            result.update(status='no_effect_observed',
                          failure_reason='no_pixel_change_observed_calibration_effect_unconfirmed')
    return result
