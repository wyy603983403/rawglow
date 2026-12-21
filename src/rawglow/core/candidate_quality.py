"""Paired display-RGB evidence for candidate selection, not aesthetic approval.

Inputs must be aligned and use the same encoded RGB colour space/profile.
No resampling: small highlight losses must remain visible at native resolution.
"""
from copy import deepcopy
from numbers import Real

import numpy as np


def _validate_regions(height, width, regions):
    validated = {}
    if regions is None:
        return validated
    if not isinstance(regions, dict):
        raise ValueError("regions must be a mapping of names to xywh rectangles")  # noqa: TRY004 - preserve public validation contract
    for name, rectangle in regions.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("region names must be nonempty strings")
        if not isinstance(rectangle, (tuple, list)) or len(rectangle) != 4:
            raise ValueError("region must be an integer xywh rectangle")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in rectangle):
            raise ValueError("region coordinates must be integers")
        x, y, w, h = rectangle
        if x < 0 or y < 0 or w < 1 or h < 1 or x+w > width or y+h > height:
            raise ValueError("region must fit completely inside the image")
        validated[name] = (x, y, w, h)
    return validated


def measure_candidate_change(source, candidate, *, tile_size=128, regions=None,
                             bright_luma_threshold=None):
    """Measure all pixels with tile-bounded temporary memory; mutate neither input.

    Accept uint16 or normalized floating RGB (independently for each input).
    Caller is responsible for colour-profile and geometric alignment checks.
    Counts newly affected pixels, not net changes that could hide local damage.
    Near saturation is >=65534/65535 in any channel; exact endpoint is 1.
    These output metrics do not measure sensor clipping or recoverable RAW data.
    Optional named xywh integer regions use the same aligned input coordinates;
    they are caller-reviewed areas, not inferred skin masks. Overlap is allowed
    and each region is measured independently, never summed as unique pixels.
    """
    source, candidate = np.asarray(source), np.asarray(candidate)
    if bright_luma_threshold is not None and (
            isinstance(bright_luma_threshold, bool) or not isinstance(bright_luma_threshold, Real)
            or not np.isfinite(bright_luma_threshold) or not 0 <= bright_luma_threshold <= 1):
        raise ValueError('bright luminance threshold must be finite in [0,1]')
    if (source.ndim != 3 or source.shape[-1] != 3
            or source.shape != candidate.shape or min(source.shape[:2]) < 1):
        raise ValueError("expected matching nonempty HxWx3 RGB arrays")
    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    for array in (source, candidate):
        if array.dtype != np.uint16 and array.dtype.kind != 'f':
            raise ValueError("expected uint16 or normalized floating RGB")
    height, width = source.shape[:2]
    validated_regions = _validate_regions(height, width, regions)
    counts = {"source_near_white": 0, "candidate_near_white": 0,
                  "new_near_white": 0, "new_near_saturated_pixels": 0,
                  "new_near_saturated_channels": 0, "new_endpoint_channels": 0}
    hotspots = []
    absolute_delta = 0.0
    luma_delta = 0.0
    source_luma = 0.0
    candidate_luma = 0.0
    bright_count, bright_delta = 0, 0.0
    coeff = np.array([.2126, .7152, .0722], dtype=np.float64)
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            slices = (slice(y, y+tile_size), slice(x, x+tile_size))
            blocks = []
            for array in (source, candidate):
                block = array[slices].astype(np.float64)
                if array.dtype == np.uint16:
                    block /= 65535.0
                if not np.isfinite(block).all() or block.min() < 0 or block.max() > 1:
                    raise ValueError("RGB values must be finite and within [0, 1]")
                blocks.append(block)
            a, b = blocks
            la, lb = a @ coeff, b @ coeff
            if bright_luma_threshold is not None:
                bright = la >= bright_luma_threshold
                bright_count += int(bright.sum())
                bright_delta += float(np.abs(b[bright]-a[bright]).sum())
            wa, wb = la > .98, lb > .98
            new_channels = (b >= 65534/65535) & (a < 65534/65535)
            new_pixels = new_channels.any(axis=2)
            new_white = wb & ~wa
            counts['source_near_white'] += int(wa.sum())
            counts['candidate_near_white'] += int(wb.sum())
            counts['new_near_white'] += int(new_white.sum())
            counts['new_near_saturated_pixels'] += int(new_pixels.sum())
            counts['new_near_saturated_channels'] += int(new_channels.sum())
            counts['new_endpoint_channels'] += int(((b == 1) & (a < 1)).sum())
            absolute_delta += float(np.abs(b-a).sum())
            luma_delta += float((lb-la).sum())
            source_luma += float(la.sum())
            candidate_luma += float(lb.sum())
            affected = int((new_pixels | new_white).sum())
            if affected:
                hotspots.append({"x": x, "y": y, "width": a.shape[1], "height": a.shape[0],
                                     "affected_pixels": affected,
                                     "affected_fraction": affected/la.size})
                # Keep only a bounded top list, not one record per image tile.
                hotspots.sort(key=lambda row: (-row['affected_pixels'], row['y'], row['x']))
                del hotspots[8:]
    total = height*width
    region_reports = {}
    for name, (x, y, w, h) in validated_regions.items():
        evidence = measure_candidate_change(source[y:y+h, x:x+w],
                                            candidate[y:y+h, x:x+w], tile_size=tile_size)
        # Region hotspot coordinates remain relative to the supplied rectangle.
        region_reports[name] = {"xywh": [x, y, w, h], "evidence": evidence}
    result = {"schema_version": 3, "pixel_count": total, "counts": counts,
                "regions": region_reports,
                "new_near_white_fraction": counts['new_near_white']/total,
                "new_near_saturated_pixel_fraction": counts['new_near_saturated_pixels']/total,
                "mean_absolute_rgb_change": absolute_delta/(total*3),
                "mean_luma_change": luma_delta/total, "highlight_hotspots": hotspots,
                "source_mean_luma": source_luma/total,
                "candidate_mean_luma": candidate_luma/total,
                "manual_review_required": True, "quality_approved": False,
                "limitations": ['requires_matching_colour_space_and_alignment',
                             'does_not_measure_noise_detail_or_aesthetic_quality']}
    if bright_luma_threshold is not None:
        result['source_bright_pixels'] = {
            'luma_threshold': float(bright_luma_threshold), 'pixel_count': bright_count,
            'mean_absolute_rgb_change': bright_delta/(3*bright_count) if bright_count else None,
            'support': 'source_only_not_semantic_background'}
    return result


def rank_exposure_candidates(source, candidates, *, regions, targets,
                             max_new_near_white_fraction,
                             max_new_near_saturated_fraction,
                             preserve_regions=None, preserve_budgets=None,
                             bright_luma_threshold=None, bright_change_budget=None):
    """Rank aligned candidates using explicit region targets and full-pixel evidence."""
    return _rank_exposure_candidates(
        source, candidates, regions=regions, targets=targets,
        max_new_near_white_fraction=max_new_near_white_fraction,
        max_new_near_saturated_fraction=max_new_near_saturated_fraction,
        preserve_regions=preserve_regions, preserve_budgets=preserve_budgets,
        bright_luma_threshold=bright_luma_threshold, bright_change_budget=bright_change_budget,
        _measure=measure_candidate_change)


def _rank_exposure_candidates(source, candidates, *, regions, targets,
                             max_new_near_white_fraction,
                             max_new_near_saturated_fraction,
                             _measure, preserve_regions=None, preserve_budgets=None,
                             bright_luma_threshold=None, bright_change_budget=None):
    """Experimental ranking of aligned renders against explicit regional targets.

    ``candidates`` yields (unique name, RGB array); only measurements are retained.
    Targets are encoded mean luminance per reviewed region, NOT universal skin
    values. Caller supplies scene-appropriate targets and global highlight budgets;
    these parameters need broader scene validation. New regional near saturation
    or near-white pixels reject a candidate irrespective of the global budget.
    Baseline is always considered. Score is the worst regional target error;
    no region may get worse than its own baseline error. Equal scores prefer
    less RGB change, then name, making selection independent of iteration order.
    No image is changed or automatically approved by this function.
    Optional preserve_regions have independent mean absolute RGB-change budgets
    to protect a sky/background even when it never approaches clipping.
    """
    if not isinstance(regions, dict) or not regions:
        raise ValueError("at least one reviewed region is required")
    if (bright_luma_threshold is None) != (bright_change_budget is None):
        raise ValueError('bright threshold and change budget must be supplied together')
    if bright_change_budget is not None and (
            isinstance(bright_change_budget, bool) or not isinstance(bright_change_budget, Real)
            or not np.isfinite(bright_change_budget) or not 0 <= bright_change_budget <= 1):
        raise ValueError('bright change budget must be finite in [0,1]')
    if not isinstance(targets, dict) or set(targets) != set(regions):
        raise ValueError("targets must cover exactly the reviewed regions")
    preserve_regions = {} if preserve_regions is None else preserve_regions
    preserve_budgets = {} if preserve_budgets is None else preserve_budgets
    if (not isinstance(preserve_regions, dict) or not isinstance(preserve_budgets, dict)
            or set(preserve_regions) != set(preserve_budgets)
            or set(regions) & set(preserve_regions)):
        raise ValueError("preserve regions need matching budgets and distinct names")
    for value in [*targets.values(), max_new_near_white_fraction,
                  max_new_near_saturated_fraction, *preserve_budgets.values()]:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("targets and budgets must be finite numbers in [0, 1]")
    all_regions = {**regions, **preserve_regions}
    baseline = _measure(source, source, regions=all_regions,
                                        bright_luma_threshold=bright_luma_threshold)
    baseline_errors = {name: abs(baseline['regions'][name]['evidence']['source_mean_luma']
                                - targets[name]) for name in regions}
    best = (max(baseline_errors.values()), 0.0, 0, 'baseline')
    records = [{'name': 'baseline', 'eligible': True, 'reasons': [],
                'target_error': best[0], 'evidence': baseline}]
    names = {'baseline'}
    for name, candidate in candidates:
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("candidate names must be unique, nonempty and not baseline")
        names.add(name)
        evidence = _measure(source, candidate, regions=all_regions,
                                            bright_luma_threshold=bright_luma_threshold)
        reasons = []
        if bright_change_budget is not None:
            bright = evidence['source_bright_pixels']
            if bright['pixel_count'] and bright['mean_absolute_rgb_change'] > bright_change_budget:
                reasons.append('source_bright_pixel_change')
        if evidence['new_near_white_fraction'] > max_new_near_white_fraction:
            reasons.append('global_new_near_white_budget')
        if evidence['new_near_saturated_pixel_fraction'] > max_new_near_saturated_fraction:
            reasons.append('global_new_near_saturation_budget')
        errors = []
        for region in regions:
            local = evidence['regions'][region]['evidence']
            error = abs(local['candidate_mean_luma']-targets[region])
            errors.append(error)
            if error > baseline_errors[region]+1e-9:
                reasons.append('region_target_regression:'+region)
            if local['counts']['new_near_white'] or local['counts']['new_near_saturated_pixels']:
                reasons.append('region_highlight_loss:'+region)
        for region, budget in preserve_budgets.items():
            if evidence['regions'][region]['evidence']['mean_absolute_rgb_change'] > budget:
                reasons.append('preserved_region_change:'+region)
        score = max(errors)
        rank = (score, evidence['mean_absolute_rgb_change'], 1, name)
        if not reasons and rank < best:
            best = rank
        records.append({'name': name, 'eligible': not reasons, 'reasons': reasons,
                        'target_error': score, 'evidence': evidence})
    result = {'schema_version': 2, 'selected': best[3], 'target_error': best[0],
            'candidates': records, 'targets': dict(targets),
            'preserve_budgets': dict(preserve_budgets),
            'budgets': {'new_near_white_fraction': max_new_near_white_fraction,
                        'new_near_saturated_fraction': max_new_near_saturated_fraction},
            'experimental': True, 'manual_review_required': True,
            'quality_approved': False}
    if bright_change_budget is not None:
        result['budgets'].update(bright_luma_threshold=float(bright_luma_threshold),
                                 bright_change_budget=float(bright_change_budget))
    return result


def rank_region_variants(source, candidates, *, variants, min_improvement,
                         min_margin, **budgets):
    """Experimental preview-only sensitivity check, not perceptual approval.

    Each named variant supplies regions/targets to the existing ranker. All
    variants must independently select the same safe candidate with explicit
    minimum baseline improvement and runner-up margin in encoded-luma error.
    Callers must provide meaningful region perturbations; agreeing wrong boxes
    do not establish subject coverage. Candidate arrays are retained, not copied.
    """
    for value in (min_improvement, min_margin):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or not 0 < value <= 1):
            raise ValueError('positive finite stability thresholds in (0,1] required')
    if not isinstance(variants, dict) or len(variants) < 2:
        raise ValueError('at least two named region variants required')
    arrays = list(candidates)
    reports = {}
    global_cache, region_cache = {}, {}

    def shared_measure(a, b, *, regions, bright_luma_threshold):
        # One invocation-local cache: input arrays remain alive in `arrays`.
        # No cached evidence survives this call or bypasses full RGB validation.
        key = (id(a), id(b))
        if key not in global_cache:
            global_cache[key] = measure_candidate_change(
                a, b, bright_luma_threshold=bright_luma_threshold)
        source_array, candidate_array = np.asarray(a), np.asarray(b)
        validated = _validate_regions(*source_array.shape[:2], regions)
        local = {}
        for name, rect in validated.items():
            regional_key = (key, rect)
            if regional_key not in region_cache:
                x,y,w,h = rect
                region_cache[regional_key] = measure_candidate_change(
                    source_array[y:y+h,x:x+w], candidate_array[y:y+h,x:x+w])
            local[name] = {'xywh': list(rect), 'evidence': region_cache[regional_key]}
        # Preserve independently editable reports despite shared computation.
        return deepcopy({**global_cache[key], 'regions': local})

    for name, policy in variants.items():
        if not isinstance(name, str) or not name or not isinstance(policy, dict):
            raise ValueError('named region policy required')
        if set(policy) != {'regions', 'targets'}:
            raise ValueError('each variant must supply only regions and targets')
        reports[name] = _rank_exposure_candidates(
            source, arrays, **policy, **budgets, _measure=shared_measure)
    choices = {r['selected'] for r in reports.values()}
    reasons = []
    margins, improvements = {}, {}
    if len(choices) != 1:
        reasons.append('region_sensitive_selection')
    selected = next(iter(choices)) if len(choices) == 1 else 'baseline'
    if selected != 'baseline':
        for name, report in reports.items():
            records = report['candidates']
            score = next(r['target_error'] for r in records if r['name'] == selected)
            baseline = next(r['target_error'] for r in records if r['name'] == 'baseline')
            improvements[name] = baseline-score
            margins[name] = min(r['target_error'] for r in records
                                if r['name'] != selected and not r['reasons'])-score
            if improvements[name] < min_improvement:
                reasons.append('insufficient_improvement:'+name)
            if margins[name] < min_margin:
                reasons.append('ambiguous_margin:'+name)
    if reasons:
        selected = 'baseline'
    return {'schema_version': 1, 'selected': selected, 'reasons': reasons,
            'variants': reports, 'improvements': improvements, 'margins': margins,
            'min_improvement': min_improvement, 'min_margin': min_margin,
            'experimental': True, 'manual_review_required': True, 'quality_approved': False}


def rank_robust_candidates(source, candidates, *, variants, min_improvement,
                           max_regret, **budgets):
    """Choose among consistently useful near-best candidates, not unique winners.

    max_regret is the allowed target-error gap to each variant's safe winner.
    Each survivor must pass every safety gate and improve over baseline by
    min_improvement in EVERY variant. Rank survivors by global new near-white
    pixels, new saturated pixels, then mean absolute RGB change and name.
    These are explicit conservative change costs, NOT texture/colour quality
    metrics. This opt-in experiment does not change strict stability behavior.
    """
    strict = rank_region_variants(source, candidates, variants=variants,
                                  min_improvement=min_improvement,
                                  min_margin=max_regret, **budgets)
    reports = strict['variants']
    by_variant = {key: {r['name']: r for r in report['candidates']}
                  for key, report in reports.items()}
    names = list(next(iter(by_variant.values())))
    records, survivors = [], []
    for name in names:
        if name == 'baseline':
            continue
        reasons, improvement, regret = [], {}, {}
        for key, rows in by_variant.items():
            row = rows[name]
            improvement[key] = rows['baseline']['target_error']-row['target_error']
            best = min(v['target_error'] for v in rows.values() if v['eligible'])
            regret[key] = row['target_error']-best
            reasons.extend(f'{key}:{r}' for r in row['reasons'])
            if improvement[key] < min_improvement:
                reasons.append(key+':insufficient_improvement')
            if regret[key] > max_regret:
                reasons.append(key+':outside_near_best_set')
        evidence = next(iter(by_variant.values()))[name]['evidence']
        counts = evidence['counts']
        cost = (counts['new_near_white'], counts['new_near_saturated_pixels'],
                evidence['mean_absolute_rgb_change'], name)
        records.append({'name': name, 'eligible': not reasons, 'reasons': reasons,
                        'improvements': improvement, 'regrets': regret,
                        'change_cost': list(cost[:-1])})
        if not reasons:
            survivors.append(cost)
    return {'schema_version': 1, 'selected': min(survivors)[-1] if survivors else 'baseline',
            'reason': 'safe_near_best_set' if survivors else 'no_consistently_useful_candidate',
            'candidates': records, 'variants': reports, 'min_improvement': min_improvement,
            'max_regret': max_regret, 'experimental': True, 'manual_review_required': True,
            'quality_approved': False}
