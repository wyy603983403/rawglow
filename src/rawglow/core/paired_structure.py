"""Source-anchored native edge evidence, not a sharpness or aesthetic score."""
import math
from numbers import Real

import cv2
import numpy as np


def validate_structure_settings(settings):
    """Explicit diagnostic settings; no learnt or photographic acceptance limits."""
    if not isinstance(settings, dict) or set(settings) != {'edge_threshold', 'min_edge_pixels'}:
        raise ValueError('structure settings require edge_threshold and min_edge_pixels only')
    threshold = settings['edge_threshold']
    count = settings['min_edge_pixels']
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real)
            or not math.isfinite(threshold)
            or not math.sqrt(np.finfo(np.float64).tiny) <= threshold <= 1):
        raise ValueError('finite edge_threshold with normal float64 square and <=1 required')
    if type(count) is not int or count < 1:
        raise ValueError('positive integer min_edge_pixels required')
    return {'edge_threshold': float(threshold), 'min_edge_pixels': count}


def measure_paired_structure(source, candidate, *, support, edge_threshold, min_edge_pixels):
    """Compare gradients on edges defined ONLY by the source, without resizing.

    Crops must be geometrically aligned in the same encoded RGB space. Explicit
    support is eroded five native pixels so neither Gaussian9 nor Sobel3 uses
    pixels outside it or a crop's extrapolated boundary. Fine/coarse scales use
    the SAME remaining support, but their source-defined edges may differ.
    Source edges include noise/texture; changes include intentional exposure.
    A ratio near one neither proves retained detail nor approves denoising.
    """
    settings = validate_structure_settings({'edge_threshold': edge_threshold,
                                            'min_edge_pixels': min_edge_pixels})
    a, b = np.asarray(source), np.asarray(candidate)
    if (a.ndim != 3 or a.shape[-1] != 3 or a.shape != b.shape
            or min(a.shape[:2]) < 20 or max(a.shape[:2]) > 1024):
        raise ValueError('matching native RGB crops, dimensions 20..1024 required')
    for array in (a, b):
        if (array.dtype not in (np.dtype('float32'), np.dtype('float64'))
                or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1):
            raise ValueError('finite normalized floating RGB required')
    mask = np.asarray(support)
    if mask.dtype != np.bool_ or mask.shape != a.shape[:2]:
        raise ValueError('explicit matching boolean support required')
    mask = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    count = int(mask.sum())
    result = {'schema_version': 1, 'settings': settings, 'supported_pixels': count,
              'support_erosion_radius': 5, 'source_defined_edges': True,
              'automatic_apply': False, 'quality_approved': False,
              'manual_review_required': True,
              'limitations': ['requires_matching_colour_and_alignment',
                              'source_edges_include_noise_and_texture',
                              'gradient_projection_is_not_retained_sharpness',
                              'intentional_exposure_changes_gradients',
                              'not_a_noise_or_aesthetic_selector']}
    if count < settings['min_edge_pixels']:
        return {**result, 'state': 'insufficient_support', 'scales': None}
    a, b = a.astype(np.float64), b.astype(np.float64)
    luma_weights = np.array([.2126, .7152, .0722])
    scales = {}
    for name, kernel, sigma in (('fine', 5, 1.), ('coarse', 9, 2.)):
        smooth_a = cv2.GaussianBlur(a, (kernel, kernel), sigma,
                                    borderType=cv2.BORDER_REFLECT_101)
        smooth_b = cv2.GaussianBlur(b, (kernel, kernel), sigma,
                                    borderType=cv2.BORDER_REFLECT_101)
        ya, yb = smooth_a @ luma_weights, smooth_b @ luma_weights
        ax = cv2.Sobel(ya, cv2.CV_64F, 1, 0, ksize=3)/8
        ay = cv2.Sobel(ya, cv2.CV_64F, 0, 1, ksize=3)/8
        bx = cv2.Sobel(yb, cv2.CV_64F, 1, 0, ksize=3)/8
        by = cv2.Sobel(yb, cv2.CV_64F, 0, 1, ksize=3)/8
        magnitude = np.hypot(ax, ay)
        edges = mask & (magnitude >= settings['edge_threshold'])
        edge_count = int(edges.sum())
        delta = smooth_b-smooth_a
        chroma_delta = delta-(yb-ya)[..., None]
        row = {'kernel_size': kernel, 'sigma': sigma, 'source_edge_pixels': edge_count,
               'source_edge_fraction': edge_count/count,
               'low_frequency_chroma_change_mean_255': float(np.abs(chroma_delta[mask]).mean()*255),
               'low_frequency_luma_change_mean_255': float(np.abs((yb-ya)[mask]).mean()*255)}
        if edge_count < settings['min_edge_pixels']:
            scales[name] = {**row, 'state': 'insufficient_source_edges', 'edge_evidence': None}
            continue
        dot = (bx*ax+by*ay)[edges]
        squared = magnitude[edges]**2
        ratios = dot/squared
        evidence = {
            'gradient_projection_ratio': float(dot.sum()/squared.sum()),
            'projection_ratio_median': float(np.median(ratios)),
            'projection_ratio_p10': float(np.percentile(ratios, 10)),
            'gradient_vector_change_rms': float(np.sqrt(np.mean(
                (bx[edges]-ax[edges])**2+(by[edges]-ay[edges])**2))),
            'orthogonal_gradient_rms': float(np.sqrt(np.mean(
                ((bx[edges]*ay[edges]-by[edges]*ax[edges])/magnitude[edges])**2))),
            'direction_reversal_fraction': float(np.mean(dot < 0)),
        }
        scales[name] = {**row, 'state': 'measured', 'edge_evidence': evidence}
    supported = [row['state'] == 'measured' for row in scales.values()]
    return {**result, 'state': 'measured' if any(supported) else 'insufficient_source_edges',
            'all_scales_supported': all(supported), 'scales': scales}
