"""Experimental source-anchored blend, not a universal clipping guarantee."""
import math
from numbers import Real

import numpy as np


def protect_denoise_highlights(source, candidate, *, start, full, tile_rows=64):
    """Blend aligned encoded RGB; preserve source at source max channel >=full.

    Caller verifies colour/alignment and chooses explicit research thresholds.
    This retains original noise near saturation. It cannot restore clipped
    candidate detail below start, certify texture, or replace output QC.
    Inputs remain untouched. Temporary memory is bounded by tile_rows.
    """
    if (any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v)
            for v in (start,full)) or not 0 <= start < full <= 1):
        raise ValueError('finite thresholds 0 <= start < full <= 1 required')
    if type(tile_rows) is not int or tile_rows<1:
        raise ValueError('positive integer tile_rows required')
    a,b=np.asarray(source),np.asarray(candidate)
    if (a.ndim!=3 or a.shape[-1]!=3 or min(a.shape[:2])<1 or a.shape!=b.shape
            or a.dtype!=b.dtype or a.dtype not in (np.dtype('uint16'),np.dtype('float32'),np.dtype('float64'))):
        raise ValueError('matching nonempty uint16 or floating RGB required')
    output=np.empty_like(a)
    scale=65535 if a.dtype==np.uint16 else 1
    for top in range(0,a.shape[0],tile_rows):
        x=a[top:top+tile_rows].astype(np.float64)/scale
        y=b[top:top+tile_rows].astype(np.float64)/scale
        for block in (x,y):
            if not np.isfinite(block).all() or block.min()<0 or block.max()>1:
                raise ValueError('finite normalized RGB required')
        peak=x.max(axis=-1)
        t=np.clip((peak-start)/(full-start),0,1)
        weight=1-t*t*(3-2*t)
        result=x+weight[...,None]*(y-x)
        encoded=np.round(result*scale).astype(a.dtype) if scale!=1 else result.astype(a.dtype)
        # Explicit endpoints keep exact source/candidate values (also float32).
        encoded[peak>=full]=a[top:top+tile_rows][peak>=full]
        encoded[peak<=start]=b[top:top+tile_rows][peak<=start]
        output[top:top+tile_rows]=encoded
    return output
