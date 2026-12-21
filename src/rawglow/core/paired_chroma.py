"""Aligned native-crop residual evidence; never a standalone quality score."""
import cv2
import numpy as np


def measure_paired_chroma(source, candidate, *, support):
    """Measure both crops on the SAME explicit boolean support (no resizing).

    Caller establishes matching colour space/alignment and meaningful support.
    Borders are excluded by two pixels for the 5x5 filter. Bright faces are
    allowed. Lower residuals can mean removed texture, not removed noise;
    luminance and low-frequency edge evidence are reported alongside chroma.
    """
    a,b=np.asarray(source),np.asarray(candidate)
    if (a.ndim!=3 or a.shape[-1]!=3 or a.shape!=b.shape
            or min(a.shape[:2])<16 or max(a.shape[:2])>1024):
        raise ValueError('matching native RGB crops, dimensions 16..1024 required')
    for arr in (a,b):
        if (arr.dtype not in (np.dtype('float32'),np.dtype('float64'))
                or not np.isfinite(arr).all() or arr.min()<0 or arr.max()>1):
            raise ValueError('finite normalized floating RGB required')
    mask=np.asarray(support)
    if mask.dtype!=np.bool_ or mask.shape!=a.shape[:2]:
        raise ValueError('explicit matching boolean support required')
    mask=mask.copy()
    mask[:2]=False;mask[-2:]=False;mask[:,:2]=False;mask[:,-2:]=False
    count=int(mask.sum())
    result={'supported_pixels':count,'supported_fraction':count/mask.size,
            'automatic_apply':False,'quality_approved':False,'manual_review_required':True,
            'limitations':['residual_includes_texture','requires_matching_colour_and_alignment',
                           'edge_change_is_not_a_sharpness_or_noise_verdict']}
    if count<256:
        return {**result,'state':'insufficient_support','source':None,'candidate':None}
    for name,arr in (('source',a),('candidate',b)):
        arr=arr.astype(np.float64)
        smooth=cv2.GaussianBlur(arr,(5,5),1,borderType=cv2.BORDER_REFLECT_101)
        weights=np.array([.2126,.7152,.0722])
        luma=arr@weights;low=smooth@weights
        residual=arr-smooth
        luma_residual=luma-low
        chroma=residual-luma_residual[...,None]
        gx=cv2.Sobel(low,cv2.CV_64F,1,0,ksize=3)/8
        gy=cv2.Sobel(low,cv2.CV_64F,0,1,ksize=3)/8
        result[name]={
            'chroma_residual_median_255':float(np.median(np.abs(chroma[mask]))*255),
            'chroma_residual_p90_255':float(np.percentile(np.abs(chroma[mask]),90)*255),
            'luma_residual_median_255':float(np.median(np.abs(luma_residual[mask]))*255),
            'low_frequency_gradient_mean':float(np.mean(np.hypot(gx,gy)[mask])),
            'mean_luma':float(luma[mask].mean())}
    result['paired_mean_absolute_rgb_change']=float(np.abs(a[mask].astype(np.float64)-b[mask]).mean())
    return {**result,'state':'measured'}
