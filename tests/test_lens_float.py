import cv2
import numpy as np
import pytest
from rawglow import lens_correction as lens


def test_missing_lens_keeps_sub_8bit_values(monkeypatch):
    monkeypatch.setattr(lens, "_lf", None)
    rgb = np.linspace(.2,.21,390,dtype=np.float32).reshape(10,13,3)
    rgb.setflags(write=False)
    out = lens.correct_all_float(rgb, {}, verbose=False)
    np.testing.assert_array_equal(out,rgb)
    assert out.dtype == np.float32
    assert len(np.unique(out)) > 256


def test_no_hot_pixels_reuses_owned_lens_result(monkeypatch):
    rgb = np.full((129, 13, 3), .123456, np.float32)
    owned = rgb.copy()
    monkeypatch.setattr(lens, "_correct_lens_float_combined", lambda *args, **kwargs: owned)
    out = lens.correct_all_float(rgb, verbose=False)
    assert out is owned
    assert not np.shares_memory(out, rgb)


def test_late_hot_pixel_does_not_modify_source(monkeypatch):
    monkeypatch.setattr(lens, "_lf", None)
    rgb = np.full((130, 13, 3), .123456, np.float32)
    rgb[100, 5] = .99
    original = rgb.copy()
    rgb.setflags(write=False)
    out = lens.correct_all_float(rgb, verbose=False)
    np.testing.assert_array_equal(rgb, original)
    np.testing.assert_array_equal(out[100, 5], original[99, 5])


def test_hot_pixels_and_strip_boundaries(monkeypatch):
    monkeypatch.setattr(lens, "_lf", None)
    rgb = np.full((130,11,3), .123456, np.float32)
    rgb[[0,63,64,129],5] = .95
    expected = rgb.copy()
    lum = rgb.mean(axis=2)
    hot = lum-cv2.medianBlur(lum,3)>60/255
    med = cv2.medianBlur(rgb,3)
    expected[hot] += .5*(med[hot]-rgb[hot])
    np.testing.assert_array_equal(
        lens.correct_all_float(rgb, hot_pixel_strength=.5, verbose=False),expected)


def test_float_modifier_and_geometry(monkeypatch):
    monkeypatch.setattr(lens,"_lf",object())
    rgb=np.linspace(.1,.9,120,dtype=np.float32).reshape(5,8,3)
    yy,xx=np.mgrid[:5,:8].astype(np.float32)
    class Modifier:
        def apply_subpixel_geometry_distortion(self, **kwargs):
            return np.repeat(np.stack([xx+.5,yy],axis=-1)[:,:,None,:],3,axis=2)
        def apply_color_modification(self, buf):
            raise AssertionError("display-referred vignette must not run")
    def find(exif,w,h,*,pixel_format):
        assert pixel_format==np.float32
        return Modifier(),50,4
    monkeypatch.setattr(lens,"_find_lensfun_modifier",find)
    expected=cv2.remap(rgb,xx+.5,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    np.testing.assert_array_equal(lens.correct_all_float(rgb,{},hot_pixel_strength=0,
                                                        verbose=False),expected)


@pytest.mark.parametrize("bad", [np.nan,np.inf,-.01,1.01])
def test_invalid_pixels_rejected(bad):
    rgb=np.zeros((2,3,3),np.float32)
    rgb[-1,-1,-1]=bad
    with pytest.raises(ValueError,match="finite"):
        lens.correct_all_float(rgb)


def test_combined_strips_match_whole_map(monkeypatch):
    monkeypatch.setattr(lens, "_lf", object())
    rgb = np.random.default_rng(9).random((131,19,3),dtype=np.float32)
    original = rgb.copy()
    calls = []
    class Modifier:
        def apply_subpixel_geometry_distortion(self, *, xu=0, yu=0, width=19, height=131):
            calls.append((yu,height))
            yy,xx=np.mgrid[yu:yu+height,:width].astype(np.float32)
            return np.stack([np.stack([xx+.25*c, yy+.5],axis=-1)
                             for c in range(3)],axis=2)
    mod=Modifier()
    monkeypatch.setattr(lens,"_find_lensfun_modifier",lambda *a,**k:(mod,28,5))
    full=mod.apply_subpixel_geometry_distortion(xu=0,yu=0,width=19,height=131)
    calls.clear()
    expected=np.stack([cv2.remap(rgb[...,c],full[...,c,0],full[...,c,1],
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                       for c in range(3)],axis=-1)
    out=lens.correct_all_float(rgb,{},hot_pixel_strength=0,verbose=False)
    np.testing.assert_array_equal(out,expected)
    np.testing.assert_array_equal(rgb,original)
    assert calls==[(0,131)]


def test_invalid_map_fails(monkeypatch):
    monkeypatch.setattr(lens,"_lf",object())
    class Modifier:
        def apply_subpixel_geometry_distortion(self, **kw):
            return np.full((65,5,3,2),np.nan,np.float32)
    monkeypatch.setattr(lens,"_find_lensfun_modifier",lambda *a,**k:(Modifier(),28,5))
    with pytest.raises(ValueError,match="coordinate map"):
        lens.correct_all_float(np.zeros((65,5,3),np.float32),{},verbose=False)
