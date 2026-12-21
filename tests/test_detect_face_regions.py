import hashlib
import json
import types

import numpy as np
import pytest
import tifffile
from rawglow.ops.detect_face_regions import detect_face_regions, infer_face_passes, load_detector
from PIL import ImageCms


class Detector:
    def __init__(self,rows):
        self.rows=rows
        self.frames=[]
        self.sizes=[]

    def setInputSize(self,size):self.sizes.append(size)

    def detect(self,frame):
        self.frames.append(frame.copy())
        return 0,None if self.rows is None else np.array(self.rows,dtype=np.float32)


def row():
    return [10,10,20,20,12,14,26,14,20,20,14,26,26,26,.9]


def test_axis_rounding_bgr_mapping_flip_landmarks_and_all_passes():
    image=np.zeros((101,201,3),np.uint16)
    image[:,:100,0]=65535
    detector=Detector([row()])
    boxes,passes=infer_face_passes(image,detector,long_edges=[200,100])
    assert list(boxes)==['100-original','100-flip','200-original','200-flip']
    assert detector.sizes[:2]==[(100,50)]*2
    assert detector.frames[0][0,0].tolist()==[0,0,255]
    assert detector.frames[1][0,0].tolist()==[0,0,0]
    np.testing.assert_allclose(boxes['100-original'][0],[20.1,20.2,40.2,40.4])
    np.testing.assert_allclose(boxes['100-flip'][0],[140.7,20.2,40.2,40.4])
    expected=np.array(row()[4:14]).reshape(5,2)/[100/201,50/101]
    np.testing.assert_allclose(passes['100-original']['boxes'][0]['landmarks5_xy'],expected)
    expected[:,0]=201-expected[:,0]
    np.testing.assert_allclose(passes['100-flip']['boxes'][0]['landmarks5_xy'],expected)
    assert passes['100-original']['boxes'][0]['score']>0.89
    assert not passes['100-original']['upsampled']


def test_empty_is_uncertainty_and_out_of_frame_is_retained():
    pixels=np.zeros((100,200,3),np.uint16)
    boxes,_=infer_face_passes(pixels,Detector(None),long_edges=[100,200])
    assert all(not v for v in boxes.values())
    outside=row();outside[0]=-5
    boxes,passes=infer_face_passes(pixels,Detector([outside]),long_edges=[100,200])
    assert boxes['100-original'][0][0]==-10
    assert not passes['100-original']['boxes'][0]['within_frame']


@pytest.mark.parametrize('change',['columns','nan','width','height','low_score','high_score','landmark'])
def test_invalid_rows_fail_without_filtering(change):
    values=row()
    if change=='columns':values=values[:-1]
    elif change=='nan':values[0]=float('nan')
    elif change=='width':values[2]=0
    elif change=='height':values[3]=-1
    elif change=='low_score':values[14]=.59
    elif change=='high_score':values[14]=1.1
    else:values[4]=float('inf')
    with pytest.raises(ValueError):infer_face_passes(np.zeros((100,200,3),np.uint16),Detector([values]),long_edges=[100,200])


@pytest.mark.parametrize('sizes',[[100],[100,100],[100,201],[True,100],[100.,200],[0,100],[1,2,3,4,5]])
def test_bad_or_upsampled_detection_sizes(sizes):
    with pytest.raises(ValueError):infer_face_passes(np.zeros((100,200,3),np.uint16),Detector(None),long_edges=sizes)


def test_boundary_score_and_tiny_boxes_are_not_removed():
    values=row();values[2:4]=[.25,.5];values[14]=.6
    boxes,_=infer_face_passes(np.zeros((100,200,3),np.uint16),Detector([values]),long_edges=[100,200])
    assert all(len(rows)==1 for rows in boxes.values())


def test_unverified_model_never_loads(tmp_path,monkeypatch):
    path=tmp_path/'model.onnx';path.write_bytes(b'bad weight')
    monkeypatch.setattr('rawglow.ops.detect_face_regions.cv2.FaceDetectorYN',types.SimpleNamespace(
        create=lambda *a,**k:pytest.fail('unverified model executed')))
    with pytest.raises(ValueError,match='checksum'):load_detector(path)


def test_source_bound_entry_preserves_source_and_no_overwrite(tmp_path,monkeypatch):
    path=tmp_path/'source.tif';model=tmp_path/'model.onnx';model.write_bytes(b'not executed')
    icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    pixels=np.zeros((100,200,3),np.uint16)
    tifffile.imwrite(path,pixels,photometric='rgb',extratags=[(34675,'B',len(icc),icc,False)])
    original=path.read_bytes()
    monkeypatch.setattr('rawglow.ops.detect_face_regions.MODEL_SHA256',hashlib.sha256(model.read_bytes()).hexdigest())
    monkeypatch.setattr('rawglow.ops.detect_face_regions.load_detector',lambda p:Detector([row()]))
    result=detect_face_regions(path,model,tmp_path/'report.json',long_edges=[100,200])
    assert result['source_sha256']==hashlib.sha256(original).hexdigest()
    assert result['source_shape']==[100,200,3] and result['detection_kind']=='face'
    assert result==json.loads((tmp_path/'report.json').read_text())
    assert not result['coverage_verified'] and not result['quality_approved']
    assert path.read_bytes()==original
    with pytest.raises(FileExistsError):detect_face_regions(path,model,tmp_path/'report.json',long_edges=[100,200])


def test_source_or_model_mutation_cannot_write_success(tmp_path,monkeypatch):
    path=tmp_path/'source.tif';model=tmp_path/'model.onnx';model.write_bytes(b'model')
    icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    tifffile.imwrite(path,np.zeros((100,200,3),np.uint16),photometric='rgb',extratags=[(34675,'B',len(icc),icc,False)])
    monkeypatch.setattr('rawglow.ops.detect_face_regions.MODEL_SHA256',hashlib.sha256(model.read_bytes()).hexdigest())
    def load(p):
        model.write_bytes(b'changed')
        return Detector(None)
    monkeypatch.setattr('rawglow.ops.detect_face_regions.load_detector',load)
    with pytest.raises(RuntimeError):detect_face_regions(path,model,tmp_path/'report.json',long_edges=[100,200])
    assert not (tmp_path/'report.json').exists()
