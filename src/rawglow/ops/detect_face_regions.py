"""Pinned CPU YuNet multi-pass source-bound face evidence; no editing or fallback."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from rawglow.ops.export_protected_denoise import _digest
from rawglow.ops.review_exposure_candidates import _load_tiff_with_profile

MODEL_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
SCORE_THRESHOLD = .6
NMS_THRESHOLD = .3
TOP_K = 500


def load_detector(model):
    model = Path(model).resolve(strict=True)
    if _digest(model) != MODEL_SHA256:
        raise ValueError('pinned YuNet model checksum mismatch')
    detector = cv2.FaceDetectorYN.create(str(model),'',(1600,1600),
        score_threshold=SCORE_THRESHOLD,nms_threshold=NMS_THRESHOLD,top_k=TOP_K,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,target_id=cv2.dnn.DNN_TARGET_CPU)
    if _digest(model) != MODEL_SHA256:
        raise RuntimeError('model changed during load')
    return detector


def infer_face_passes(pixels, detector, *, long_edges=(1600,2400)):
    """Area-resize only for detection; all boxes map back to native coordinates.

    Actual rounded axis scales are used separately, not the requested nominal
    ratio. Flip uses continuous-coordinate geometry (x -> width-x), consistent
    for box edges and five landmark points. No CLAHE, score/size re-filtering,
    skin mask, main-subject selection or upsampling. Every returned row remains.
    Detection stability is not proof that all people were found.
    """
    if (pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[-1]!=3
            or min(pixels.shape[:2]) < 1):
        raise ValueError('nonempty native uint16 RGB required')
    height,width = pixels.shape[:2]
    if (not isinstance(long_edges,(list,tuple)) or len(long_edges)<2 or len(long_edges)>4
            or any(type(value) is not int or not 1<=value<=min(4096,max(height,width)) for value in long_edges)
            or len(set(long_edges)) != len(long_edges)):
        raise ValueError('two to four distinct integer detection sizes <=native long edge and4096 required')
    rgb = np.rint(pixels.astype(np.float64)/257).astype(np.uint8)
    detections,passes = {},{}
    for long_edge in sorted(long_edges):
        size = (round(width*long_edge/max(height,width)),round(height*long_edge/max(height,width)))
        if min(size)<1:
            raise ValueError('aspect ratio too extreme for detector')
        sx,sy = size[0]/width,size[1]/height
        for flipped in (False,True):
            frame = rgb[:,::-1] if flipped else rgb
            bgr = cv2.cvtColor(cv2.resize(frame,size,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
            detector.setInputSize(size)
            start = time.monotonic()
            _,raw_rows = detector.detect(bgr)
            elapsed = time.monotonic()-start
            rows = np.empty((0,15),np.float32) if raw_rows is None else np.asarray(raw_rows)
            if (rows.ndim != 2 or rows.shape[1]!=15 or not np.isfinite(rows).all()
                    or (rows.size and (np.any(rows[:,2:4]<=0) or np.any(rows[:,14]>1)
                        or np.any(rows[:,14]<np.float32(SCORE_THRESHOLD))))):
                raise ValueError('invalid pinned YuNet15-column output')
            boxes = []
            for row in rows:
                x,y,w,h = (row[:4].astype(np.float64)/[sx,sy,sx,sy]).tolist()
                points = row[4:14].astype(np.float64).reshape(5,2)/[sx,sy]
                if flipped:
                    x = width-x-w
                    points[:,0] = width-points[:,0]
                boxes.append({'xywh':[x,y,w,h],'landmarks5_xy':points.tolist(),'score':float(row[14]),
                    'within_frame':x>=0 and y>=0 and x+w<=width and y+h<=height})
            name = f"{long_edge}-{'flip' if flipped else 'original'}"
            detections[name] = [box['xywh'] for box in boxes]
            passes[name] = {'boxes':boxes,'seconds':elapsed,'input_size':list(size),
                            'axis_scales':[sx,sy],'upsampled':False}
    return detections,passes


def detect_face_regions(source, model, output, *, long_edges=(1600,2400)):
    source,model,output = Path(source).resolve(strict=True),Path(model).resolve(strict=True),Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('evidence output must be new')
    pixels,_,record = _load_tiff_with_profile(source)
    detector = load_detector(model)
    detections,passes = infer_face_passes(pixels,detector,long_edges=long_edges)
    if _digest(source)!=record['sha256'] or _digest(model)!=MODEL_SHA256:
        raise RuntimeError('source or model changed during inference')
    evidence = {'schema_version':1,'detection_kind':'face','source_sha256':record['sha256'],
                'source_shape':list(pixels.shape),'model_sha256':MODEL_SHA256,
                'backend':'opencv_dnn_cpu','confidence_threshold':SCORE_THRESHOLD,
                'nms_threshold':NMS_THRESHOLD,'top_k':TOP_K,
                'detections':detections,'passes':passes,
                'preprocessing':'native uint16/257 to uint8; area RGB->BGR; no CLAHE or exposure change',
                'quality_approved':False,'coverage_verified':False,'primary_subjects_verified':False,
                'manual_review_required':True,
                'limitations':['no_detection_not_absence_proof','geometric_stability_not_subject_identity',
                               'boxes_and_landmarks_not_skin_or_editing_masks','out_of_frame_boxes_not_clipped',
                               'encoded_source_RGB_not_ICC_transformed_for_detection']}
    with output.open('x') as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','model','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--long-edges',nargs='+',type=int,default=[1600,2400])
    result = detect_face_regions(**vars(parser.parse_args()))
    print(json.dumps({'counts':{k:len(v) for k,v in result['detections'].items()},'quality_approved':False}))


if __name__ == '__main__':
    main()
