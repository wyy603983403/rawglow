"""Explain camera-JPEG alignment for every finished job (run inside the image).

Usage: python align_diag.py RAW_DIR JOBS_DIR OUT_JSON
For each master, records the camera preview and master sizes, the SIFT match
counts and the unconstrained affine/homography fits, so a failed
`align_camera` can be told apart: crop, scale, rotation or lens distortion.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

from rawglow.clothing_colour import AlignmentError, align_camera, embedded_camera_jpeg


def fit(camera, master):
    h, w = master.shape[:2]
    scale = min(1, 1000 / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    sift = cv2.SIFT_create(nfeatures=3200)
    a_img = cv2.resize(cv2.cvtColor(camera, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
    b_img = cv2.resize(cv2.cvtColor((master >> 8).astype(np.uint8), cv2.COLOR_RGB2GRAY), size,
                       interpolation=cv2.INTER_AREA)
    ka, da = sift.detectAndCompute(a_img, None)
    kb, db = sift.detectAndCompute(b_img, None)
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < .7 * n.distance]
    a = np.float32([ka[m.queryIdx].pt for m in good])
    b = np.float32([kb[m.trainIdx].pt for m in good])
    out = {"grid": size, "matches": len(good)}
    if len(good) < 8:
        return out
    sim, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=2)
    out["similarity"] = {"matrix": np.round(sim, 4).tolist(), "inliers": int(inl.sum())}
    sim6, inl6 = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=6)
    out["similarity_6px"] = {"matrix": np.round(sim6, 4).tolist(), "inliers": int(inl6.sum())}
    hom, inlh = cv2.findHomography(a, b, cv2.RANSAC, 2)
    if hom is not None:
        out["homography"] = {"matrix": np.round(hom, 5).tolist(), "inliers": int(inlh.sum())}
    # Radial check: residual of the 6px similarity as a function of distance from centre.
    pred = a @ sim6[:, :2].T + sim6[:, 2]
    err = np.linalg.norm(pred - b, axis=1)
    r = np.linalg.norm(b - np.array(size) / 2, axis=1) / (max(size) / 2)
    out["residual_px_by_radius"] = {f"{lo:.1f}-{hi:.1f}": round(float(np.median(err[(r >= lo) & (r < hi)])), 2)
                                    for lo, hi in ((0, .3), (.3, .6), (.6, .9), (.9, 2)) if ((r >= lo) & (r < hi)).any()}
    return out


def main(raw_dir, jobs_dir, out_json):
    report = {}
    for record in sorted(Path(jobs_dir).rglob("image.json")):
        data = json.loads(record.read_text())
        raw = Path(raw_dir) / Path(data["source_context"]["original"]).name
        entry = {"raw": raw.name}
        try:
            camera = embedded_camera_jpeg("exiftool", raw)
        except AlignmentError as exc:
            entry["camera"] = str(exc)
            report[raw.stem] = entry
            continue
        master = tifffile.imread(record.with_name("image.tif"))
        entry["camera_size"] = list(camera.shape[1::-1])
        entry["master_size"] = list(master.shape[1::-1])
        entry["aspect_camera_over_master"] = round(camera.shape[1] * master.shape[0] / (camera.shape[0] * master.shape[1]), 4)
        try:
            entry["align_camera"] = {k: v for k, v in align_camera(camera, master)[1].items() if k != "camera_to_master"}
        except AlignmentError as exc:
            entry["align_camera"] = str(exc)
        try:
            entry["fit"] = fit(camera, master) if abs(entry["aspect_camera_over_master"] - 1) <= .01 else \
                fit(cv2.resize(camera, master.shape[1::-1][:2]), master)
        except cv2.error as exc:
            entry["fit"] = str(exc)
        report[raw.stem] = entry
        print(raw.stem, json.dumps(entry)[:300], flush=True)
    Path(out_json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
