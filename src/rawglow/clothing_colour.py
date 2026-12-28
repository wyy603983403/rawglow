"""Limit the rich look's clothing chroma using the registered camera JPEG."""
from __future__ import annotations

import io
import subprocess

import cv2
import numpy as np

from .look import STRIP, _smooth, _to_lab, _to_linear, srgb_decode, srgb_encode
from .people_colour import OVAL_POLICY, camera_skin_pixels, face_oval
from .scene_sky import PERSON

POLICY = "camera-jpeg-clothing-chroma-v1"
VIVID_POLICY = "camera-jpeg-vivid-clothing-chroma-v1"
CAMERA_CUTOFF = 0.06
MAX_RATIO = 1.30
VIVID_MAX_RATIO = 1.20
# A black-and-white camera JPEG (film simulations such as ACROS, "Monochrome" picture
# styles) carries no colour to compare with. JPEG stores such previews with neutral
# chroma, so even its most colourful pixels stay within this OKLab distance of grey.
MONOCHROME_CHROMA = 0.008
# OKLab hue in degrees. Skin and lips lie between the middle two; the outer two end the fade.
WARM_HUES = (-45, -20, 90, 110)
WARM_BLUR = 0.02  # of the face width; judges the colour of an area, not of its noise


class AlignmentError(ValueError):
    """The photograph and its camera reference could not be matched safely."""


def embedded_camera_jpeg(binary, raw_path):
    """Read an oriented sRGB camera preview without changing the RAW."""
    from PIL import Image, ImageCms, ImageOps

    transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}
    try:
        for tag in ("-PreviewImage", "-JpgFromRaw"):
            data = subprocess.run([binary, "-b", tag, str(raw_path)], check=True,
                                  capture_output=True, timeout=30).stdout
            if data:
                break
        if not data:
            raise AlignmentError("RAW has no embedded camera JPEG")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                raise AlignmentError("embedded camera preview is not a JPEG")
            embedded_orientation = image.getexif().get(274, 1)
            icc = image.info.get("icc_profile")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        if embedded_orientation == 1:
            orientation = subprocess.run([binary, "-s3", "-n", "-IFD0:Orientation", str(raw_path)],
                                         check=True, capture_output=True, timeout=30).stdout.strip()
            transform = transforms.get(int(orientation)) if orientation else None
            if transform is not None:
                rgb = rgb.transpose(transform)
        if icc:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
        rgb = trim_black_border(np.asarray(rgb))
        if is_monochrome(rgb):
            raise AlignmentError("embedded camera JPEG is black and white, not a colour reference")
        return rgb
    except AlignmentError:
        raise
    except (subprocess.SubprocessError, ImageCms.PyCMSError, OSError, ValueError) as exc:
        raise AlignmentError(f"embedded camera JPEG could not be read ({type(exc).__name__})") from exc

def trim_black_border(rgb, level=16, share=.005):
    """Drop black letterbox bands some phones (Pixel 6) put around the preview.

    A band is an edge row or column with under 0.5% of pixels above ``level``.
    Trimming a genuinely black edge of the scene is harmless: registration fits
    the remaining preview, and master pixels outside it are marked invalid.
    """
    bright = rgb.max(axis=2) > level
    rows = np.flatnonzero(bright.mean(axis=1) >= share)
    cols = np.flatnonzero(bright.mean(axis=0) >= share)
    if not len(rows) or not len(cols):
        return rgb
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    if (bottom - top) * 2 < rgb.shape[0] or (right - left) * 2 < rgb.shape[1]:
        return rgb
    return rgb[top:bottom, left:right]


def is_monochrome(rgb):
    """True when even the most colourful 1% of a (subsampled) sRGB image is grey."""
    step = max(1, max(rgb.shape[:2]) // 512)
    chroma = np.linalg.norm(oklab(rgb[::step, ::step].reshape(-1, 3), 255)[:, 1:], axis=1)
    return float(np.quantile(chroma, .99)) < MONOCHROME_CHROMA


def _resize_matrix(source, destination):
    sx, sy = np.array(destination, dtype=np.float64) / source
    return np.array(((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)))


# The camera preview may frame the scene a little differently from darktable's
# master (in-camera distortion correction, 16:9 previews of a 3:2 frame) and is
# often small (640 px). A clean similarity fit within these bounds is accepted;
# master pixels outside the preview's footprint are marked invalid downstream.
MAX_SCALE_DIFF = 0.12
MAX_ROTATION = 0.01
MIN_COVERAGE = 0.75
# Master pixels this close (as a fraction of the preview's long edge) outside the
# preview still compare with its nearest edge pixel. Without this the thin border
# a slightly narrower preview leaves (or the bands of a 16:9 preview of a 3:2
# frame) would keep the unguarded colour and show as a seam.
EDGE_MARGIN = 0.06
EDGE_POLICY = "camera-preview-edge-margin-v1"


ALIGN_POLICY = "camera-preview-similarity-restarts-v2"
ALIGN_RESTARTS = 16
STRAIGHTEN_POLICY = "camera-preview-radial-straighten-v1"
STRAIGHTEN_LANDMARKS = 40
# Largest error of the plain fit, as a fraction of the long edge: below the first the camera
# JPEG is left alone, above the second the fit is not believed.
STRAIGHTEN_SHIFT = (0.001, 0.05)


def _similarity(source, target):
    """Least-squares rotation, uniform scale and shift from ``source`` to ``target``."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    x, y = source - source_mean, target - target_mean
    spread = max(float((x * x).sum()), 1e-12)
    p = float((x * y).sum()) / spread
    q = float((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum()) / spread
    linear = np.array([[p, -q], [q, p]])
    return np.column_stack((linear, target_mean - linear @ source_mean))


def _fit_landmarks(source, target, threshold):
    """The similarity most landmarks agree with, and how many do.

    One RANSAC run stops at the first fit that looks good enough. With lens correction or
    motion blur between the pictures, how many landmarks agree with it then depends on the
    order they came in, and a good photograph sometimes fell under the acceptance limit.
    Each of several fixed orders is therefore refitted to its own inliers until it settles,
    and the best one is kept.
    """
    source, target = source.astype(np.float64), target.astype(np.float64)

    def agreeing(affine):
        return np.linalg.norm(source @ affine[:, :2].T + affine[:, 2] - target, axis=1) <= threshold

    best, most = None, 0
    orders = np.random.default_rng(0)
    for start in range(ALIGN_RESTARTS):
        order = orders.permutation(len(source)) if start else np.arange(len(source))
        affine, _ = cv2.estimateAffinePartial2D(source[order], target[order], maxIters=10000,
                                                confidence=.9999, ransacReprojThreshold=threshold)
        if affine is None:
            continue
        inliers = agreeing(affine)
        for _ in range(20):
            count = int(inliers.sum())
            if count > most:
                best, most = affine, count
            if count < 3:
                break
            affine = _similarity(source[inliers], target[inliers])
            settled, inliers = inliers, agreeing(affine)
            if np.array_equal(settled, inliers):
                break
    return best, most


def _landmarks(camera, master):
    """Matching points of the camera JPEG and the master on a grid of at most 1000 px."""
    h, w = master.shape[:2]
    ch, cw = camera.shape[:2]
    scale = min(1, 1000 / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    # The camera keeps its own aspect ratio, at the master grid's long edge.
    k = max(size) / max(cw, ch)
    camera_size = (max(2, round(cw * k)), max(2, round(ch * k)))
    sift = cv2.SIFT_create(nfeatures=3200)
    try:
        camera_gray = cv2.resize(cv2.cvtColor(camera, cv2.COLOR_RGB2GRAY), camera_size,
                                 interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        master_gray = cv2.resize(cv2.cvtColor((master >> 8).astype(np.uint8), cv2.COLOR_RGB2GRAY),
                                 size, interpolation=cv2.INTER_AREA)
        ka, da = sift.detectAndCompute(camera_gray, None)
        kb, db = sift.detectAndCompute(master_gray, None)
        if da is None or db is None or min(len(da), len(db)) < 20:
            raise AlignmentError("too few alignment landmarks in the camera JPEG or master")
        pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
        good = [a for a, b in pairs if a.distance < .7 * b.distance]
        if len(good) < 20:
            raise AlignmentError("too few matching camera JPEG landmarks")
    except cv2.error as exc:
        raise AlignmentError("camera JPEG registration could not be computed") from exc
    a = np.float64([ka[m.queryIdx].pt for m in good])
    b = np.float64([kb[m.trainIdx].pt for m in good])
    # 3 grid px (0.3% of the frame), or 1.5 preview pixels when the preview is small:
    # motion blur and low light leave clean fits with ~2 px median residuals.
    return a, b, size, camera_size, max(3.0, 1.5 * k)


def straighten_camera(camera, master):
    """Give the camera JPEG the master's lens geometry; return it with a record.

    The camera may correct lens distortion differently from darktable. A similarity then
    fits the middle of the frame but is off by up to 1% near the corners, where one thing's
    colour landed on another: pale ghosts of lamps in a night sky, grey rims on leaves.
    A radial term absorbs that. The JPEG is resampled once, so every later step can keep
    using a similarity. Pictures that already agree, or do not agree clearly, are returned
    as they are.
    """
    record = {"policy": STRAIGHTEN_POLICY, "max_shift": 0.0}
    try:
        source, target, size, camera_size, threshold = _landmarks(camera, master)
    except AlignmentError as exc:
        return camera, {**record, "status": "no_landmarks", "reason": str(exc)}
    plain, agreed = _fit_landmarks(source, target, threshold)
    if plain is None or agreed < 20:
        return camera, {**record, "status": "no_agreement"}

    centre = (np.array(size, np.float64) - 1) / 2
    half = float(np.hypot(*centre))
    offset = target - centre
    radius = np.linalg.norm(offset, axis=1) / half
    columns = np.zeros((2, len(source), 6))
    columns[0, :, 0], columns[0, :, 1], columns[0, :, 2] = source[:, 0], -source[:, 1], 1
    columns[1, :, 0], columns[1, :, 1], columns[1, :, 3] = source[:, 1], source[:, 0], 1
    for axis in (0, 1):
        columns[axis, :, 4] = offset[:, axis] * radius ** 2
        columns[axis, :, 5] = offset[:, axis] * radius ** 4
    # Corner landmarks may be far off the plain fit, so they start with a wide limit.
    inliers = np.linalg.norm(source @ plain[:, :2].T + plain[:, 2] - target, axis=1) <= 10 * threshold
    fit = None
    for _ in range(20):
        if inliers.sum() < STRAIGHTEN_LANDMARKS:
            return camera, {**record, "status": "too_few_landmarks"}
        fit = np.linalg.lstsq(np.concatenate(columns[:, inliers]), target[inliers].T.ravel(), rcond=None)[0]
        settled, inliers = inliers, np.linalg.norm(columns @ fit - target.T, axis=0) <= threshold
        if np.array_equal(settled, inliers):
            break
    count = int(inliers.sum())
    record.update(matches=len(source), plain_inliers=agreed, inliers=count)
    # Both counts carry a little chance, so a hair fewer than the plain fit is still agreement.
    if count < max(STRAIGHTEN_LANDMARKS, .97 * agreed, .65 * len(source)):
        return camera, {**record, "status": "no_agreement"}
    p, q, x, y, k1, k2 = fit
    back = cv2.invertAffineTransform(np.array([[p, -q, x], [q, p, y]]))
    # Beyond the outermost landmarks the bend is not measured: hold it there.
    reach = float(np.quantile(radius[inliers], .98))

    def original(points):
        """Where on the camera grid the picture of these straightened grid points lies.

        Straightened points follow the plain fit, which suits the frame as a whole: the scale
        at its centre would push camera pixels off the edges.
        """
        there = points @ plain[:, :2].T + plain[:, 2]
        out = there - centre
        r2 = np.minimum((out ** 2).sum(axis=-1, keepdims=True) / half ** 2, reach ** 2)
        return (there - out * (k1 * r2 + k2 * r2 ** 2)) @ back[:, :2].T + back[:, 2]

    grid = np.stack(np.meshgrid(np.linspace(0, camera_size[0] - 1, 33),
                                np.linspace(0, camera_size[1] - 1, 33)), axis=-1)
    # How far the plain fit puts things from where the bent one says they are.
    wrong = (original(grid) - grid) @ plain[:, :2].T
    shift = float(np.linalg.norm(wrong, axis=-1).max()) / max(size)
    record.update(max_shift=round(shift, 5), radial=[round(float(k1), 6), round(float(k2), 6)],
                  reach=round(reach, 3))
    if shift < STRAIGHTEN_SHIFT[0]:
        return camera, {**record, "status": "already_straight"}
    if shift > STRAIGHTEN_SHIFT[1]:
        return camera, {**record, "status": "implausible"}

    ch, cw = camera.shape[:2]
    to_grid = _resize_matrix((cw, ch), camera_size)
    straight = np.empty_like(camera)
    for top in range(0, ch, STRIP):
        rows = np.arange(top, min(top + STRIP, ch))
        points = np.stack(np.meshgrid(np.arange(cw), rows), axis=-1) * to_grid.diagonal()[:2] + to_grid[:2, 2]
        points = ((original(points) - to_grid[:2, 2]) / to_grid.diagonal()[:2]).astype(np.float32)
        straight[rows] = cv2.remap(camera, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
    return straight, {**record, "status": "straightened"}


def align_camera(camera, master):
    """Register camera coordinates to the 16-bit master using robust landmarks."""
    h, w = master.shape[:2]
    ch, cw = camera.shape[:2]
    a, b, size, camera_size, threshold = _landmarks(camera, master)
    affine, count = _fit_landmarks(a, b, threshold)
    if affine is None or count < 20 or count / len(a) < .65:
        raise AlignmentError("camera JPEG landmarks do not agree with the master geometry")
    fit_scale = float(np.hypot(affine[0, 0], affine[1, 0]))
    rotation = float(abs(np.arctan2(affine[1, 0], affine[0, 0])))
    if abs(fit_scale - 1) > MAX_SCALE_DIFF or rotation > MAX_ROTATION:
        raise AlignmentError("camera JPEG framing differs too much from the master")
    corners = np.float64([[0, 0], [camera_size[0], 0], [0, camera_size[1]], [camera_size[0], camera_size[1]]])
    mapped = corners @ affine[:, :2].T + affine[:, 2]
    x0, y0 = np.maximum(mapped.min(axis=0), 0)
    x1, y1 = np.minimum(mapped.max(axis=0), size)
    coverage = max(0.0, x1 - x0) * max(0.0, y1 - y0) / (size[0] * size[1])
    if coverage < MIN_COVERAGE:
        raise AlignmentError("camera JPEG covers too little of the master")
    fit = np.vstack((affine, (0, 0, 1)))
    warp = _resize_matrix(size, (w, h)) @ fit @ _resize_matrix((cw, ch), camera_size)
    return warp[:2], {"matches": len(a), "inliers": count, "scale": round(fit_scale, 4),
                      "coverage": round(float(coverage), 4), "camera_to_master": warp[:2].tolist()}


def camera_core_sampler(camera, master):
    """``look._face_lift`` camera check: OKLab camera JPEG pixels of a master region.

    ``camera()`` returns the shared camera JPEG. It is read and aligned to
    ``master`` only on the first call, so photographs without a face to confirm
    pay nothing; afterwards the master is released. Failures raise
    :class:`look.FaceCameraUnavailable` with the reason.
    """
    from .look import FaceCameraUnavailable

    state = {"master": master}

    def sample(y0, y1, x0, x1):
        if "error" in state:
            raise FaceCameraUnavailable(state["error"])
        if "inverse" not in state:
            try:
                jpeg = camera()
                warp, _ = align_camera(jpeg, state.pop("master"))
            except AlignmentError as exc:
                state["error"] = str(exc)
                raise FaceCameraUnavailable(state["error"]) from exc
            state.update(camera=jpeg, inverse=cv2.invertAffineTransform(np.asarray(warp, np.float64)))
        inverse = state["inverse"]
        gx, gy = np.meshgrid(np.linspace(x0, x1 - 1, min(64, x1 - x0)),
                             np.linspace(y0, y1 - 1, min(64, y1 - y0)))
        cx = (inverse[0, 0] * gx + inverse[0, 1] * gy + inverse[0, 2]).astype(np.float32)
        cy = (inverse[1, 0] * gx + inverse[1, 1] * gy + inverse[1, 2]).astype(np.float32)
        pixels = cv2.remap(state["camera"], cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return oklab(pixels, 255)

    return sample


def oklab(rgb, levels):
    return _to_lab(srgb_decode(rgb.astype(np.float32) / levels))


def in_gamut_linear(lab):
    """Reduce chroma at constant OKLab lightness and hue if a colour is out of gamut."""
    linear = _to_linear(lab)
    bad = ((linear < 0) | (linear > 1)).any(axis=1)
    if bad.any():
        trial = lab[bad]
        chroma = trial[:, 1:].copy()
        lower = np.zeros(len(trial), np.float32)
        upper = np.ones(len(trial), np.float32)
        for _ in range(12):
            middle = (lower + upper) * 0.5
            trial[:, 1:] = chroma * middle[:, None]
            rgb = _to_linear(trial)
            inside = ((rgb >= 0) & (rgb <= 1)).all(axis=1)
            lower = np.where(inside, middle, lower)
            upper = np.where(inside, upper, middle)
        trial[:, 1:] = chroma * lower[:, None]
        linear[bad] = _to_linear(trial)
    return linear


def camera_valid(camera_shape, matrix, size):
    """Master pixels inside the warped preview, widened by EDGE_MARGIN."""
    ch, cw = camera_shape[:2]
    m = round(EDGE_MARGIN * max(ch, cw))
    padded = (np.vstack((np.asarray(matrix, np.float64), (0, 0, 1)))
              @ np.float64([[1, 0, -m], [0, 1, -m], [0, 0, 1]]))[:2]
    return cv2.warpAffine(np.ones((ch + 2 * m, cw + 2 * m), np.uint8), padded, size,
                          flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)


def camera_rgb_strip(camera, warp, width, top, bottom):
    matrix = warp.copy()
    matrix[1, 2] -= top
    rgb = cv2.warpAffine(camera, matrix, (width, bottom - top), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return rgb, camera_valid(camera.shape, matrix, (width, bottom - top))


def camera_chroma_strip(camera, warp, width, top, bottom):
    rgb, valid = camera_rgb_strip(camera, warp, width, top, bottom)
    ab = oklab(rgb, 255)[..., 1:]
    return np.hypot(ab[..., 0], ab[..., 1]), valid


def person_support(labels, shape):
    height, width = shape[:2]
    return cv2.resize((labels == PERSON).astype(np.uint8), (width, height),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def warm_face(master, faces):
    """1 where the look's own colour stays: skin and lips inside the oval of a face.

    Backlit faces are nearly grey in the camera JPEG, so its limit would drain
    them. Hair, clothing and blue rims in the same box follow the limit.
    """
    keep = np.zeros(master.shape[:2], np.float32)
    for face in faces:
        region, oval = face_oval(master.shape, face)
        if not oval.size:
            continue
        ab = cv2.GaussianBlur(oklab(master[region], 65535)[..., 1:], (0, 0), max(2.0, WARM_BLUR * float(face["w"])))
        hue = (np.degrees(np.arctan2(ab[..., 1], ab[..., 0])) + 90) % 360 - 90
        a, b, c, d = WARM_HUES
        keep[region] = np.maximum(keep[region], oval * _smooth(a, b, hue) * (1 - _smooth(c, d, hue)))
    return keep


def finish_clothing(master, labels, faces, reference):
    """Update only eligible 16-bit pixels in place, with a recorded N3b fallback."""
    vivid_audit = {"policy": VIVID_POLICY, "max_camera_ratio": VIVID_MAX_RATIO,
                  "eligible_pixels": 0, "changed_pixels": 0}
    audit = {"policy": POLICY, "face_policy": OVAL_POLICY,
             "camera_cutoff_oklab": CAMERA_CUTOFF, "max_camera_ratio": MAX_RATIO,
             "vivid_clothing": vivid_audit}
    if not np.any(labels == PERSON):
        return {**audit, "status": "no_person", "changed_pixels": 0}
    try:
        camera = reference()
        warp, alignment = align_camera(camera, master)
    except AlignmentError as exc:
        return {**audit, "status": "fallback_n3b", "reason": str(exc), "changed_pixels": 0}

    height, width = master.shape[:2]
    keep = warm_face(master, faces)
    support = person_support(labels, master.shape) & (keep < 1)
    eligible = changed = 0
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        person = support[top:bottom]
        if not person.any():
            continue
        camera_rgb, valid = camera_rgb_strip(camera, warp, width, top, bottom)
        rows, cols = np.nonzero(person & valid)
        camera_lab = oklab(camera_rgb, 255)[rows, cols]
        camera_c = np.hypot(camera_lab[:, 1], camera_lab[:, 2])
        vivid = camera_c >= CAMERA_CUTOFF
        allowed = ~vivid | ~camera_skin_pixels(camera_lab)
        rows, cols, camera_c, vivid = rows[allowed], cols[allowed], camera_c[allowed], vivid[allowed]
        eligible += int(np.count_nonzero(~vivid))
        vivid_audit["eligible_pixels"] += int(np.count_nonzero(vivid))
        block = master[top:bottom]
        original = block[rows, cols]
        lab = oklab(original, 65535)
        amount = np.hypot(lab[:, 1], lab[:, 2])
        cap = MAX_RATIO * camera_c
        cap[vivid] = VIVID_MAX_RATIO * camera_c[vivid]
        cap += keep[top:bottom][rows, cols] * np.maximum(amount - cap, 0)
        over = amount > cap
        # A small margin absorbs the 16-bit RGB re-encoding error.
        corrected = lab[over]
        corrected[:, 1:] *= (np.maximum(0, cap[over] - 0.00002) / amount[over])[:, None]
        linear = _to_linear(corrected)
        vivid_over = vivid[over]
        out_of_gamut = vivid_over & ((linear < 0) | (linear > 1)).any(axis=1)
        if out_of_gamut.any():
            linear[out_of_gamut] = in_gamut_linear(corrected[out_of_gamut])
        rgb = np.rint(srgb_encode(linear) * 65535).astype(np.uint16)
        block[rows[over], cols[over]] = rgb
        touched = np.any(rgb != original[over], axis=1)
        changed += int(np.count_nonzero(touched & ~vivid_over))
        vivid_audit["changed_pixels"] += int(np.count_nonzero(touched & vivid_over))
    return {**audit, **alignment, "status": "applied", "eligible_pixels": eligible, "changed_pixels": changed}
