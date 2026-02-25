"""
camera.calibrate
================
Multi-camera calibration using a **CalibFX ArUco calibration cube**.

The CalibFX cube has ArUco 6x6 markers (``DICT_6X6_1000``) on five faces:

- **Front (+Z):**  3x3 grid  -- IDs 615-623  -- marker 71.1 mm
- **Back  (-Z):**  3x3 grid  -- IDs 602-610  -- marker 71.1 mm
  (ID 602, top-left, has the CalibFX logo instead of a marker)
- **Right (+X):**  2x2 grid  -- IDs 611-614  -- marker 106.7 mm
- **Left  (-X):**  2x2 grid  -- IDs 624-627  -- marker 106.7 mm
- **Top   (+Y):**  1 marker  -- ID  628      -- marker 213.4 mm
- **Bottom (-Y):** no markers

Reference cube edge: **440 mm**.  All marker sizes scale proportionally
if ``cube_size`` is changed.

Total: 27 grid positions, 26 detectable markers
(back-face ID 602 is the CalibFX logo and will not be detected).

Protocol
--------
1. **Intrinsic pass** -- show the cube to each camera from many angles so
   that at least one face is visible per frame.  15-25 frames per camera.
2. **Extrinsic pass** -- place the cube so ALL cameras can see at least one
   face simultaneously.  5-15 synchronised captures.
3. ``calibrateCamera`` + ``stereoCalibrate`` produce intrinsics & extrinsics.
4. Output is saved as ``calibration.npz``.

Cube geometry
-------------
The cube is axis-aligned with its centre at the origin.  Face normals
point outward at +/-L/2 along each axis.  Marker corners follow standard
ArUco order (TL, TR, BR, BL) when viewed from **outside** the cube.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .calibration import CalibrationData, CameraCalibration

logger = logging.getLogger(__name__)

# ---- ArUco dictionary (CalibFX uses 6x6 markers, IDs 602-628) ----------
ARUCO_DICT = cv2.aruco.DICT_6X6_1000

# ---- Face identifiers ---------------------------------------------------
FACE_BACK  = 0    # -Z
FACE_RIGHT = 1    # +X
FACE_FRONT = 2    # +Z
FACE_LEFT  = 3    # -X
FACE_TOP   = 4    # +Y

FACE_NAMES: Dict[int, str] = {
    FACE_BACK:  "Back",
    FACE_RIGHT: "Right",
    FACE_FRONT: "Front",
    FACE_LEFT:  "Left",
    FACE_TOP:   "Top",
}

# ---- CalibFX cube layout -----------------------------------------------
#  (rows, cols, first_marker_id, marker_size_mm at 440 mm cube)
FACE_LAYOUT: Dict[int, Tuple[int, int, int, float]] = {
    FACE_BACK:  (3, 3, 602, 71.1),    # IDs 602-610 (602 = logo)
    FACE_RIGHT: (2, 2, 611, 106.7),   # IDs 611-614
    FACE_FRONT: (3, 3, 615, 71.1),    # IDs 615-623
    FACE_LEFT:  (2, 2, 624, 106.7),   # IDs 624-627
    FACE_TOP:   (1, 1, 628, 213.4),   # ID  628
}

_REF_CUBE_MM = 440.0   # reference edge length that marker sizes are based on

# ---- Build lookup tables ------------------------------------------------
MARKER_FACE: Dict[int, int] = {}
for _fid, (_rows, _cols, _sid, _ms) in FACE_LAYOUT.items():
    for _i in range(_rows * _cols):
        MARKER_FACE[_sid + _i] = _fid

TOTAL_MARKERS = len(MARKER_FACE)        # 27 grid positions
VALID_IDS     = set(MARKER_FACE.keys())  # {602..628}

# CalibFX logo replaces this marker on the Back face (won't be detected)
LOGO_MARKER_ID = 602

# ---- Defaults -----------------------------------------------------------
DEFAULT_CUBE_SIZE = 0.440               # 440 mm edge (metres)

MIN_INTRINSIC_FRAMES     = 10
DESIRED_INTRINSIC_FRAMES = 20
MIN_EXTRINSIC_FRAMES     = 5
DESIRED_EXTRINSIC_FRAMES = 15


# =========================================================================
#  Cube 3-D geometry
# =========================================================================

def _face_to_3d(
    face_id: int, u: float, v: float, h: float,
) -> Tuple[float, float, float]:
    """Map face-local (u, v) to world 3-D.

    *u* runs left-to-right, *v* runs bottom-to-top when viewing the face
    from **outside** the cube.  *h* = cube_size / 2.
    """
    if face_id == FACE_FRONT:   return ( u,  v,  h)
    if face_id == FACE_BACK:    return (-u,  v, -h)
    if face_id == FACE_LEFT:    return (-h,  v,  u)
    if face_id == FACE_RIGHT:   return ( h,  v, -u)
    if face_id == FACE_TOP:     return ( u,  h, -v)
    raise ValueError(f"Unknown face_id: {face_id}")


def cube_marker_corners_3d(
    cube_size: float = DEFAULT_CUBE_SIZE,
) -> Dict[int, np.ndarray]:
    """
    Return the 4 outer corners of every ArUco marker on the CalibFX cube
    in a shared world frame.

    Marker sizes are taken from the CalibFX specifications and scale
    proportionally with *cube_size* (default 0.44 m).

    Returns ``{marker_id: (4, 3) float32}`` -- corners in standard ArUco
    order (TL, TR, BR, BL when viewing the face from outside).
    """
    h = cube_size / 2.0
    corners: Dict[int, np.ndarray] = {}

    for face_id, (rows, cols, id_start, ref_mm) in FACE_LAYOUT.items():
        marker_size = (ref_mm / _REF_CUBE_MM) * cube_size
        ms2 = marker_size / 2.0

        # Even spacing: gaps between markers and edge margins are equal
        #   N markers + (N+1) gaps = cube_size
        spacer_h = (cube_size - cols * marker_size) / (cols + 1)
        spacer_v = (cube_size - rows * marker_size) / (rows + 1)

        for r in range(rows):
            for c in range(cols):
                mid = id_start + r * cols + c
                u_cen = -cube_size / 2.0 + spacer_h * (c + 1) + marker_size * (c + 0.5)
                v_cen =  cube_size / 2.0 - spacer_v * (r + 1) - marker_size * (r + 0.5)

                corners[mid] = np.array([
                    _face_to_3d(face_id, u_cen - ms2, v_cen + ms2, h),  # TL
                    _face_to_3d(face_id, u_cen + ms2, v_cen + ms2, h),  # TR
                    _face_to_3d(face_id, u_cen + ms2, v_cen - ms2, h),  # BR
                    _face_to_3d(face_id, u_cen - ms2, v_cen - ms2, h),  # BL
                ], dtype=np.float32)

    return corners


# Pre-compute once for the default cube
_DEFAULT_CORNERS_3D = cube_marker_corners_3d()


# =========================================================================
#  Detection helpers
# =========================================================================

def _get_detector():
    """Return a permissive ArUco detector tuned for the CalibFX cube.

    The CalibFX cube has an acrylic cover that causes glare and reflections,
    so we use wide adaptive-threshold ranges and permissive corner settings.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()

    # Wider adaptive threshold sweep for uneven lighting / reflections
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.adaptiveThreshConstant = 7

    # Allow very small and very large markers in the image
    params.minMarkerPerimeterRate = 0.01
    params.maxMarkerPerimeterRate = 4.0

    # Be generous in quadrilateral approximation
    params.polygonalApproxAccuracyRate = 0.05

    # Lower the bar for Otsu threshold in the identification step
    params.minOtsuStdDev = 3.0

    # Relax perspective-removal cell margin (helps with acrylic distortion)
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2

    # Allow more error bits for noisy/reflective markers
    params.errorCorrectionRate = 0.9

    # Try detecting inverted markers (white-on-black or lighting quirks)
    params.detectInvertedMarker = True

    # Sub-pixel corner refinement
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementMinAccuracy = 0.01
    params.cornerRefinementMaxIterations = 50

    return cv2.aruco.ArucoDetector(aruco_dict, params)


# We cache two detectors: default and a more aggressive CLAHE-based fallback
_DETECTOR = None
_CLAHE = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = _get_detector()
    return _DETECTOR


def _clahe():
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return _CLAHE


def _preprocess_variants(gray: np.ndarray) -> List[np.ndarray]:
    """Return multiple preprocessed versions of *gray* for robust detection.

    The CalibFX cube's acrylic cover creates glare, so we try:
    1. Raw grayscale
    2. CLAHE-enhanced
    3. Bilateral-filtered + CLAHE  (removes reflection noise)
    """
    variants = [gray]

    # CLAHE equalization
    clahe_img = _clahe().apply(gray)
    variants.append(clahe_img)

    # Bilateral filter (edge-preserving denoise) + CLAHE
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)
    variants.append(_clahe().apply(blurred))

    return variants


def detect_cube_markers(
    image: np.ndarray,
) -> Optional[Dict[int, np.ndarray]]:
    """
    Detect ArUco markers belonging to the CalibFX cube.

    Tries multiple preprocessing variants (raw, CLAHE, bilateral+CLAHE) to
    handle the acrylic cover's glare and reflections.  Results from all
    variants are merged, keeping earlier (better-quality) detections.

    Returns ``{marker_id: (4, 2) float32 corner pixels}`` for every cube
    marker found, or ``None`` if none are detected.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    det = _detector()

    result: Dict[int, np.ndarray] = {}
    for variant in _preprocess_variants(gray):
        corners_list, ids, _ = det.detectMarkers(variant)
        if ids is None or len(ids) == 0:
            continue
        for i, mid in enumerate(ids.flatten()):
            mid_int = int(mid)
            if mid_int in VALID_IDS and mid_int not in result:
                result[mid_int] = corners_list[i].reshape(4, 2).astype(np.float32)

    if result:
        logger.debug("Detected %d CalibFX markers: %s",
                      len(result), sorted(result.keys()))
    return result if result else None


def draw_cube_markers(
    image: np.ndarray,
    detections: Dict[int, np.ndarray],
    found: bool = True,
) -> np.ndarray:
    """Draw detected cube markers on a copy of *image*."""
    vis = image.copy()
    for mid, corners in detections.items():
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 100), 2, cv2.LINE_AA)
        cx, cy = corners.mean(axis=0).astype(int)
        face_id = MARKER_FACE.get(mid)
        fname = FACE_NAMES.get(face_id, "?") if face_id is not None else "?"
        cv2.putText(vis, f"{mid}({fname})", (cx - 20, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 60), 1,
                    cv2.LINE_AA)
    return vis


# =========================================================================
#  Debug / diagnostic visualisation
# =========================================================================

_VARIANT_LABELS = ["Raw", "CLAHE", "Bilateral+CLAHE"]


def detect_cube_markers_debug(
    image: np.ndarray,
) -> Tuple[Optional[Dict[int, np.ndarray]], np.ndarray]:
    """Run detection and return a debug composite image.

    Returns
    -------
    detections : dict or None
        Same as :func:`detect_cube_markers`.
    debug_image : np.ndarray
        A BGR image showing each preprocessing variant side-by-side with
        detected markers drawn in green and rejected candidates in red.
        A summary banner is drawn at the bottom of each panel.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    det = _detector()
    variants = _preprocess_variants(gray)

    merged: Dict[int, np.ndarray] = {}
    panels: List[np.ndarray] = []

    for idx, variant in enumerate(variants):
        corners_list, ids, rejected = det.detectMarkers(variant)

        # Collect valid detections into merged result
        panel_ids: List[int] = []
        if ids is not None and len(ids) > 0:
            for i, mid in enumerate(ids.flatten()):
                mid_int = int(mid)
                panel_ids.append(mid_int)
                if mid_int in VALID_IDS and mid_int not in merged:
                    merged[mid_int] = corners_list[i].reshape(4, 2).astype(np.float32)

        # Build a BGR panel from this variant
        panel_bgr = cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR)

        # Draw rejected candidates in red
        n_rejected = 0
        if rejected is not None:
            n_rejected = len(rejected)
            for rej in rejected:
                pts = rej.reshape(-1, 1, 2).astype(np.int32)
                cv2.polylines(panel_bgr, [pts], True, (0, 0, 200), 1, cv2.LINE_AA)

        # Draw valid detections in green
        n_valid = 0
        if ids is not None and len(ids) > 0:
            for i, mid in enumerate(ids.flatten()):
                mid_int = int(mid)
                pts = corners_list[i].reshape(-1, 1, 2).astype(np.int32)
                in_cube = mid_int in VALID_IDS
                colour = (0, 255, 100) if in_cube else (0, 180, 255)
                cv2.polylines(panel_bgr, [pts], True, colour, 2, cv2.LINE_AA)
                cx, cy = corners_list[i].reshape(4, 2).mean(axis=0).astype(int)
                label = str(mid_int)
                if in_cube:
                    n_valid += 1
                    face_id = MARKER_FACE.get(mid_int)
                    fname = FACE_NAMES.get(face_id, "?") if face_id is not None else "?"
                    label = f"{mid_int}({fname})"
                cv2.putText(panel_bgr, label, (cx - 20, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)

        # Banner at top of panel
        lbl = _VARIANT_LABELS[idx] if idx < len(_VARIANT_LABELS) else f"Variant {idx}"
        banner = f"{lbl}  |  valid: {n_valid}  rej: {n_rejected}"
        cv2.rectangle(panel_bgr, (0, 0), (panel_bgr.shape[1], 28), (30, 30, 30), -1)
        cv2.putText(panel_bgr, banner, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        panels.append(panel_bgr)

    # Resize all panels to same height before concatenating
    target_h = panels[0].shape[0]
    resized = []
    for p in panels:
        if p.shape[0] != target_h:
            scale = target_h / p.shape[0]
            p = cv2.resize(p, (int(p.shape[1] * scale), target_h))
        resized.append(p)

    debug_image = np.hstack(resized)

    # Add merged summary at the bottom
    summary = f"MERGED: {len(merged)} cube markers  |  IDs: {sorted(merged.keys())}"
    cv2.rectangle(debug_image,
                  (0, debug_image.shape[0] - 30),
                  (debug_image.shape[1], debug_image.shape[0]),
                  (30, 30, 30), -1)
    cv2.putText(debug_image, summary, (8, debug_image.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1, cv2.LINE_AA)

    detections = merged if merged else None
    return detections, debug_image


def diagnose_dictionary(
    image: np.ndarray,
) -> Tuple[str, np.ndarray]:
    """Try **every** OpenCV ArUco dictionary on *image* and report results.

    Useful when markers are being rejected — this reveals which dictionary
    (if any) successfully decodes the markers in the frame.

    Returns
    -------
    report : str
        Human-readable text report.
    debug_image : np.ndarray
        BGR image showing the best-matching dictionary's detections.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # All built-in ArUco / AprilTag dictionaries
    dict_names = [
        ("DICT_4X4_50",        cv2.aruco.DICT_4X4_50),
        ("DICT_4X4_100",       cv2.aruco.DICT_4X4_100),
        ("DICT_4X4_250",       cv2.aruco.DICT_4X4_250),
        ("DICT_4X4_1000",      cv2.aruco.DICT_4X4_1000),
        ("DICT_5X5_50",        cv2.aruco.DICT_5X5_50),
        ("DICT_5X5_100",       cv2.aruco.DICT_5X5_100),
        ("DICT_5X5_250",       cv2.aruco.DICT_5X5_250),
        ("DICT_5X5_1000",      cv2.aruco.DICT_5X5_1000),
        ("DICT_6X6_50",        cv2.aruco.DICT_6X6_50),
        ("DICT_6X6_100",       cv2.aruco.DICT_6X6_100),
        ("DICT_6X6_250",       cv2.aruco.DICT_6X6_250),
        ("DICT_6X6_1000",      cv2.aruco.DICT_6X6_1000),
        ("DICT_7X7_50",        cv2.aruco.DICT_7X7_50),
        ("DICT_7X7_100",       cv2.aruco.DICT_7X7_100),
        ("DICT_7X7_250",       cv2.aruco.DICT_7X7_250),
        ("DICT_7X7_1000",      cv2.aruco.DICT_7X7_1000),
        ("DICT_ARUCO_ORIGINAL", cv2.aruco.DICT_ARUCO_ORIGINAL),
    ]
    # AprilTag dicts (may not exist in all OpenCV builds)
    for name in ("DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9",
                 "DICT_APRILTAG_36h10", "DICT_APRILTAG_36h11"):
        val = getattr(cv2.aruco, name, None)
        if val is not None:
            dict_names.append((name, val))

    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.01
    params.maxMarkerPerimeterRate = 4.0
    params.polygonalApproxAccuracyRate = 0.05
    params.minOtsuStdDev = 3.0
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2
    params.errorCorrectionRate = 0.9
    params.detectInvertedMarker = True
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    # Pre-process with CLAHE for best results
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    variants = [gray, clahe.apply(gray)]

    lines: List[str] = ["=" * 60, "ArUco Dictionary Diagnostic Report", "=" * 60]
    best_name = ""
    best_count = 0
    best_ids: List[int] = []
    best_corners = []
    best_all_ids = []

    for dname, did in dict_names:
        aruco_dict = cv2.aruco.getPredefinedDictionary(did)
        det = cv2.aruco.ArucoDetector(aruco_dict, params)

        all_ids_set: set = set()
        all_corners_map: dict = {}
        total_rejected = 0

        for variant in variants:
            corners_list, ids, rejected = det.detectMarkers(variant)
            total_rejected += len(rejected) if rejected else 0
            if ids is not None and len(ids) > 0:
                for i, mid in enumerate(ids.flatten()):
                    mid_int = int(mid)
                    if mid_int not in all_ids_set:
                        all_ids_set.add(mid_int)
                        all_corners_map[mid_int] = corners_list[i]

        n_found = len(all_ids_set)
        if n_found > 0:
            id_list = sorted(all_ids_set)
            lines.append(f"  ** {dname:30s}  found={n_found:3d}  rej={total_rejected:3d}  IDs={id_list}")
            if n_found > best_count:
                best_count = n_found
                best_name = dname
                best_ids = id_list
                best_corners = [(mid, all_corners_map[mid]) for mid in id_list]
        else:
            lines.append(f"     {dname:30s}  found=  0  rej={total_rejected:3d}")

    lines.append("")
    if best_count > 0:
        lines.append(f"BEST MATCH: {best_name} with {best_count} markers")
        lines.append(f"IDs: {best_ids}")
    else:
        lines.append("NO MARKERS DETECTED WITH ANY DICTIONARY")
    lines.append("=" * 60)

    report = "\n".join(lines)
    logger.info(report)

    # Build debug image with the best-matching results
    debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for mid, corners in best_corners:
        pts = corners.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(debug_img, [pts], True, (0, 255, 100), 2, cv2.LINE_AA)
        cx, cy = corners.reshape(4, 2).mean(axis=0).astype(int)
        cv2.putText(debug_img, str(mid), (cx - 15, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 60), 1, cv2.LINE_AA)

    # Overlay summary text
    cv2.rectangle(debug_img, (0, 0), (debug_img.shape[1], 30), (30, 30, 30), -1)
    summary = f"Best: {best_name} ({best_count} markers)" if best_count else "No markers found with any dictionary"
    cv2.putText(debug_img, summary, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1, cv2.LINE_AA)

    return report, debug_img


# =========================================================================
#  Build obj/img point arrays from detections
# =========================================================================

def _gather_points(
    detections: Dict[int, np.ndarray],
    cube_corners_3d: Dict[int, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    From a single image's marker detections, return matched
    ``(obj_points (N,3), img_points (N,2))`` arrays.
    """
    obj: List[np.ndarray] = []
    img: List[np.ndarray] = []
    for mid, px in detections.items():
        if mid in cube_corners_3d:
            obj.append(cube_corners_3d[mid])
            img.append(px)
    if not obj:
        return np.empty((0, 3), np.float32), np.empty((0, 2), np.float32)
    return (
        np.vstack(obj).astype(np.float32),
        np.vstack(img).astype(np.float32),
    )


# =========================================================================
#  Per-camera intrinsic calibration
# =========================================================================

@dataclass
class IntrinsicResult:
    """Result of a single camera's intrinsic calibration."""
    cam_id: int
    K: np.ndarray
    dist: np.ndarray
    rms: float
    num_frames: int
    image_size: Tuple[int, int]


def calibrate_intrinsics(
    cam_id: int,
    images: List[np.ndarray],
    cube_size: float = DEFAULT_CUBE_SIZE,
) -> Optional[IntrinsicResult]:
    """
    Compute intrinsic matrix for one camera from images of the CalibFX cube.
    """
    c3d = cube_marker_corners_3d(cube_size)
    all_obj: List[np.ndarray] = []
    all_img: List[np.ndarray] = []

    for frame in images:
        det = detect_cube_markers(frame)
        if det is None:
            continue
        obj, imgp = _gather_points(det, c3d)
        if len(obj) >= 4:
            all_obj.append(obj)
            all_img.append(imgp.reshape(-1, 1, 2))

    if len(all_obj) < MIN_INTRINSIC_FRAMES:
        logger.warning(
            "Camera %d: only %d valid frames (need %d) -- skipping",
            cam_id, len(all_obj), MIN_INTRINSIC_FRAMES,
        )
        return None

    h, w = images[0].shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(
        all_obj, all_img, (w, h), None, None,
    )
    logger.info(
        "Camera %d intrinsic calibration: RMS=%.4f, %d frames",
        cam_id, rms, len(all_obj),
    )
    return IntrinsicResult(
        cam_id=cam_id, K=K, dist=dist.flatten(),
        rms=rms, num_frames=len(all_obj), image_size=(w, h),
    )


# =========================================================================
#  Stereo / multi-camera extrinsic calibration
# =========================================================================

@dataclass
class ExtrinsicResult:
    """Extrinsic calibration for all cameras relative to camera 0."""
    cameras: Dict[int, CameraCalibration] = field(default_factory=dict)
    rms_per_pair: Dict[Tuple[int, int], float] = field(default_factory=dict)


def calibrate_extrinsics(
    intrinsics: Dict[int, IntrinsicResult],
    sync_frames: List[Dict[int, np.ndarray]],
    cube_size: float = DEFAULT_CUBE_SIZE,
) -> Optional[ExtrinsicResult]:
    """
    Compute extrinsic poses for all cameras using synchronised cube images.
    Camera 0 (first in *intrinsics*) is world origin.
    """
    cam_ids = sorted(intrinsics.keys())
    if len(cam_ids) < 2:
        logger.error("Need at least 2 cameras for extrinsic calibration")
        return None

    c3d = cube_marker_corners_3d(cube_size)
    ref_id = cam_ids[0]
    result = ExtrinsicResult()

    ref_intr = intrinsics[ref_id]
    result.cameras[ref_id] = CameraCalibration(
        cam_id=ref_id, K=ref_intr.K, dist=ref_intr.dist,
        R=np.eye(3), T=np.zeros(3),
    )

    for cid in cam_ids:
        if cid == ref_id:
            continue

        obj_list: List[np.ndarray] = []
        pts_ref: List[np.ndarray] = []
        pts_cid: List[np.ndarray] = []

        for sync_set in sync_frames:
            if ref_id not in sync_set or cid not in sync_set:
                continue
            det_ref = detect_cube_markers(sync_set[ref_id])
            det_cid = detect_cube_markers(sync_set[cid])
            if det_ref is None or det_cid is None:
                continue

            common_ids = set(det_ref.keys()) & set(det_cid.keys())
            if not common_ids:
                continue

            obj: List[np.ndarray] = []
            img1: List[np.ndarray] = []
            img2: List[np.ndarray] = []
            for mid in sorted(common_ids):
                if mid in c3d:
                    obj.append(c3d[mid])
                    img1.append(det_ref[mid])
                    img2.append(det_cid[mid])

            if not obj:
                continue

            obj_list.append(np.vstack(obj).astype(np.float32))
            pts_ref.append(np.vstack(img1).astype(np.float32).reshape(-1, 1, 2))
            pts_cid.append(np.vstack(img2).astype(np.float32).reshape(-1, 1, 2))

        if len(obj_list) < MIN_EXTRINSIC_FRAMES:
            logger.warning(
                "Cameras %d-%d: only %d common views (need %d)",
                ref_id, cid, len(obj_list), MIN_EXTRINSIC_FRAMES,
            )
            return None

        intr_ref = intrinsics[ref_id]
        intr_cid = intrinsics[cid]

        rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
            obj_list, pts_ref, pts_cid,
            intr_ref.K, intr_ref.dist,
            intr_cid.K, intr_cid.dist,
            intr_ref.image_size,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )

        result.cameras[cid] = CameraCalibration(
            cam_id=cid, K=intr_cid.K, dist=intr_cid.dist,
            R=R, T=T.flatten(),
        )
        result.rms_per_pair[(ref_id, cid)] = rms
        logger.info(
            "Stereo pair %d-%d: RMS=%.4f (%d frames)",
            ref_id, cid, rms, len(obj_list),
        )

    return result


# =========================================================================
#  Full calibration pipeline
# =========================================================================

def run_full_calibration(
    intrinsic_images: Dict[int, List[np.ndarray]],
    sync_frames: List[Dict[int, np.ndarray]],
    cube_size: float = DEFAULT_CUBE_SIZE,
    save_path: Optional[str] = None,
) -> Optional[CalibrationData]:
    """
    Run complete intrinsic + extrinsic calibration using the CalibFX cube.

    Parameters
    ----------
    intrinsic_images : {cam_id: [images]}
        Per-camera images of the cube for intrinsic calibration.
    sync_frames : [{cam_id: image}]
        Synchronised multi-camera frames for extrinsic calibration.
    cube_size : float
        Edge length of the cube in metres (default 0.44).
    save_path : str or None
        If given, saves the result to an ``.npz`` file.

    Returns ``CalibrationData`` or ``None`` on failure.
    """
    intrinsics: Dict[int, IntrinsicResult] = {}
    for cid, imgs in sorted(intrinsic_images.items()):
        res = calibrate_intrinsics(cid, imgs, cube_size)
        if res is None:
            logger.error("Intrinsic calibration failed for camera %d", cid)
            return None
        intrinsics[cid] = res

    ext = calibrate_extrinsics(intrinsics, sync_frames, cube_size)
    if ext is None:
        logger.error("Extrinsic calibration failed")
        return None

    calib = CalibrationData()
    for cid, cc in ext.cameras.items():
        calib.add(cc)

    if save_path:
        save_calibration(calib, save_path)

    return calib


def save_calibration(calib: CalibrationData, path: str) -> None:
    """Save calibration to ``.npz`` file."""
    arrays: Dict[str, np.ndarray] = {}
    for cid, cc in sorted(calib.cameras.items()):
        arrays[f"K_{cid}"] = cc.K
        arrays[f"dist_{cid}"] = cc.dist
        arrays[f"R_{cid}"] = cc.R
        arrays[f"T_{cid}"] = cc.T
    np.savez(path, **arrays)
    logger.info("Calibration saved to %s (%d cameras)", path, calib.num_cameras)


# =========================================================================
#  Printable cube-net generator (reference / debug)
# =========================================================================

def generate_cube_net_image(
    cube_size_mm: float = 440.0,
    dpi: int = 300,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Generate a reference image of the CalibFX cube net.

    Layout::

                 [Top  1x1]
        [Left 2x2] [Front 3x3] [Right 2x2] [Back 3x3]

    The back-face top-left position shows a 'LOGO' placeholder
    matching the CalibFX logo location.

    Parameters
    ----------
    cube_size_mm : float
        Edge length in millimetres (default 440).
    dpi : int
        Print resolution.
    output_path : str or None
        If given, saves as PNG.

    Returns the image as a BGR numpy array.
    """
    px_per_mm = dpi / 25.4
    face_px = int(cube_size_mm * px_per_mm)
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    # Canvas: 4 faces wide x 2 faces tall (top above front)
    canvas_w = face_px * 4
    canvas_h = face_px * 2
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    # Face positions: (col, row) in face-grid units
    face_positions = {
        FACE_TOP:   (1, 0),
        FACE_LEFT:  (0, 1),
        FACE_FRONT: (1, 1),
        FACE_RIGHT: (2, 1),
        FACE_BACK:  (3, 1),
    }

    for face_id, (fc, fr) in face_positions.items():
        x0, y0 = fc * face_px, fr * face_px
        _draw_face_on_net(canvas, x0, y0, face_px, cube_size_mm,
                          face_id, aruco_dict)

    if output_path:
        cv2.imwrite(output_path, canvas)
        logger.info("Cube net saved to %s (%d DPI, %.0f mm edge)",
                     output_path, dpi, cube_size_mm)

    return canvas


def _draw_face_on_net(
    canvas: np.ndarray,
    x0: int, y0: int,
    face_px: int,
    cube_size_mm: float,
    face_id: int,
    aruco_dict,
) -> None:
    """Draw one cube face (markers + labels) onto the net canvas."""
    rows, cols, id_start, ref_mm = FACE_LAYOUT[face_id]

    # Fold-line borders (dashed)
    for es, ee in [
        ((x0, y0), (x0 + face_px, y0)),
        ((x0, y0 + face_px), (x0 + face_px, y0 + face_px)),
        ((x0, y0), (x0, y0 + face_px)),
        ((x0 + face_px, y0), (x0 + face_px, y0 + face_px)),
    ]:
        _draw_dashed_line(canvas, es, ee, (200, 200, 200), 1, 8, 6)

    # Marker pixel size (scaled from reference)
    marker_px = int(face_px * ref_mm / cube_size_mm)

    # Spacing: N markers + (N+1) equal gaps = face_px
    spacer_h = (face_px - cols * marker_px) // (cols + 1)
    spacer_v = (face_px - rows * marker_px) // (rows + 1)

    for r in range(rows):
        for c in range(cols):
            marker_id = id_start + r * cols + c
            mx = x0 + spacer_h * (c + 1) + marker_px * c
            my = y0 + spacer_v * (r + 1) + marker_px * r

            if marker_id == LOGO_MARKER_ID:
                # Draw placeholder for CalibFX logo
                cv2.rectangle(canvas, (mx, my),
                              (mx + marker_px - 1, my + marker_px - 1),
                              (200, 200, 200), 2)
                lbl_scale = 0.4 * (marker_px / 100)
                cv2.putText(canvas, "CalibFX",
                            (mx + 4, my + marker_px // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, lbl_scale,
                            (150, 150, 150), 1, cv2.LINE_AA)
                cv2.putText(canvas, "LOGO",
                            (mx + 4, my + marker_px // 2 + int(20 * lbl_scale + 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, lbl_scale,
                            (150, 150, 150), 1, cv2.LINE_AA)
            else:
                mimg = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
                mbgr = cv2.cvtColor(mimg, cv2.COLOR_GRAY2BGR)
                canvas[my:my + marker_px, mx:mx + marker_px] = mbgr

    # Face label
    face_name = FACE_NAMES[face_id]
    n = rows * cols
    if n > 1:
        label = f"{face_name} (IDs {id_start}-{id_start + n - 1})"
    else:
        label = f"{face_name} (ID {id_start})"
    fscale = 0.32 * (face_px / 300)
    cv2.putText(canvas, label, (x0 + 4, y0 + face_px - 6),
                cv2.FONT_HERSHEY_SIMPLEX, fscale,
                (120, 120, 120), 1, cv2.LINE_AA)


def _draw_dashed_line(img, pt1, pt2, color, thickness, dash_len, gap_len):
    """Draw a dashed line on *img*."""
    x1, y1 = pt1
    x2, y2 = pt2
    dx, dy = x2 - x1, y2 - y1
    length = max(1, int(np.hypot(dx, dy)))
    for i in range(0, length, dash_len + gap_len):
        s = i / length
        e = min((i + dash_len) / length, 1.0)
        p1 = (int(x1 + dx * s), int(y1 + dy * s))
        p2 = (int(x1 + dx * e), int(y1 + dy * e))
        cv2.line(img, p1, p2, color, thickness)
