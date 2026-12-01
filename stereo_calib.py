# Checkerboard lens + stereo calibration and the table frame.
import json
from dataclasses import dataclass

import cv2
import numpy as np

PATTERN = (9, 6)

_SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
_CORNERS_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
_SUBPIX_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def find_corners(img: np.ndarray, pattern=PATTERN) -> np.ndarray | None:
    gray = _to_gray(img)
    use_small = gray.shape[1] > 1600
    scale = 1600.0 / gray.shape[1] if use_small else 1.0

    if use_small:  # fast exhaustive search on a downscaled copy first
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, corners = cv2.findChessboardCornersSB(small, pattern, _SB_FLAGS)
        if ok:
            corners = corners / scale
        else:  # then once at full resolution
            ok, corners = cv2.findChessboardCornersSB(gray, pattern, _SB_FLAGS)
    else:
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, _SB_FLAGS)

    if not ok:  # fallback: classic detector + sub-pixel refinement
        probe = (cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                 if use_small else gray)
        ok, corners = cv2.findChessboardCorners(probe, pattern, _CORNERS_FLAGS)
        if not ok:
            return None
        corners = cv2.cornerSubPix(probe, corners.astype(np.float32), (11, 11), (-1, -1), _SUBPIX_CRIT)
        if use_small:
            corners = corners / scale
    elif use_small:
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), _SUBPIX_CRIT)

    if corners is None:
        return None
    return corners.reshape(-1, 2).astype(np.float32)


def object_points(pattern=PATTERN, square_mm: float = 25.0) -> np.ndarray:
    n, m = pattern
    pts = np.zeros((n * m, 3), np.float32)
    pts[:, :2] = np.mgrid[0:n, 0:m].T.reshape(-1, 2) * square_mm
    return pts


@dataclass
class CameraCalib:
    K: np.ndarray                 # 3x3
    dist: np.ndarray              # (5,) or (k,)
    image_size: tuple[int, int]   # (w, h)
    rms: float

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        out = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist)
        return out.reshape(-1, 2)


@dataclass
class StereoCalib:
    left: CameraCalib
    right: CameraCalib
    R: np.ndarray                 # 3x3, X_right = R @ X_left + T
    T: np.ndarray                 # (3,), mm
    rms: float
    T_left_table: np.ndarray | None = None   # 4x4, table frame -> LEFT camera frame
    pattern: tuple[int, int] = PATTERN
    square_mm: float = 25.0
    cameras: dict | None = None              # {"left": spec, "right": spec} the calibration was made with

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    def projection_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        pl = np.hstack([np.eye(3), np.zeros((3, 1))])
        pr = np.hstack([self.R, self.T.reshape(3, 1)])
        return pl, pr

    def triangulate(self, pts_left: np.ndarray, pts_right: np.ndarray) -> np.ndarray:
        pl, pr = self.projection_matrices()
        u = self.left.undistort_points(pts_left)
        v = self.right.undistort_points(pts_right)
        hom = cv2.triangulatePoints(pl, pr, u.T, v.T)
        return (hom[:3] / hom[3]).T

    def to_table(self, pts_left_cam: np.ndarray) -> np.ndarray:
        if self.T_left_table is None:
            raise ValueError("T_left_table is None: capture the table pose first")
        T_wl = np.linalg.inv(self.T_left_table)
        hom = np.c_[pts_left_cam, np.ones(len(pts_left_cam))] @ T_wl.T
        return hom[:, :3]

    def save(self, path) -> None:
        data = {
            "pattern": list(self.pattern),
            "square_mm": self.square_mm,
            "image_size": list(self.left.image_size),
            "left": {"K": self.left.K.tolist(), "dist": self.left.dist.ravel().tolist(),
                     "rms": self.left.rms},
            "right": {"K": self.right.K.tolist(), "dist": self.right.dist.ravel().tolist(),
                      "rms": self.right.rms},
            "R": self.R.tolist(),
            "T": self.T.ravel().tolist(),
            "rms": self.rms,
            "T_left_table": None if self.T_left_table is None else self.T_left_table.tolist(),
            "cameras": self.cameras,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path) -> "StereoCalib":
        with open(path) as f:
            d = json.load(f)
        size = tuple(d["image_size"])
        left = CameraCalib(np.array(d["left"]["K"]), np.array(d["left"]["dist"]), size, d["left"]["rms"])
        right = CameraCalib(np.array(d["right"]["K"]), np.array(d["right"]["dist"]), size, d["right"]["rms"])
        return cls(left=left, right=right,
                   R=np.array(d["R"]), T=np.array(d["T"]), rms=d["rms"],
                   T_left_table=None if d["T_left_table"] is None else np.array(d["T_left_table"]),
                   pattern=tuple(d["pattern"]), square_mm=d["square_mm"], cameras=d.get("cameras"))


def _rms_px(points2d: np.ndarray, observed: np.ndarray) -> float:
    err = points2d.reshape(-1, 2) - observed.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(err * err, axis=1))))


def calibrate_camera(corners: list[np.ndarray], image_size, pattern=PATTERN,
                     square_mm=25.0) -> tuple[CameraCalib, list[float]]:
    if len(corners) < 3:
        raise ValueError(f"need at least 3 views of the board, got {len(corners)}")
    obj = object_points(pattern, square_mm)
    obj_views = [obj.reshape(-1, 1, 3).astype(np.float32)] * len(corners)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_views, [c.astype(np.float32) for c in corners], tuple(image_size), None, None)
    per_view = [_rms_px(cv2.projectPoints(obj, rv, tv, K, dist)[0], c)
                for rv, tv, c in zip(rvecs, tvecs, corners)]
    return CameraCalib(K, np.asarray(dist).ravel(), tuple(image_size), float(rms)), per_view


def _pose(corners: np.ndarray, cam: CameraCalib, pattern, square_mm: float) -> np.ndarray:
    obj = object_points(pattern, square_mm).reshape(-1, 1, 3)
    _, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float32).reshape(-1, 1, 2),
                                 cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE)
    cv2.solvePnP(obj, corners.astype(np.float32).reshape(-1, 1, 2), cam.K, cam.dist,
                 rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def calibrate_stereo(corners_left: list[np.ndarray], corners_right: list[np.ndarray],
                     left: CameraCalib, right: CameraCalib, pattern=PATTERN,
                     square_mm=25.0) -> tuple[StereoCalib, list[float]]:
    if len(corners_left) != len(corners_right):
        raise ValueError(f"list lengths differ: {len(corners_left)} vs {len(corners_right)}")
    if len(corners_left) < 1:
        raise ValueError("need at least one board pair")
    obj_views = [object_points(pattern, square_mm).reshape(-1, 1, 3).astype(np.float32)] * len(corners_left)
    rms, _K1, _K2, _d1, _d2, R, T, _E, _F = cv2.stereoCalibrate(
        obj_views, [c.astype(np.float32).reshape(-1, 1, 2) for c in corners_left],
        [c.astype(np.float32).reshape(-1, 1, 2) for c in corners_right],
        left.K, left.dist, right.K, right.dist, None, None,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    stereo = StereoCalib(left, right, np.asarray(R), np.asarray(T).ravel(), float(rms),
                         pattern=pattern, square_mm=square_mm)
    # per-pair check: board pose in left cam -> right via R,T -> project into both
    per_pair = []
    obj = object_points(pattern, square_mm)
    for cl, cr in zip(corners_left, corners_right):
        T_cb = _pose(cl, left, pattern, square_mm)
        X_left = (T_cb[:3, :3] @ obj.T).T + T_cb[:3, 3]
        X_right = (stereo.R @ X_left.T).T + stereo.T
        e_l = cv2.projectPoints(X_left.astype(np.float32).reshape(-1, 1, 3), np.zeros(3),
                                np.zeros(3), left.K, left.dist)[0].reshape(-1, 2) - cl.reshape(-1, 2)
        e_r = cv2.projectPoints(X_right.astype(np.float32).reshape(-1, 1, 3), np.zeros(3),
                                np.zeros(3), right.K, right.dist)[0].reshape(-1, 2) - cr.reshape(-1, 2)
        sq = np.r_[e_l, e_r] ** 2
        per_pair.append(float(np.sqrt(np.mean(np.sum(sq, axis=1)))))
    return stereo, per_pair


def draw_axes(img: np.ndarray, T_cam_frame: np.ndarray, cam: CameraCalib,
              length_mm=100) -> np.ndarray:
    out = img.copy()
    cv2.drawFrameAxes(out, cam.K, cam.dist, cv2.Rodrigues(T_cam_frame[:3, :3])[0],
                      T_cam_frame[:3, 3], length_mm)
    return out


def canonical_corners(img: np.ndarray, corners: np.ndarray, pattern=PATTERN) -> np.ndarray:
    cols, rows = pattern
    if (cols + rows) % 2 == 0:
        return corners
    gray = _to_gray(img).astype(np.float32)
    c = corners.reshape(-1, 2)
    n = len(c)

    def outside(i, inward):
        p = c[i] + (c[i] - c[inward]) * 0.5                # centre of the outer square beyond corner i
        r = max(2, int(0.15 * np.linalg.norm(c[i] - c[inward])))
        x, y = int(round(p[0])), int(round(p[1]))
        patch = gray[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        return float(patch.mean()) if patch.size else 0.0
    if outside(0, cols + 1) > outside(n - 1, n - 2 - cols):
        return c[::-1].copy()
    return c


FULL_MODEL_VIEWS = 6     # views of a camera from which its lens distortion is fitted too


def calibrate_lens(corners: list[np.ndarray], image_size, pattern=PATTERN,
                   square_mm=25.0) -> tuple[CameraCalib, list[float], str]:
    if len(corners) >= FULL_MODEL_VIEWS:
        cam, errs = calibrate_camera(corners, image_size, pattern, square_mm)
        return cam, errs, "full"
    if not corners:
        raise ValueError("no view of the board")
    w, h = image_size
    K0 = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    obj = object_points(pattern, square_mm)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj.reshape(-1, 1, 3)] * len(corners), [c.astype(np.float32).reshape(-1, 1, 2) for c in corners],
        (w, h), K0, np.zeros(5), flags=flags)
    per_view = [_rms_px(cv2.projectPoints(obj, rv, tv, K, dist)[0], c) for rv, tv, c in zip(rvecs, tvecs, corners)]
    return CameraCalib(K, np.zeros(5), (w, h), float(rms)), per_view, "focal length only"


def stereo_from_table(corners_left, corners_right, left: CameraCalib, right: CameraCalib, pattern=PATTERN,
                      square_mm=25.0, same_camera=False, pairs=()) -> tuple[StereoCalib, dict]:
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    T_l = _pose(corners_left, left, pattern, square_mm)
    flipped = float(T_l[:3, 2] @ (-T_l[:3, 3])) < 0     # board z must point towards the camera: z up
    obj = object_points(pattern, square_mm)

    def pose(corners, cam):
        T = _pose(corners, cam, pattern, square_mm)
        px = cv2.projectPoints(obj.reshape(-1, 1, 3), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], cam.K, cam.dist)[0]
        return (T @ flip if flipped else T), _rms_px(px, corners)
    T_l, err_l = pose(corners_left, left)
    check = {"left_px": err_l, "right_px": None, "mean_mm": None, "max_mm": None, "pair_px": None, "stereo_views": 1}
    if same_camera:
        R, t, err_r = np.eye(3), np.array([-1.0, 0.0, 0.0]), err_l
    elif pairs:
        st, per_pair = calibrate_stereo([corners_left] + [p[0] for p in pairs], [corners_right] + [p[1] for p in pairs],
                                        left, right, pattern, square_mm)
        R, t = st.R, st.T
        T_board = T_l @ flip if flipped else T_l                    # the board's actual pose in the left camera
        X = (T_board[:3, :3] @ obj.T).T + T_board[:3, 3]
        px = cv2.projectPoints((X @ R.T + t).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), right.K, right.dist)[0]
        err_r = _rms_px(px, corners_right)
        check |= {"pair_px": per_pair, "stereo_views": len(per_pair)}
    else:
        T_r, err_r = pose(corners_right, right)
        R = T_r[:3, :3] @ T_l[:3, :3].T
        t = T_r[:3, 3] - R @ T_l[:3, 3]
    check["right_px"] = err_r
    calib = StereoCalib(left, right, R, t, max(err_l, err_r), T_l, pattern, square_mm)
    if not same_camera:
        X = calib.to_table(calib.triangulate(corners_left, corners_right))
        truth = obj * ([1, -1, -1] if flipped else 1)
        e = np.linalg.norm(X - truth, axis=1)
        check |= {"mean_mm": float(e.mean()), "max_mm": float(e.max())}
    return calib, check
