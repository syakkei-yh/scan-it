"""Primary 4-edge + 3D curvature dewarper backed by UVDoc_grid.onnx on Apple CoreML / ANE.

Uses a process-wide cached ONNX Runtime InferenceSession with persistent CoreML
ModelCacheDirectory so warm inference runs in ~12 ms on M1, followed by full-resolution
cv2.remap (~38 ms on 12MP) and a fast (<10 ms) downsampled post-UVDoc border/gutter trim.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from .paths import DEFAULT_COREML_CACHE_DIR, DEFAULT_MODELS_ROOT

DEFAULT_LOCAL_MODEL_DIR = DEFAULT_MODELS_ROOT / "uvdoc"
UVDOC_HF_REPO = "fredcallagan/uvdoc-grid-onnx"
UVDOC_ONNX_FILE = "UVDoc_grid.onnx"
UVDOC_DATA_FILE = "UVDoc_grid.onnx.data"
UVDOC_IN_W = 496
UVDOC_IN_H = 720

_SESSION_LOCK = threading.Lock()
_SESSION: Optional[ort.InferenceSession] = None
_ACTIVE_PROVIDER: str = "CPUExecutionProvider"
_INPUT_NAME: str = ""


@dataclass
class UVDocDewarpResult:
    image: np.ndarray
    six_points_norm: list[list[float]]
    curvature_score: float
    provider: str


def _resolve_model_paths() -> Path:
    """Resolve UVDoc_grid.onnx (+ .data) from local cache first for instant offline startup."""
    for candidate_dir in (
        DEFAULT_LOCAL_MODEL_DIR,
        Path(__file__).resolve().parent / "models" / "uvdoc",
    ):
        local_onnx = candidate_dir / UVDOC_ONNX_FILE
        local_data = candidate_dir / UVDOC_DATA_FILE
        if local_onnx.is_file() and local_data.is_file():
            return local_onnx

    from huggingface_hub import hf_hub_download

    try:
        onnx_path = hf_hub_download(UVDOC_HF_REPO, UVDOC_ONNX_FILE, local_files_only=True)
        hf_hub_download(UVDOC_HF_REPO, UVDOC_DATA_FILE, local_files_only=True)
        return Path(onnx_path)
    except Exception:
        onnx_path = hf_hub_download(UVDOC_HF_REPO, UVDOC_ONNX_FILE)
        hf_hub_download(UVDOC_HF_REPO, UVDOC_DATA_FILE)
        return Path(onnx_path)


def get_uvdoc_session(
    cache_dir: Path = DEFAULT_COREML_CACHE_DIR,
) -> tuple[ort.InferenceSession, str, str]:
    """Return cached (InferenceSession, input_name, active_provider)."""
    global _SESSION, _ACTIVE_PROVIDER, _INPUT_NAME
    if _SESSION is not None:
        return _SESSION, _INPUT_NAME, _ACTIVE_PROVIDER

    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION, _INPUT_NAME, _ACTIVE_PROVIDER

        onnx_path = _resolve_model_paths()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = set(ort.get_available_providers())
        providers: list = []
        if "CoreMLExecutionProvider" in available:
            providers.append(
                (
                    "CoreMLExecutionProvider",
                    {"ModelCacheDirectory": str(cache_dir)},
                )
            )
        elif "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")

        try:
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        except Exception:
            sess = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        _SESSION = sess
        _INPUT_NAME = sess.get_inputs()[0].name
        used = sess.get_providers()
        _ACTIVE_PROVIDER = used[0] if used else "CPUExecutionProvider"
        return _SESSION, _INPUT_NAME, _ACTIVE_PROVIDER


def _grid_to_six_points_and_curvature(grid_hw2: np.ndarray) -> tuple[list[list[float]], float]:
    """Extract 6 normalized [0,1] boundary control points (TL, TM, TR, BL, BM, BR)
    and a scalar curvature score from UVDoc's (45, 31, 2) normalized [-1, 1] grid."""
    gh, gw = grid_hw2.shape[:2]
    mid_x = gw // 2
    pts_raw = [
        grid_hw2[0, 0],
        grid_hw2[0, mid_x],
        grid_hw2[0, gw - 1],
        grid_hw2[gh - 1, 0],
        grid_hw2[gh - 1, mid_x],
        grid_hw2[gh - 1, gw - 1],
    ]
    six_pts = [
        [
            float(np.clip((pt[0] + 1.0) * 0.5, 0.0, 1.0)),
            float(np.clip((pt[1] + 1.0) * 0.5, 0.0, 1.0)),
        ]
        for pt in pts_raw
    ]
    top_chord_y = 0.5 * (six_pts[0][1] + six_pts[2][1])
    bot_chord_y = 0.5 * (six_pts[3][1] + six_pts[5][1])
    curvature = 0.5 * (abs(six_pts[1][1] - top_chord_y) + abs(six_pts[4][1] - bot_chord_y))
    return six_pts, round(float(curvature), 4)


def _vision_fast_orientation_score(bgr_small: np.ndarray) -> float:
    """Fast (~25 ms) Apple Vision text-readability score on a 640px image to distinguish
    upright vs upside-down (or 90° CW vs 90° CCW) orientation with near-100% accuracy."""
    try:
        import objc
        import Vision
        from Foundation import NSData

        ok_enc, enc_buf = cv2.imencode(".jpg", bgr_small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok_enc:
            return 0.0
        jpg_bytes = enc_buf.tobytes()
        with objc.autorelease_pool():
            data = NSData.dataWithBytes_length_(jpg_bytes, len(jpg_bytes))
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setRecognitionLanguages_(["ja-JP", "en-US"])
            req.setUsesLanguageCorrection_(False)
            try:
                req.setMinimumTextHeight_(0.015)
            except Exception:
                pass
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            ok, _ = handler.performRequests_error_([req], None)
            if not ok or not req.results():
                return 0.0
            score = 0.0
            for obs in req.results():
                cands = obs.topCandidates_(1)
                if not cands:
                    continue
                cand = cands[0]
                txt = str(cand.string() or "").strip()
                if txt:
                    score += float(len(txt)) * float(cand.confidence())
            return score
    except Exception:
        return 0.0


def rotate_image_cw(bgr: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate image clockwise by a multiple of 90 degrees (0, 90, 180, 270)."""
    deg = int(rotation_deg) % 360
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def auto_orient_page(bgr: np.ndarray, writing_mode: str = "horizontal") -> tuple[np.ndarray, int]:
    """Auto-orient rotated overhead iPhone shots (landscape w>h -> upright portrait) before UVDoc.

    Costs 0 ms on normal portrait photos (h >= w). On landscape photos (e.g. EXIF=1 overhead
    shots rotated 90° CCW/CW), scores 90° CW vs 90° CCW via fast 640px Apple Vision (~50 ms total)
    so the page is guaranteed upright without mis-rotating.
    Returns (oriented_bgr, rotation_degrees_cw).
    """
    h, w = bgr.shape[:2]
    if h >= w:
        return bgr, 0

    # Downsample once to <=480px for fast Vision orientation scoring
    stride = max(1, max(h, w) // 960)
    dec = bgr[::stride, ::stride] if stride > 1 else bgr
    dh, dw = dec.shape[:2]
    scale = min(1.0, 480.0 / float(max(dh, dw)))
    small = (
        cv2.resize(dec, (max(32, int(round(dw * scale))), max(32, int(round(dh * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else dec
    )

    cand_cw = cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE)
    score_cw = _vision_fast_orientation_score(cand_cw)
    # Short-circuit: strong readable text on 90° CW (standard iPhone sensor orientation) skips 2nd Vision pass
    if score_cw >= 18.0:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), 90

    cand_ccw = cv2.rotate(small, cv2.ROTATE_90_COUNTERCLOCKWISE)
    score_ccw = _vision_fast_orientation_score(cand_ccw)

    if score_ccw > score_cw * 1.15:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), 270
    # Default to 90° CW (standard iPhone sensor orientation when overhead EXIF=6 is lost)
    return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), 90


def _resample_curve_arclen(
    xs: np.ndarray, ys: np.ndarray, n_out: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Uniformly resample a 2D polyline (xs, ys) by physical arc length."""
    ds = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate(([0.0], np.cumsum(ds)))
    total = float(cum[-1])
    if n_out <= 1 or total <= 1e-6:
        return (
            np.full(max(1, n_out), float(xs[0]), dtype=np.float64),
            np.full(max(1, n_out), float(ys[0]), dtype=np.float64),
            total,
        )
    tgt = np.linspace(0.0, total, n_out, dtype=np.float64)
    return np.interp(tgt, cum, xs), np.interp(tgt, cum, ys), total


def _build_ruled_grid_from_edges(
    tx: np.ndarray,
    ty: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    gh: int,
    gw: int,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Build a strictly ruled normalized [-1, 1] grid from top/bottom pixel edges.

    Resamples both edges uniformly by 2D physical arc length (zero horizontal scale drift)
    and interpolates columns via exact 1D projective foreshortening (alpha = L_bot / L_top)
    so top and bottom character heights remain uniform across the entire page.
    """
    tx_u, ty_u, l_top = _resample_curve_arclen(tx, ty, gw)
    bx_u, by_u, l_bot = _resample_curve_arclen(bx, by, gw)
    alpha = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))

    v_lin = np.linspace(0.0, 1.0, gh, dtype=np.float64)[:, None]
    v_proj = v_lin / (v_lin + (1.0 - v_lin) * alpha)

    gx_out = (1.0 - v_proj) * tx_u[None, :] + v_proj * bx_u[None, :]
    gy_out = (1.0 - v_proj) * ty_u[None, :] + v_proj * by_u[None, :]

    out = np.empty((gh, gw, 2), dtype=np.float32)
    out[:, :, 0] = (2.0 * gx_out / float(max(1, src_w - 1)) - 1.0).astype(np.float32)
    out[:, :, 1] = (2.0 * gy_out / float(max(1, src_h - 1)) - 1.0).astype(np.float32)
    return out


def _asym_phi(u: np.ndarray, s: float) -> np.ndarray:
    """C¹ zero-overshoot asymmetric arch basis on u in [0, 1], peaking at u=s with value 1.

    Matches `page_pipeline._eval_asym_curve_arclen` so auto-detected 6-point curves align
    exactly with manual UI curve overlays and replay.
    """
    out = np.empty_like(u, dtype=np.float64)
    left = u <= s
    rl = u[left] / s
    out[left] = 2.0 * rl - rl * rl
    rr = (u[~left] - s) / (1.0 - s)
    out[~left] = 1.0 - rr * rr
    return out


def _eval_asym_curve_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    n_out: int,
    *,
    k_depth: float = 2.2,
) -> tuple[np.ndarray, float]:
    """Evaluate a C¹ asymmetric chord-coordinate curve through p0 -> p1 -> p2,
    uniformly reparameterized by 3D spine-depth arc length.

    Scaling the normal displacement derivative by `k_depth` smoothly un-foreshortens
    steep spine-side curls (recovering true character width & aspect ratio) while leaving
    flat regions (dn == 0) completely unchanged.
    """
    d = p2 - p0
    chord_len = max(1e-6, float(np.hypot(d[0], d[1])))
    et = d / chord_len
    en = np.array([-et[1], et[0]], dtype=np.float64)

    rel = p1 - p0
    s = float(np.clip(float(np.dot(rel, et)) / chord_len, 0.08, 0.92))
    h = float(np.dot(rel, en))

    u = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    n_off = h * _asym_phi(u, s)
    pts = p0[None, :] + (u * chord_len)[:, None] * et[None, :] + n_off[:, None] * en[None, :]

    dt = np.diff(u * chord_len)
    dn = np.diff(n_off)
    seg_ratio = np.minimum(1.45, np.hypot(dt, k_depth * dn) / np.maximum(1e-6, np.abs(dt)))
    seg = np.abs(dt) * seg_ratio
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    arc_len = float(cum[-1])

    if n_out <= 1 or arc_len <= 1e-6:
        return np.repeat(p0[None, :], max(1, n_out), axis=0), arc_len

    tgt = np.linspace(0.0, arc_len, n_out, dtype=np.float64)
    xs = np.interp(tgt, cum, pts[:, 0])
    ys = np.interp(tgt, cum, pts[:, 1])
    return np.column_stack([xs, ys]), arc_len


def _build_ruled_grid_from_6pt(
    six_px: np.ndarray,
    gh: int,
    gw: int,
    src_w: int,
    src_h: int,
    *,
    k_depth: float = 2.2,
) -> tuple[np.ndarray, float]:
    """Build a strictly ruled normalized [-1, 1] grid from 6 pixel control points [TL,TM,TR,BL,BM,BR]
    using 3D spine-depth arc-length parameterization along top/bottom edges and exact 1D projective
    vertical interpolation (alpha = L_bot / L_top)."""
    tl, tm, tr, bl, bm, br = np.asarray(six_px, dtype=np.float64).reshape(6, 2)
    top_xy, l_top = _eval_asym_curve_3d(tl, tm, tr, gw, k_depth=k_depth)
    bot_xy, l_bot = _eval_asym_curve_3d(bl, bm, br, gw, k_depth=k_depth)
    alpha = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))

    v_lin = np.linspace(0.0, 1.0, gh, dtype=np.float64)[:, None]
    v_proj = v_lin / (v_lin + (1.0 - v_lin) * alpha)

    gx_out = (1.0 - v_proj) * top_xy[None, :, 0] + v_proj * bot_xy[None, :, 0]
    gy_out = (1.0 - v_proj) * top_xy[None, :, 1] + v_proj * bot_xy[None, :, 1]

    out = np.empty((gh, gw, 2), dtype=np.float32)
    out[:, :, 0] = (2.0 * gx_out / float(max(1, src_w - 1)) - 1.0).astype(np.float32)
    out[:, :, 1] = (2.0 * gy_out / float(max(1, src_h - 1)) - 1.0).astype(np.float32)
    return out, 0.5 * (l_top + l_bot)


def _fit_asym_6pt_from_uvdoc(
    grid_hw2: np.ndarray, src_w: int, src_h: int
) -> tuple[np.ndarray, float]:
    """Project UVDoc's freeform (45, 31, 2) mesh onto a C¹ asymmetric 6-point ruled surface."""
    gh, gw = grid_hw2.shape[:2]
    gx = (grid_hw2[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(src_w - 1)
    gy = (grid_hw2[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(src_h - 1)

    u_obs = np.zeros((gh, gw), dtype=np.float64)
    for r in range(gh):
        ds = np.hypot(np.diff(gx[r]), np.diff(gy[r]))
        cum = np.concatenate(([0.0], np.cumsum(ds)))
        u_obs[r] = cum / max(1e-6, float(cum[-1]))

    v_obs = np.zeros((gh, gw), dtype=np.float64)
    for c in range(gw):
        ds = np.hypot(np.diff(gx[:, c]), np.diff(gy[:, c]))
        cum = np.concatenate(([0.0], np.cumsum(ds)))
        v_obs[:, c] = cum / max(1e-6, float(cum[-1]))

    uu = u_obs.ravel()
    vv = v_obs.ravel()
    vx = gx.ravel()
    vy = gy.ravel()
    n_pts = len(uu)
    delta = max(4.0, 0.004 * float(max(src_w, src_h)))

    Ax = np.column_stack([(1.0 - vv) * (1.0 - uu), (1.0 - vv) * uu, vv * (1.0 - uu), vv * uu])
    Rx = np.eye(4, dtype=np.float64) * (1e-6 * float(n_pts))
    wt = np.ones(n_pts, dtype=np.float64)
    cx = np.zeros(4, dtype=np.float64)
    for _ in range(4):
        Aw = Ax * wt[:, None]
        cx = np.linalg.solve(Aw.T @ Ax + Rx, Aw.T @ vx)
        resid = np.abs(Ax @ cx - vx)
        wt = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))
    xTL, xTR, xBL, xBR = cx

    Ry = np.diag(np.array([1e-7, 1e-7, 1e-5, 1e-7, 1e-7, 1e-5], dtype=np.float64) * float(n_pts))
    best_loss = 1e30
    best_cy = np.zeros(6, dtype=np.float64)
    best_s = 0.5
    for s in np.linspace(0.18, 0.82, 17):
        ph = _asym_phi(uu, float(s))
        Ay = np.column_stack([
            (1.0 - vv) * (1.0 - uu),
            (1.0 - vv) * uu,
            (1.0 - vv) * ph,
            vv * (1.0 - uu),
            vv * uu,
            vv * ph,
        ])
        wt = np.ones(n_pts, dtype=np.float64)
        cy = np.zeros(6, dtype=np.float64)
        for _ in range(4):
            Aw = Ay * wt[:, None]
            cy = np.linalg.solve(Aw.T @ Ay + Ry, Aw.T @ vy)
            resid = np.abs(Ay @ cy - vy)
            wt = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))
        resid = np.abs(Ay @ cy - vy)
        loss = float(np.sum(np.where(resid <= delta, 0.5 * resid * resid, delta * (resid - 0.5 * delta))))
        if loss < best_loss:
            best_loss = loss
            best_cy = cy
            best_s = float(s)

    yTL, yTR, hT, yBL, yBR, hB = best_cy
    six0 = np.array(
        [
            [xTL, yTL],
            [(1.0 - best_s) * xTL + best_s * xTR, (1.0 - best_s) * yTL + best_s * yTR + hT],
            [xTR, yTR],
            [xBL, yBL],
            [(1.0 - best_s) * xBL + best_s * xBR, (1.0 - best_s) * yBL + best_s * yBR + hB],
            [xBR, yBR],
        ],
        dtype=np.float64,
    )
    return six0, best_s


def _phi_lr(u: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """C¹ two-sided independent shoulder basis functions on u in [0, 1] meeting at peak u=s."""
    u_arr = np.asarray(u, dtype=np.float64)
    pL = np.where(u_arr <= s, ((s - u_arr) / max(1e-6, s)) ** 2, 0.0)
    pR = np.where(u_arr > s, ((u_arr - s) / max(1e-6, 1.0 - s)) ** 2, 0.0)
    return pL, pR


def _eval_twosided_curve_3d(
    x0: float,
    x1: float,
    y_peak: float,
    hL: float,
    hR: float,
    s: float,
    n_out: int,
    *,
    k_depth: float = 2.2,
) -> tuple[np.ndarray, float]:
    """Evaluate a C¹ two-sided quadratic curve with independent left/right curvature heights
    (hL, hR) meeting smoothly at x = (1-s)*x0 + s*x1, resampled by 3D spine-depth arc length."""
    u = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    pL, pR = _phi_lr(u, s)
    xs = (1.0 - u) * x0 + u * x1
    ys = y_peak + hL * pL + hR * pR

    dx = np.diff(xs)
    dy = np.diff(ys)
    seg_ratio = np.minimum(1.45, np.hypot(dx, k_depth * dy) / np.maximum(1e-6, np.abs(dx)))
    seg = np.abs(dx) * seg_ratio
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    arc_len = float(cum[-1])
    if n_out <= 1 or arc_len <= 1e-6:
        return np.column_stack([np.full(max(1, n_out), x0), np.full(max(1, n_out), y_peak + hL)]), arc_len

    tgt = np.linspace(0.0, arc_len, n_out, dtype=np.float64)
    return np.column_stack([np.interp(tgt, cum, xs), np.interp(tgt, cum, ys)]), arc_len


def _build_ruled_grid_twosided(
    params: tuple[float, ...],
    gh: int,
    gw: int,
    src_w: int,
    src_h: int,
    *,
    k_depth: float = 2.2,
) -> tuple[np.ndarray, float]:
    """Build a strictly ruled normalized [-1, 1] grid from C¹ two-sided independent shoulder
    parameters (xTL, xTR, yTp, hTL, hTR, sT, xBL, xBR, yBp, hBL, hBR, sB)."""
    xTL, xTR, yTp, hTL, hTR, sT, xBL, xBR, yBp, hBL, hBR, sB = params
    top_xy, l_top = _eval_twosided_curve_3d(xTL, xTR, yTp, hTL, hTR, sT, gw, k_depth=k_depth)
    bot_xy, l_bot = _eval_twosided_curve_3d(xBL, xBR, yBp, hBL, hBR, sB, gw, k_depth=k_depth)
    alpha = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))

    v_lin = np.linspace(0.0, 1.0, gh, dtype=np.float64)[:, None]
    v_proj = v_lin / (v_lin + (1.0 - v_lin) * alpha)

    gx_out = (1.0 - v_proj) * top_xy[None, :, 0] + v_proj * bot_xy[None, :, 0]
    gy_out = (1.0 - v_proj) * top_xy[None, :, 1] + v_proj * bot_xy[None, :, 1]

    out = np.empty((gh, gw, 2), dtype=np.float32)
    out[:, :, 0] = (2.0 * gx_out / float(max(1, src_w - 1)) - 1.0).astype(np.float32)
    out[:, :, 1] = (2.0 * gy_out / float(max(1, src_h - 1)) - 1.0).astype(np.float32)
    return out, 0.5 * (l_top + l_bot)


def _solve_direct_6pt_horizontal(
    raw_grid_hw2: np.ndarray,
    six0_px: np.ndarray,
    small_bgr: np.ndarray,
    src_w: int,
    src_h: int,
    binding_side: str = "auto",
    lock_x_bounds: bool = False,
) -> tuple[np.ndarray, Optional[tuple[float, ...]], bool]:
    """Direct source-space C¹ two-sided shoulder solver for horizontal book pages.

    Extracts text lines on the raw UVDoc preview with narrow side masking (`border_mask_x=0.015`)
    so the outermost spine-edge characters stay visible, maps every sample back to exact source
    pixels, tightens left/right bounds to the true text envelope (+6.5% safety margin), and solves
    independent left/right curvature heights (hTL, hTR, hBL, hBR) + shoulders (sT, sB) via
    band-balanced, edge-boosted Huber-IRLS.
    """
    gx = (raw_grid_hw2[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(src_w - 1)
    gy = (raw_grid_hw2[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(src_h - 1)

    px_raw = cv2.resize(
        (gx * float(UVDOC_IN_W - 1) / float(max(1, src_w - 1))).astype(np.float32),
        (UVDOC_IN_W, UVDOC_IN_H),
        interpolation=cv2.INTER_LINEAR,
    )
    py_raw = cv2.resize(
        (gy * float(UVDOC_IN_H - 1) / float(max(1, src_h - 1))).astype(np.float32),
        (UVDOC_IN_W, UVDOC_IN_H),
        interpolation=cv2.INTER_LINEAR,
    )
    prev_raw = cv2.remap(small_bgr, px_raw, py_raw, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lines = _extract_horizontal_text_lines(prev_raw, min_span_frac=0.25, border_mask_x=0.015)

    map_x = cv2.resize(gx.astype(np.float32), (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(gy.astype(np.float32), (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_LINEAR)

    xTL, yTL0 = six0_px[0]
    xTR, yTR0 = six0_px[2]
    xBL, yBL0 = six0_px[3]
    xBR, yBR0 = six0_px[5]
    y_top_mid = 0.5 * (yTL0 + yTR0)
    y_bot_mid = 0.5 * (yBL0 + yBR0)
    page_h = max(1.0, y_bot_mid - y_top_mid)

    raw_line_pts: list[tuple[np.ndarray, np.ndarray, float]] = []
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    for xs, ys in lines:
        if len(xs) < 8:
            continue
        ix = np.clip(np.round(xs * float(UVDOC_IN_W - 1)).astype(int), 0, UVDOC_IN_W - 1)
        iy = np.clip(np.round(ys * float(UVDOC_IN_H - 1)).astype(int), 0, UVDOC_IN_H - 1)
        sx = map_x[iy, ix].astype(np.float64)
        sy = map_y[iy, ix].astype(np.float64)
        v_a = float(np.clip((np.median(sy) - y_top_mid) / page_h, 0.02, 0.98))
        raw_line_pts.append((sx, sy, v_a))
        # Collect ALL valid text lines (including short left-column headwords in 2-column
        # vocab/reference books) so the outer text envelope never slices off a narrow column.
        if (xs.max() - xs.min()) >= 0.12:
            left_pts.append((v_a, float(sx[0])))
            right_pts.append((v_a, float(sx[-1])))

    if len(raw_line_pts) < 4:
        return six0_px, None, False

    xTL_t, xTR_t, xBL_t, xBR_t = xTL, xTR, xBL, xBR
    tightened = False
    if (not lock_x_bounds) and len(left_pts) >= 5 and len(right_pts) >= 5:
        def _fit_env(pts: list[tuple[float, float]], side: str) -> tuple[float, float]:
            vs = np.array([p[0] for p in pts], dtype=np.float64)
            xs_e = np.array([p[1] for p in pts], dtype=np.float64)
            # Use extreme outer envelope points (outer 25% on each side) so multi-column
            # pages align to the outermost column rather than the inner column.
            if side == "L":
                thr = float(np.percentile(xs_e, 30))
                sel = xs_e <= thr + 0.03 * float(src_w)
            else:
                thr = float(np.percentile(xs_e, 70))
                sel = xs_e >= thr - 0.03 * float(src_w)
            if int(sel.sum()) >= 4:
                vs, xs_e = vs[sel], xs_e[sel]
            c = np.polyfit(vs, xs_e, 1)
            tol = max(25.0, 0.025 * float(src_w))
            for _ in range(3):
                inl = np.abs(xs_e - np.polyval(c, vs)) < tol
                if int(inl.sum()) >= 4:
                    c = np.polyfit(vs[inl], xs_e[inl], 1)
            shift = float(np.percentile(xs_e - np.polyval(c, vs), 2 if side == "L" else 98))
            return float(c[0]), float(c[1] + shift)

        lm, lb = _fit_env(left_pts, "L")
        rm, rb = _fit_env(right_pts, "R")
        tTL, tBL, tTR, tBR = lb, lm + lb, rb, rm + rb
        tw = max(100.0, 0.5 * ((tTR - tTL) + (tBR - tBL)))
        pad = 0.11 * tw
        # Never clamp inward by more than 18% of image width from UVDoc's physical paper edge
        # (protects narrow left/right columns and sparse pages while still trimming outer page stack).
        max_inward = 0.18 * float(src_w)
        bs = (binding_side or "auto").lower().strip()
        # Protect spine/gutter edge: never clamp binding_side inward to text_envelope
        cand_TL = xTL if bs == "left" else min(xTL + max_inward, max(xTL, tTL - pad))
        cand_BL = xBL if bs == "left" else min(xBL + max_inward, max(xBL, tBL - pad))
        cand_TR = xTR if bs == "right" else max(xTR - max_inward, min(xTR, tTR + pad))
        cand_BR = xBR if bs == "right" else max(xBR - max_inward, min(xBR, tBR + pad))
        if (cand_TR - cand_TL) >= tw * 1.05 and (cand_BR - cand_BL) >= tw * 1.05:
            xTL_t, xBL_t, xTR_t, xBR_t = cand_TL, cand_BL, cand_TR, cand_BR
            tightened = True

    line_src: list[tuple[np.ndarray, np.ndarray, float]] = []
    for sx, sy, v_a in raw_line_pts:
        xL = (1.0 - v_a) * xTL_t + v_a * xBL_t
        xR = (1.0 - v_a) * xTR_t + v_a * xBR_t
        u_s = np.clip((sx - xL) / max(1.0, xR - xL), 0.0, 1.0)
        line_src.append((u_s, sy, v_a))

    # Generous Huber delta (~28px on 4032px) so steep genuine spine drops are never rejected
    delta_px = max(8.0, 0.007 * float(src_h))
    q_counts = np.zeros(4, dtype=np.float64)
    for _, _, v_a in line_src:
        q_counts[min(3, int(v_a * 4.0))] += 1.0
    line_bw = [1.0 / max(1.0, float(np.sqrt(q_counts[min(3, int(v_a * 4.0))]))) for _, _, v_a in line_src]

    # Sparse-half stabilization: on pages with an empty top or bottom half (chapter endings,
    # title pages), add a gentle ridge ONLY to the unconstrained half's curvature parameters so
    # they stay bounded near zero instead of extrapolating wildly.
    top_n = sum(1 for _, _, v_a in line_src if v_a < 0.45)
    bot_n = sum(1 for _, _, v_a in line_src if v_a > 0.55)
    sparse_top = top_n < 2
    sparse_bot = bot_n < 2

    # Pre-concatenate all line samples into contiguous 1D arrays ONCE so each (sT, sB)
    # evaluation runs purely vectorized via np.bincount with zero Python line loops / vstack!
    n_lines = len(line_src)
    u_parts, sy_parts, va_parts, bw_parts, ew_parts, id_parts, sy_demeaned = [], [], [], [], [], [], []
    for li, ((u_s, sy, v_a), bw) in enumerate(zip(line_src, line_bw)):
        ew = bw * np.where((u_s < 0.22) | (u_s > 0.78), 2.0, 1.0)
        w_norm = ew / max(1e-9, float(np.sum(ew)))
        ym = float(np.sum(sy * w_norm))
        u_parts.append(u_s)
        sy_parts.append(sy)
        va_parts.append(np.full(len(u_s), v_a, dtype=np.float64))
        bw_parts.append(np.full(len(u_s), bw, dtype=np.float64))
        ew_parts.append(ew)
        id_parts.append(np.full(len(u_s), li, dtype=np.int32))
        sy_demeaned.append(sy - ym)

    u_all = np.concatenate(u_parts)
    va_all = np.concatenate(va_parts)
    one_m_va = 1.0 - va_all
    ew_all = np.concatenate(ew_parts)
    line_ids = np.concatenate(id_parts)
    y_all = np.concatenate(sy_demeaned)
    line_ew_sum = np.maximum(1e-9, np.bincount(line_ids, weights=ew_all, minlength=n_lines))
    w_norm_all = ew_all / line_ew_sum[line_ids]
    n_pts = float(len(y_all))
    r_diag = np.full(4, 1e-6 * n_pts, dtype=np.float64)
    if sparse_top and not sparse_bot:
        r_diag[0] = r_diag[1] = 0.008 * n_pts
    elif sparse_bot and not sparse_top:
        r_diag[2] = r_diag[3] = 0.008 * n_pts
    R = np.diag(r_diag)

    def _eval_s_pair(sT: float, sB: float, n_iters: int = 3) -> tuple[float, np.ndarray]:
        pTL, pTR = _phi_lr(u_all, sT)
        pBL, pBR = _phi_lr(u_all, sB)
        A = np.empty((len(u_all), 4), dtype=np.float64)
        A[:, 0] = one_m_va * pTL
        A[:, 1] = one_m_va * pTR
        A[:, 2] = va_all * pBL
        A[:, 3] = va_all * pBR
        for col_i in range(4):
            c_mean = np.bincount(line_ids, weights=A[:, col_i] * w_norm_all, minlength=n_lines)
            A[:, col_i] -= c_mean[line_ids]
        wt = ew_all.copy()
        coef = np.zeros(4, dtype=np.float64)
        for _ in range(n_iters):
            Aw = A * wt[:, None]
            coef = np.linalg.solve(Aw.T @ A + R, Aw.T @ y_all)
            resid = np.abs(A @ coef - y_all)
            wt = ew_all * np.where(resid <= delta_px, 1.0, delta_px / np.maximum(resid, 1e-9))
        resid = np.abs(A @ coef - y_all)
        loss = float(
            np.sum(ew_all * np.where(resid <= delta_px, 0.5 * resid * resid, delta_px * (resid - 0.5 * delta_px)))
        )
        return loss, coef

    bs_peak = (binding_side or "auto").lower().strip()
    if bs_peak == "right":
        s_lo, s_hi = 0.42, 0.86
    elif bs_peak == "left":
        s_lo, s_hi = 0.14, 0.58
    else:
        s_lo, s_hi = 0.16, 0.84

    best_loss = 1e30
    best_coef = np.zeros(4, dtype=np.float64)
    best_sT, best_sB = 0.5 * (s_lo + s_hi), 0.5 * (s_lo + s_hi)
    for s in np.linspace(s_lo, s_hi, 11):
        loss, coef = _eval_s_pair(float(s), float(s), n_iters=3)
        if loss < best_loss:
            best_loss, best_coef, best_sT, best_sB = loss, coef, float(s), float(s)

    cands = np.clip(np.linspace(best_sT - 0.12, best_sT + 0.12, 5), max(0.12, s_lo - 0.04), min(0.88, s_hi + 0.04))
    for sT in cands:
        for sB in cands:
            if abs(float(sT) - float(sB)) > 0.10:
                continue
            loss, coef = _eval_s_pair(float(sT), float(sB), n_iters=3)
            if loss < best_loss:
                best_loss, best_coef, best_sT, best_sB = loss, coef, float(sT), float(sB)

    # Final 5-iteration Huber-IRLS polish at winning (sT, sB)
    best_loss, best_coef = _eval_s_pair(best_sT, best_sB, n_iters=5)

    max_h = 0.20 * page_h
    hTL, hTR, hBL, hBR = [float(np.clip(val, -max_h, max_h)) for val in best_coef]

    u_ref = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    pTL_r, pTR_r = _phi_lr(u_ref, best_sT)
    pBL_r, pBR_r = _phi_lr(u_ref, best_sB)
    yTp = float(np.median(gy[0, :])) - float(np.mean(hTL * pTL_r + hTR * pTR_r))
    yBp = float(np.median(gy[-1, :])) - float(np.mean(hBL * pBL_r + hBR * pBR_r))

    six_final = np.array(
        [
            [xTL_t, yTp + hTL],
            [(1.0 - best_sT) * xTL_t + best_sT * xTR_t, yTp],
            [xTR_t, yTp + hTR],
            [xBL_t, yBp + hBL],
            [(1.0 - best_sB) * xBL_t + best_sB * xBR_t, yBp],
            [xBR_t, yBp + hBR],
        ],
        dtype=np.float64,
    )
    twosided_params = (xTL_t, xTR_t, yTp, hTL, hTR, best_sT, xBL_t, xBR_t, yBp, hBL, hBR, best_sB)
    return six_final, twosided_params, tightened


def _six_points_norm_from_px(six_px: np.ndarray, src_w: int, src_h: int) -> tuple[list[list[float]], float]:
    pts = np.asarray(six_px, dtype=np.float64).reshape(6, 2)
    six_pts = [
        [
            float(np.clip(pts[i, 0] / float(max(1, src_w - 1)), 0.0, 1.0)),
            float(np.clip(pts[i, 1] / float(max(1, src_h - 1)), 0.0, 1.0)),
        ]
        for i in range(6)
    ]
    top_chord_y = 0.5 * (six_pts[0][1] + six_pts[2][1])
    bot_chord_y = 0.5 * (six_pts[3][1] + six_pts[5][1])
    curvature = 0.5 * (abs(six_pts[1][1] - top_chord_y) + abs(six_pts[4][1] - bot_chord_y))
    return six_pts, round(float(curvature), 4)


def _extract_asym_six_points_from_grid(grid_hw2: np.ndarray) -> tuple[list[list[float]], float]:
    """Extract 6 normalized [0,1] control points placing TM/BM at peak chord deviation."""
    gh, gw = grid_hw2.shape[:2]

    def _peak_idx(row_xy: np.ndarray) -> int:
        p0, p2 = row_xy[0], row_xy[-1]
        d = p2 - p0
        L = max(1e-6, float(np.hypot(d[0], d[1])))
        en = np.array([-d[1] / L, d[0] / L], dtype=np.float64)
        offs = np.abs((row_xy - p0[None, :]) @ en)
        # Keep handle comfortably inside [12%, 88%] of edge span
        lo = max(1, int(round(gw * 0.12)))
        hi = min(gw - 1, int(round(gw * 0.88)))
        return int(lo + np.argmax(offs[lo:hi]))

    top_row = grid_hw2[0].astype(np.float64)
    bot_row = grid_hw2[gh - 1].astype(np.float64)
    ti = _peak_idx(top_row)
    bi = _peak_idx(bot_row)
    pts_raw = [top_row[0], top_row[ti], top_row[gw - 1], bot_row[0], bot_row[bi], bot_row[gw - 1]]
    six_pts = [
        [
            float(np.clip((pt[0] + 1.0) * 0.5, 0.0, 1.0)),
            float(np.clip((pt[1] + 1.0) * 0.5, 0.0, 1.0)),
        ]
        for pt in pts_raw
    ]
    top_chord_y = 0.5 * (six_pts[0][1] + six_pts[2][1])
    bot_chord_y = 0.5 * (six_pts[3][1] + six_pts[5][1])
    curvature = 0.5 * (abs(six_pts[1][1] - top_chord_y) + abs(six_pts[4][1] - bot_chord_y))
    return six_pts, round(float(curvature), 4)


def _regularize_uvdoc_grid(grid_hw2: np.ndarray, src_w: int, src_h: int) -> np.ndarray:
    """Backward-compatible wrapper for smooth asymmetric 6-point ruled-surface projection."""
    gh, gw = grid_hw2.shape[:2]
    if gh < 4 or gw < 4 or src_w < 8 or src_h < 8:
        return grid_hw2
    six0, _ = _fit_asym_6pt_from_uvdoc(grid_hw2, src_w, src_h)
    reg, _ = _build_ruled_grid_from_6pt(six0, gh, gw, src_w, src_h, k_depth=1.0)
    return reg


def _compose_grids(grid1: np.ndarray, grid2: np.ndarray) -> np.ndarray:
    """Compose two normalized [-1, 1] backward-mapping grids: G_total(u, v) = G1(G2(u, v))."""
    gh1, gw1 = grid1.shape[:2]
    map_x = ((grid2[..., 0] + 1.0) * 0.5 * float(gw1 - 1)).astype(np.float32)
    map_y = ((grid2[..., 1] + 1.0) * 0.5 * float(gh1 - 1)).astype(np.float32)
    comp_x = cv2.remap(grid1[..., 0], map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    comp_y = cv2.remap(grid1[..., 1], map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([comp_x, comp_y], axis=-1)


def _extract_horizontal_text_lines(
    img_bgr: np.ndarray,
    min_span_frac: float = 0.30,
    border_mask_x: float = 0.04,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast (<6 ms) horizontal text-line centerline extractor on a ~496x720 preview."""
    work_h, work_w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr

    # Local adaptive binarization robust to spine shadows
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=12)
    diff = blur.astype(np.int16) - gray.astype(np.int16)
    ink = (diff > 16).astype(np.uint8) * 255

    # Mask outer border so desk/spine bars are never mistaken for text lines
    mx = max(2, int(work_w * border_mask_x))
    my = max(4, int(work_h * 0.03))
    ink[:my, :] = 0
    ink[-my:, :] = 0
    ink[:, :mx] = 0
    ink[:, -mx:] = 0

    # Strip ONLY vertical box borders so callout boxes do not merge vertically across rows,
    # while PRESERVING horizontal printed rule lines (which are exact full-width 3D curvature guides!)
    vert_rule_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(work_h * 0.10))))
    v_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vert_rule_k)
    v_rules = cv2.dilate(v_rules, np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(v_rules))

    # Extract crisp 1px horizontal printed rules BEFORE MORPH_OPEN(5, 2) erases them.
    # Full-width rules are exact 3D curvature & tilt guides (especially on ruled tables/vocab sheets).
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    min_w = int(work_w * min_span_frac)
    step_x = max(4, work_w // 64)
    half_win = max(4, step_x)
    rule_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(21, int(work_w * 0.08) | 1), 1))
    h_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, rule_k)
    n_rl, lbl_rl, stats_rl, _ = cv2.connectedComponentsWithStats(h_rules, connectivity=8)
    for lbl in range(1, n_rl):
        x, y, bw, bh, _ = stats_rl[lbl]
        if bw < min_w or bh < 1 or bh > max(6, int(work_h * 0.015)):
            continue
        roi_r = lbl_rl[y : y + bh, x : x + bw] == lbl
        xs_list, ys_list = [], []
        for cx in range(0, bw, step_x):
            x0_w = max(0, cx - half_win)
            x1_w = min(bw, cx + half_win + 1)
            col_ys = np.where(roi_r[:, x0_w:x1_w])[0]
            if col_ys.size >= 2:
                xs_list.append((x + cx) / float(work_w))
                ys_list.append((y + float(np.median(col_ys))) / float(work_h))
        if len(xs_list) >= 8:
            xs_arr = np.asarray(xs_list, dtype=np.float64)
            ys_arr = np.asarray(ys_list, dtype=np.float64)
            if len(ys_arr) >= 5:
                ys_pad = np.pad(ys_arr, 2, mode="edge")
                ys_arr = np.median(
                    np.stack([ys_pad[i : i + len(ys_arr)] for i in range(5)], axis=0), axis=0
                )
            lines.append((xs_arr, ys_arr))

    # Connect characters along horizontal text lines (bridge moderate word gaps without merging rows)
    kx = max(11, int(round(work_w * 0.038)) | 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    text_segs: list[tuple[np.ndarray, np.ndarray]] = []
    min_seg_w = max(16, int(work_w * min(0.10, min_span_frac * 0.55)))
    max_h = int(work_h * 0.065)
    min_h = max(3, int(work_h * 0.005))

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if bw < min_seg_w or bh < min_h or bh > max_h:
            continue
        if area / max(1, bw * bh) > 0.88 and bh > work_h * 0.025:
            continue

        roi_mask = (labels[y : y + bh, x : x + bw] == lbl) & (ink[y : y + bh, x : x + bw] > 0)
        xs_list, ys_list = [], []
        for cx in range(0, bw, step_x):
            x0_w = max(0, cx - half_win)
            x1_w = min(bw, cx + half_win + 1)
            col_ys = np.where(roi_mask[:, x0_w:x1_w])[0]
            if col_ys.size >= 4:
                xs_list.append((x + cx) / float(work_w))
                ys_list.append((y + float(np.median(col_ys))) / float(work_h))
        if len(xs_list) >= 4:
            xs_arr = np.asarray(xs_list, dtype=np.float64)
            ys_arr = np.asarray(ys_list, dtype=np.float64)
            if len(ys_arr) >= 5:
                ys_pad = np.pad(ys_arr, 2, mode="edge")
                ys_arr = np.median(
                    np.stack([ys_pad[i : i + len(ys_arr)] for i in range(5)], axis=0), axis=0
                )
            text_segs.append((xs_arr, ys_arr))

    # Merge collinear horizontal text segments across moderate column gaps (e.g. 2-col vocab books)
    text_segs.sort(key=lambda s: float(s[0][0]))
    merged: list[tuple[np.ndarray, np.ndarray]] = []
    for seg_x, seg_y in text_segs:
        seg_y_med = float(np.median(seg_y))
        best_i = -1
        best_gap = 1e9
        for mi, (mx_a, my_a) in enumerate(merged):
            gap_x = float(seg_x[0] - mx_a[-1])
            if gap_x < -0.02 or gap_x > 0.14:
                continue
            if abs(float(np.median(my_a)) - seg_y_med) > 0.010:
                continue
            if abs(float(seg_y[0] - my_a[-1])) > 0.012:
                continue
            if gap_x < best_gap:
                best_gap = gap_x
                best_i = mi
        if best_i >= 0:
            mx_a, my_a = merged[best_i]
            comb_x = np.concatenate([mx_a, seg_x])
            comb_y = np.concatenate([my_a, seg_y])
            order = np.argsort(comb_x)
            merged[best_i] = (comb_x[order], comb_y[order])
        else:
            merged.append((seg_x, seg_y))

    for xs_arr, ys_arr in merged:
        if len(xs_arr) >= 8 and float(xs_arr[-1] - xs_arr[0]) >= min_span_frac:
            lines.append((xs_arr, ys_arr))
    return lines


def _refine_ruled_grid_with_lines(
    grid_hw2: np.ndarray,
    prev_bgr: np.ndarray,
    src_w: int,
    src_h: int,
    *,
    writing_mode: str = "horizontal",
) -> np.ndarray:
    """Refine the smooth ruled surface using demeaned per-line Huber-IRLS fitting.

    Demeaning each detected line/column removes all bias from short or partial lines,
    and applying the smooth displacement exclusively to the top/bottom ruled edges
    guarantees zero local kinks, zero vertical Jacobian distortion, and uniform character scale.
    """
    gh, gw = grid_hw2.shape[:2]
    gx = (grid_hw2[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(src_w - 1)
    gy = (grid_hw2[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(src_h - 1)

    if writing_mode == "vertical":
        prev_t = cv2.transpose(prev_bgr)
        cols_found = _extract_horizontal_text_lines(prev_t, min_span_frac=0.30)
        if len(cols_found) < 4:
            return grid_hw2

        rows_A: list[np.ndarray] = []
        rows_y: list[np.ndarray] = []
        for xs, ys in cols_found:
            if len(xs) < 8:
                continue
            # In transposed image: xs is vertical Y [0, 1], ys is horizontal X [0, 1]
            u_col = float(np.median(ys))
            v = 2.0 * xs - 1.0
            Ak = np.column_stack([(1.0 - u_col) * v, u_col * v])
            Ak = Ak - np.mean(Ak, axis=0, keepdims=True)
            yk = (ys - np.mean(ys)) * 2.0
            rows_A.append(Ak)
            rows_y.append(yk)

        if not rows_A:
            return grid_hw2
        A = np.vstack(rows_A)
        y = np.concatenate(rows_y)
        if len(y) < 40:
            return grid_hw2

        R = np.diag(np.array([1e-4, 1e-4], dtype=np.float64) * float(len(y)))
        wt = np.ones(len(y), dtype=np.float64)
        delta = 0.004
        coef = np.zeros(2, dtype=np.float64)
        for _ in range(5):
            Aw = A * wt[:, None]
            coef = np.linalg.solve(Aw.T @ A + R, Aw.T @ y)
            resid = np.abs(A @ coef - y)
            wt = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))

        ug = np.linspace(0.0, 1.0, gw, dtype=np.float64)
        du_half = 0.04 * np.tanh(((1.0 - ug) * coef[0] + ug * coef[1]) / 0.04)

        top_dx = gx[0, -1] - gx[0, 0]
        top_dy = gy[0, -1] - gy[0, 0]
        bot_dx = gx[-1, -1] - gx[-1, 0]
        bot_dy = gy[-1, -1] - gy[-1, 0]

        tx_new = gx[0, :] - 0.5 * du_half * top_dx
        ty_new = gy[0, :] - 0.5 * du_half * top_dy
        bx_new = gx[-1, :] + 0.5 * du_half * bot_dx
        by_new = gy[-1, :] + 0.5 * du_half * bot_dy
        return _build_ruled_grid_from_edges(tx_new, ty_new, bx_new, by_new, gh, gw, src_w, src_h)

    lines = _extract_horizontal_text_lines(prev_bgr, min_span_frac=0.30)
    if len(lines) < 4:
        return grid_hw2

    deg_u = 3
    rows_A = []
    rows_y = []
    for xs, ys in lines:
        if len(xs) < 8:
            continue
        u = 2.0 * xs - 1.0
        v = float(np.median(ys))
        cols = [vw * (u ** p) for vw in (1.0 - v, v) for p in range(1, deg_u + 1)]
        Ak = np.column_stack(cols)
        Ak = Ak - np.mean(Ak, axis=0, keepdims=True)
        yk = (ys - np.mean(ys)) * 2.0
        rows_A.append(Ak)
        rows_y.append(yk)

    if not rows_A:
        return grid_hw2
    A = np.vstack(rows_A)
    y = np.concatenate(rows_y)
    if len(y) < 40:
        return grid_hw2

    R = np.diag(np.array([2e-5, 1e-4, 8e-4, 2e-5, 1e-4, 8e-4], dtype=np.float64) * float(len(y)))
    wt = np.ones(len(y), dtype=np.float64)
    delta = 0.004
    coef = np.zeros(A.shape[1], dtype=np.float64)
    for _ in range(5):
        Aw = A * wt[:, None]
        coef = np.linalg.solve(Aw.T @ A + R, Aw.T @ y)
        resid = np.abs(A @ coef - y)
        wt = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-9))

    ug = np.linspace(-1.0, 1.0, gw, dtype=np.float64)
    top_dv = sum(coef[p - 1] * (ug ** p) for p in range(1, deg_u + 1))
    bot_dv = sum(coef[deg_u + p - 1] * (ug ** p) for p in range(1, deg_u + 1))
    top_dv -= np.mean(top_dv)
    bot_dv -= np.mean(bot_dv)
    max_dv = 0.09
    top_dv = max_dv * np.tanh(top_dv / max_dv)
    bot_dv = max_dv * np.tanh(bot_dv / max_dv)

    col_dx = gx[-1, :] - gx[0, :]
    col_dy = gy[-1, :] - gy[0, :]
    tx_new = gx[0, :] + 0.5 * top_dv * col_dx
    ty_new = gy[0, :] + 0.5 * top_dv * col_dy
    bx_new = gx[-1, :] + 0.5 * bot_dv * col_dx
    by_new = gy[-1, :] + 0.5 * bot_dv * col_dy
    return _build_ruled_grid_from_edges(tx_new, ty_new, bx_new, by_new, gh, gw, src_w, src_h)


def detect_inner_page_x_bounds_fast(
    prev1_bgr: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    binding_side: str = "auto",
    max_trim_frac: float = 0.18,
) -> tuple[float, float]:
    """Fast (<10 ms) pre-ScanSnap inner-page horizontal boundary detector on UVDoc Pass-1 preview.

    Excludes thick book fore-edge stacks (小口), dark cover edges, desk/hand borders, and
    facing-page text across the gutter without clipping printed text, headers, or page numbers.
    Returns normalized [-1, 1] horizontal bounds (u_left, u_right).
    """
    ph, pw = prev1_bgr.shape[:2]
    if pw < 64 or ph < 64:
        return -1.0, 1.0

    gray = cv2.cvtColor(prev1_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=12)
    ink = ((blur.astype(np.int16) - gray.astype(np.int16)) > 11).astype(np.float32)

    y0_ink, y1_ink = int(ph * 0.04), int(ph * 0.96)
    col_ink = np.mean(ink[y0_ink:y1_ink, :], axis=0)
    col_ink_s = cv2.GaussianBlur(col_ink.reshape(1, -1), (5, 1), 0).ravel()

    # 1. Locate printed content horizontal span [tx0, tx1] by scanning outward
    #    Vertical Japanese pages have wide inter-column whitespace (5-9%), so use a wider gap
    #    and start scan further outward to avoid stopping inside body columns.
    if writing_mode == "vertical":
        gap_frac = 0.11
        scan_l_start = int(pw * 0.22)
        scan_r_start = int(pw * 0.78)
    else:
        gap_frac = 0.032
        scan_l_start = int(pw * 0.30)
        scan_r_start = int(pw * 0.70)
    gap_need = max(8, int(round(pw * gap_frac)))
    tx0 = 0
    run = 0
    for x in range(scan_l_start, -1, -1):
        if col_ink_s[x] < 0.0012:
            run += 1
            if run >= gap_need:
                tx0 = x + run
                break
        else:
            run = 0
    tx0 = min(tx0, int(pw * 0.20))

    tx1 = pw - 1
    run = 0
    for x in range(scan_r_start, pw):
        if col_ink_s[x] < 0.0012:
            run += 1
            if run >= gap_need:
                tx1 = x - run
                break
        else:
            run = 0
    tx1 = max(tx1, int(pw * 0.80))

    # 2. Compute per-column luminance, saturation, and vertical-stripe Sobel energy on strided ROI
    y0, y1 = int(ph * 0.12), int(ph * 0.88)
    roi_bgr = prev1_bgr[y0:y1:4, :]
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    l_ch = roi_lab[:, :, 0].astype(np.float32)
    s_ch = roi_hsv[:, :, 1].astype(np.float32)
    grad_x = np.abs(cv2.Sobel(gray[y0:y1:4, :], cv2.CV_32F, 1, 0, ksize=3))

    col_l75 = np.percentile(l_ch, 75, axis=0)
    col_l50 = np.median(l_ch, axis=0)
    col_l25 = np.percentile(l_ch, 25, axis=0)
    col_s50 = np.median(s_ch, axis=0)
    col_grad = np.median(grad_x, axis=0)

    c0, c1 = int(pw * 0.25), int(pw * 0.75)
    l_ref = float(np.median(col_l75[c0:c1]))
    s_paper = float(np.median(col_s50[c0:c1]))
    base_grad = float(np.median(col_grad[c0:c1]))
    grad_thresh = max(12.0, base_grad * 2.8)

    def _is_non_page(x: int, dist: int) -> bool:
        is_facing_text = (col_ink_s[x] > 0.020) and (dist >= gap_need)
        if is_facing_text:
            return True
        is_dark_drop = (col_l50[x] < min(l_ref - 48.0, 115.0)) or (
            col_l75[x] < min(l_ref - 42.0, 125.0)
        )
        is_saturated = (col_s50[x] > s_paper + 18.0) and (col_l50[x] < l_ref - 8.0)
        is_stack_stripe = (col_grad[x] > grad_thresh) and (col_l25[x] < l_ref - 12.0)
        # Never slice into legitimate printed ink inside a normal spine-shaded margin
        if (
            dist < gap_need
            and col_ink_s[x] > 0.0025
            and not is_saturated
            and col_l50[x] > 75.0
        ):
            return False
        return bool(is_dark_drop or is_saturated or is_stack_stripe)

    # 3. Walk outward from content margin [tx0 - 3.2%, tx1 + 3.2%]; cut on 3-col sustained trigger
    #    Protect spine/gutter edge: NEVER trim the binding_side edge!
    bs = (binding_side or "auto").lower().strip()
    pad_out = max(8, int(round(pw * 0.032)))
    start_l = max(0, tx0 - pad_out)
    x_left = 0
    if bs != "left":
        streak = 0
        for x in range(start_l, -1, -1):
            if _is_non_page(x, start_l - x):
                streak += 1
                if streak >= 3:
                    x_left = min(pw - 1, x + 3)
                    break
            else:
                streak = 0

    start_r = min(pw - 1, tx1 + pad_out)
    x_right = pw - 1
    if bs != "right":
        streak = 0
        for x in range(start_r, pw):
            if _is_non_page(x, x - start_r):
                streak += 1
                if streak >= 3:
                    x_right = max(0, x - 3)
                    break
            else:
                streak = 0

    # Safety clamp: never trim more than max_trim_frac (18%) per side
    max_l = int(round(pw * max_trim_frac))
    min_r = int(round(pw * (1.0 - max_trim_frac)))
    x_left = min(x_left, max_l)
    x_right = max(x_right, min_r)

    if x_left <= 1 and x_right >= pw - 2:
        return -1.0, 1.0

    u_left = 2.0 * float(x_left) / float(pw - 1) - 1.0
    u_right = 2.0 * float(x_right) / float(pw - 1) - 1.0
    if (u_right - u_left) < 1.2:
        return -1.0, 1.0
    return float(u_left), float(u_right)


def dewarp_uvdoc(
    src_bgr: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    binding_side: str = "auto",
    enable_line_straightening: bool = True,
    enable_inner_x_trim: bool = True,
    cache_dir: Path = DEFAULT_COREML_CACHE_DIR,
) -> UVDocDewarpResult:
    """Run UVDoc grid prediction on CoreML/ANE + closed-form residual text-line straightening +
    pre-ScanSnap inner-page X-bound trim, composed into ONE single native-res cv2.remap at the
    page's true physical arc-length aspect ratio (zero stretch, zero double-interpolation blur)."""
    h, w = src_bgr.shape[:2]
    sess, input_name, provider = get_uvdoc_session(cache_dir=cache_dir)

    # Fast strided pre-decimation before INTER_AREA resize to (496, 720) saves ~20 ms on 12MP
    stride_y = max(1, h // (UVDOC_IN_H * 2))
    stride_x = max(1, w // (UVDOC_IN_W * 2))
    dec = src_bgr[::stride_y, ::stride_x] if (stride_y > 1 or stride_x > 1) else src_bgr
    small_bgr = cv2.resize(dec, (UVDOC_IN_W, UVDOC_IN_H), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

    inp = np.transpose(small_rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
    grid = sess.run(None, {input_name: inp})[0]  # (1, 2, 45, 31) in [-1, 1]
    raw_hw2 = np.transpose(grid[0], (1, 2, 0)).astype(np.float32)  # (45, 31, 2)
    gh, gw = raw_hw2.shape[:2]

    six_px, _ = _fit_asym_6pt_from_uvdoc(raw_hw2, w, h)
    bs = (binding_side or "auto").lower().strip()
    # Keep spine edge stable on split halves so UVDoc never clips into gutter text
    if bs == "left":
        max_spine_in = float(w - 1) * 0.09
        six_px[0, 0] = min(six_px[0, 0], max_spine_in)
        six_px[3, 0] = min(six_px[3, 0], max_spine_in)
    elif bs == "right":
        min_spine_in = float(w - 1) * 0.91
        six_px[2, 0] = max(six_px[2, 0], min_spine_in)
        six_px[5, 0] = max(six_px[5, 0], min_spine_in)
    twosided_params: Optional[tuple[float, ...]] = None
    tightened_by_text = False
    trimmed_by_x_bounds = False

    def _warp_preview(g_norm: np.ndarray) -> np.ndarray:
        pmap_x = cv2.resize(
            ((g_norm[:, :, 0] + 1.0) * 0.5 * float(UVDOC_IN_W - 1)).astype(np.float32),
            (UVDOC_IN_W, UVDOC_IN_H),
            interpolation=cv2.INTER_LINEAR,
        )
        pmap_y = cv2.resize(
            ((g_norm[:, :, 1] + 1.0) * 0.5 * float(UVDOC_IN_H - 1)).astype(np.float32),
            (UVDOC_IN_W, UVDOC_IN_H),
            interpolation=cv2.INTER_LINEAR,
        )
        return cv2.remap(small_bgr, pmap_x, pmap_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if enable_line_straightening:
        if writing_mode == "horizontal":
            six_px, twosided_params, tightened_by_text = _solve_direct_6pt_horizontal(
                raw_hw2, six_px, small_bgr, w, h, binding_side=bs
            )
            if twosided_params is not None:
                grid_final, w_arc_3d = _build_ruled_grid_twosided(
                    twosided_params, gh, gw, w, h, k_depth=2.2
                )
            else:
                grid_final, w_arc_3d = _build_ruled_grid_from_6pt(six_px, gh, gw, w, h, k_depth=2.2)
        else:
            grid_final, w_arc_3d = _build_ruled_grid_from_6pt(six_px, gh, gw, w, h, k_depth=1.8)
            prev_v = _warp_preview(grid_final)
            grid_refined = _refine_ruled_grid_with_lines(
                grid_final, prev_v, w, h, writing_mode="vertical"
            )
            if grid_refined is not grid_final:
                grid_final = grid_refined
    else:
        grid_final, w_arc_3d = _build_ruled_grid_from_6pt(six_px, gh, gw, w, h, k_depth=2.2)

    if enable_inner_x_trim and not tightened_by_text:
        prev_for_trim = _warp_preview(grid_final)
        u_left, u_right = detect_inner_page_x_bounds_fast(
            prev_for_trim, writing_mode=writing_mode, binding_side=bs
        )
        if u_left > -0.995 or u_right < 0.995:
            gx_cur = (grid_final[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(w - 1)
            gy_cur = (grid_final[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(h - 1)
            c_src = np.arange(gw, dtype=np.float64)
            c_l = (u_left + 1.0) * 0.5 * float(gw - 1)
            c_r = (u_right + 1.0) * 0.5 * float(gw - 1)
            c_tgt = np.linspace(c_l, c_r, gw, dtype=np.float64)
            tx_t = np.interp(c_tgt, c_src, gx_cur[0, :])
            ty_t = np.interp(c_tgt, c_src, gy_cur[0, :])
            bx_t = np.interp(c_tgt, c_src, gx_cur[-1, :])
            by_t = np.interp(c_tgt, c_src, gy_cur[-1, :])
            grid_final = _build_ruled_grid_from_edges(tx_t, ty_t, bx_t, by_t, gh, gw, w, h)
            w_arc_3d *= 0.5 * (u_right - u_left)
            trimmed_by_x_bounds = True

    # Preserve true asymmetric shoulder handles (s != 0.5) for CurveEditorCanvas UI
    if writing_mode == "horizontal" and not trimmed_by_x_bounds:
        six_pts, curvature = _six_points_norm_from_px(six_px, w, h)
    else:
        six_pts, curvature = _extract_asym_six_points_from_grid(grid_final)

    # Compute output aspect ratio using 3D spine-depth horizontal arc length & 2D vertical arc length
    gx = (grid_final[:, :, 0].astype(np.float64) + 1.0) * 0.5 * float(w - 1)
    gy = (grid_final[:, :, 1].astype(np.float64) + 1.0) * 0.5 * float(h - 1)
    h_arc = float(np.median(np.sum(np.hypot(np.diff(gx, axis=0), np.diff(gy, axis=0)), axis=0)))
    out_h = h
    out_w = int(np.clip(round(out_h * (w_arc_3d / max(1.0, h_arc))), int(h * 0.45), int(h * 0.95)))

    # Evaluate map_x, map_y DIRECTLY at full resolution (never cv2.resize(..., INTER_CUBIC) on
    # coordinate maps — OpenCV's Keys cubic a=-0.75 injects periodic 0.76x..1.50x scale ripples!).
    v_lin_full = np.linspace(0.0, 1.0, out_h, dtype=np.float64)[:, None]
    if (
        writing_mode == "horizontal"
        and enable_line_straightening
        and twosided_params is not None
        and not trimmed_by_x_bounds
    ):
        xTL, xTR, yTp, hTL, hTR, sT, xBL, xBR, yBp, hBL, hBR, sB = twosided_params
        top_xy, l_top = _eval_twosided_curve_3d(xTL, xTR, yTp, hTL, hTR, sT, out_w, k_depth=2.2)
        bot_xy, l_bot = _eval_twosided_curve_3d(xBL, xBR, yBp, hBL, hBR, sB, out_w, k_depth=2.2)
        alpha_full = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (1.0 - v_lin_full) * alpha_full)
        map_x = ((1.0 - v_proj_full) * top_xy[None, :, 0] + v_proj_full * bot_xy[None, :, 0]).astype(np.float32)
        map_y = ((1.0 - v_proj_full) * top_xy[None, :, 1] + v_proj_full * bot_xy[None, :, 1]).astype(np.float32)
    else:
        c_src = np.arange(gw, dtype=np.float64)
        c_dst = np.linspace(0.0, float(gw - 1), out_w, dtype=np.float64)
        top_x = np.interp(c_dst, c_src, gx[0, :])
        top_y = np.interp(c_dst, c_src, gy[0, :])
        bot_x = np.interp(c_dst, c_src, gx[-1, :])
        bot_y = np.interp(c_dst, c_src, gy[-1, :])
        l_top = float(np.sum(np.hypot(np.diff(top_x), np.diff(top_y))))
        l_bot = float(np.sum(np.hypot(np.diff(bot_x), np.diff(bot_y))))
        alpha_full = float(np.clip(l_bot / max(1.0, l_top), 0.78, 1.28))
        v_proj_full = v_lin_full / (v_lin_full + (1.0 - v_lin_full) * alpha_full)
        map_x = ((1.0 - v_proj_full) * top_x[None, :] + v_proj_full * bot_x[None, :]).astype(np.float32)
        map_y = ((1.0 - v_proj_full) * top_y[None, :] + v_proj_full * bot_y[None, :]).astype(np.float32)

    warped = cv2.remap(
        src_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return UVDocDewarpResult(
        image=warped,
        six_points_norm=six_pts,
        curvature_score=curvature,
        provider=provider,
    )


def clean_scansnap_borders_fast(
    img: np.ndarray,
    *,
    writing_mode: str = "horizontal",
    binding_side: str = "auto",
    work_max_dim: int = 600,
    crop_to_ink: bool = False,
) -> np.ndarray:
    """Fast (<10 ms on 12MP) post-UVDoc outer desk/sleeve & facing-page sliver cleanup.

    Runs connected-component border masking and gutter-sliver clearing on a downsampled mask,
    then applies results cleanly at full resolution.

    By default (`crop_to_ink=False`), preserves the exact physical page dimensions and trim
    aspect ratio established by the boundary/dewarp stage so sparse / chapter-opener pages
    never get stretched or re-scaled inconsistently.
    """
    h, w = img.shape[:2]
    is_color = img.ndim == 3
    white_fill = (255, 255, 255) if is_color else 255

    # Strided pre-decimation + resize to <=600px for <5 ms analysis
    stride = max(1, max(h, w) // (work_max_dim * 2))
    dec = img[::stride, ::stride] if stride > 1 else img
    dec_gray = cv2.cvtColor(dec, cv2.COLOR_BGR2GRAY) if is_color else dec
    dh, dw = dec_gray.shape[:2]
    scale = min(1.0, float(work_max_dim) / float(max(dh, dw)))
    sw = max(32, int(round(dw * scale)))
    sh = max(32, int(round(dh * scale)))
    gray_s = cv2.resize(dec_gray, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else dec_gray

    out = img.copy()

    # 1. Remove solid dark connected components (desk/sleeve/paper-stack/curled corners)
    #    touching the outer 2% frame border. Morphological OPENING strips thin 1-2px text strokes
    #    and callout-box hairlines so shadows can NEVER bridge into printed text or center_labels.
    #    Guard against erasing genuine shadowed text regions by requiring dark median brightness,
    #    bounded area, and absence of local high-contrast printed text strokes.
    solid_dark_s = (gray_s < 205).astype(np.uint8)
    solid_opened = cv2.morphologyEx(
        solid_dark_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    # Also catch thin pitch-black desk triangles along top/bottom/outer borders (gray < 65)
    # using a smaller (3, 3) opening so thin desk wedges at page corners are removed cleanly.
    pitch_black_s = (gray_s < 65).astype(np.uint8)
    pitch_opened = cv2.morphologyEx(
        pitch_black_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    solid_opened = cv2.bitwise_or(solid_opened, pitch_opened)
    _, labels, stats_solid, _ = cv2.connectedComponentsWithStats(solid_opened, connectivity=8)

    local_bg_s = cv2.GaussianBlur(gray_s, (0, 0), sigmaX=7)
    text_stroke_s = (local_bg_s.astype(np.int16) - gray_s.astype(np.int16)) > 24
    img_area_s = float(sh * sw)

    bs = (binding_side or "auto").lower().strip()
    border_margin_x = max(2, int(sw * 0.02))
    border_margin_y = max(2, int(sh * 0.02))
    top_labels = set(np.unique(labels[:border_margin_y, :]).tolist())
    bot_labels = set(np.unique(labels[sh - border_margin_y :, :]).tolist())
    left_labels = set(np.unique(labels[:, :border_margin_x]).tolist())
    right_labels = set(np.unique(labels[:, sw - border_margin_x :]).tolist())
    border_labels = (top_labels | bot_labels | left_labels | right_labels) - {0}

    erase_solid = np.zeros((sh, sw), dtype=np.uint8)
    has_solid = False
    cy0, cy1 = int(sh * 0.22), int(sh * 0.78)
    cx0, cx1 = int(sw * 0.22), int(sw * 0.78)
    center_labels = set(np.unique(labels[cy0:cy1, cx0:cx1]).tolist())
    center_labels.discard(0)
    k_erode_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for lbl in border_labels:
        if lbl in center_labels:
            continue
        # Protect spine/gutter edge: skip border components touching ONLY the binding edge
        if bs == "left" and (lbl in left_labels) and not (lbl in top_labels or lbl in bot_labels or lbl in right_labels):
            continue
        if bs == "right" and (lbl in right_labels) and not (lbl in top_labels or lbl in bot_labels or lbl in left_labels):
            continue
        area_s = float(stats_solid[lbl, cv2.CC_STAT_AREA])
        if area_s > img_area_s * 0.15:
            continue
        x_c, y_c, bw_c, bh_c, _ = stats_solid[lbl]
        comp_bool = labels == lbl
        med_g = float(np.median(gray_s[comp_bool]))
        if med_g > 175.0:
            continue
        # Exempt thin pitch-black desk slivers strictly hugging the outer 4.2% border from
        # the false text_stroke_s abort (high-contrast white-paper step causes blur-gray > 24).
        is_thin_pitch_sliver = med_g < 50.0 and (
            (y_c + bh_c <= sh * 0.042)
            or (y_c >= sh * 0.958)
            or (bs != "left" and x_c + bw_c <= sw * 0.042)
            or (bs != "right" and x_c >= sw * 0.958)
        )
        if (not is_thin_pitch_sliver) and area_s >= 60.0:
            eroded_c = cv2.erode(comp_bool.astype(np.uint8), k_erode_3) > 0
            check_mask = eroded_c if int(np.count_nonzero(eroded_c)) >= 40 else comp_bool
            if float(np.mean(text_stroke_s[check_mask])) >= 0.015:
                continue
        erase_solid[comp_bool] = 255
        has_solid = True

    # 1b. Sweep only tiny isolated outer-margin specks strictly within outer 2.0% L/R, 2.0% T/B,
    #     or 3.5%x3.5% corners with a strict size cap so headers, page numbers, and dashed box
    #     borders near the margin are NEVER erased.
    dark_s = (gray_s < 238).astype(np.uint8)
    num_labels_raw, labels_raw, stats_raw, _ = cv2.connectedComponentsWithStats(dark_s, connectivity=8)
    erase_speck = np.zeros((sh, sw), dtype=np.uint8)
    has_speck = False
    for lbl in range(1, num_labels_raw):
        x, y, bw, bh, _ = stats_raw[lbl]
        if bw > sw * 0.035 or bh > sh * 0.08:
            continue
        in_outer_l = (x + bw) <= sw * 0.020 and bs != "left"
        in_outer_r = x >= sw * 0.980 and bs != "right"
        in_outer_lr = in_outer_l or in_outer_r
        in_outer_tb = (y + bh) <= sh * 0.020 or y >= sh * 0.980
        in_corner = (
            (((x + bw) <= sw * 0.035 and bs != "left") or (x >= sw * 0.965 and bs != "right"))
            and ((y + bh) <= sh * 0.035 or y >= sh * 0.965)
        )
        if in_outer_lr or in_outer_tb or in_corner:
            erase_speck[labels_raw == lbl] = 255
            has_speck = True

    if has_solid or has_speck:
        erase_s = np.zeros((sh, sw), dtype=np.uint8)
        if has_solid:
            erase_s |= cv2.dilate(erase_solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if has_speck:
            erase_s |= cv2.dilate(erase_speck, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        gray_s[erase_s > 0] = 255
        erase_full = cv2.resize(erase_s, (w, h), interpolation=cv2.INTER_NEAREST)
        if is_color:
            cv2.bitwise_or(out, cv2.cvtColor(erase_full, cv2.COLOR_GRAY2BGR), dst=out)
        else:
            cv2.bitwise_or(out, erase_full, dst=out)

    # 2. On horizontal books, trim facing-page slivers on extreme left (<16%) or right (>84%)
    #    when separated from main text by a clear whitespace valley (>= 1.8% width).
    if writing_mode == "horizontal":
        ink_s = (gray_s < 200).astype(np.float32)
        col_ink = np.mean(ink_s[int(sh * 0.08) : int(sh * 0.92), :], axis=0)
        col_smooth = cv2.GaussianBlur(col_ink.reshape(1, -1), (7, 1), 0).ravel()
        min_gap_s = max(4, int(sw * 0.018))

        left_cut_s = 0
        if bs != "left":
            run = 0
            for x in range(int(sw * 0.18), int(sw * 0.02), -1):
                if col_smooth[x] < 0.0025:
                    run += 1
                    if run >= min_gap_s and float(np.max(col_smooth[:x])) > 0.015:
                        left_cut_s = x + run // 2
                        break
                else:
                    run = 0

        right_cut_s = sw
        if bs != "right":
            run = 0
            for x in range(int(sw * 0.82), int(sw * 0.98)):
                if col_smooth[x] < 0.0025:
                    run += 1
                    if run >= min_gap_s and float(np.max(col_smooth[x:])) > 0.015:
                        right_cut_s = x - run // 2
                        break
                else:
                    run = 0

        if left_cut_s > 0:
            gray_s[:, :left_cut_s] = 255
            left_cut = int(round(left_cut_s * w / float(sw)))
            out[:, :left_cut] = white_fill
        if right_cut_s < sw:
            gray_s[:, right_cut_s:] = 255
            right_cut = int(round(right_cut_s * w / float(sw)))
            out[:, right_cut:] = white_fill

    # 3. Optional tight crop to remaining ink content (disabled by default to preserve physical trim ratio)
    if crop_to_ink:
        ys, xs = np.nonzero(gray_s < 235)
        if ys.size > 40 and xs.size > 40:
            sx = float(w) / float(sw)
            sy = float(h) / float(sh)
            pad_x = max(24, int(w * 0.035))
            pad_y = max(24, int(h * 0.035))
            x0 = max(0, int(np.percentile(xs, 0.2) * sx) - pad_x)
            x1 = min(w, int(np.percentile(xs, 99.8) * sx) + pad_x)
            y0 = max(0, int(np.percentile(ys, 0.2) * sy) - pad_y)
            y1 = min(h, int(np.percentile(ys, 99.8) * sy) + pad_y)
            if (x1 - x0) >= w * 0.40 and (y1 - y0) >= h * 0.40:
                out = out[y0:y1, x0:x1]

    return out
