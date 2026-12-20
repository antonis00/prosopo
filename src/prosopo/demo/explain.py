"""Model-agnostic explanation heatmaps for the expression classifier.

Both methods only need a differentiable (SmoothGrad) or callable (occlusion) function from a
normalised image batch ``(B, 3, H, W)`` to class logits, so they work with any timm backbone
(CNN or ViT) without hooks into its internals.

* **SmoothGrad** (Smilkov, D., Thorat, N., Kim, B., Viegas, F., & Wattenberg, M. (2017).
  SmoothGrad: removing noise by adding noise. arXiv:1706.03825): the gradient of the target
  logit with respect to the input pixels (Simonyan, K., Vedaldi, A., & Zisserman, A. (2014).
  Deep inside convolutional networks: visualising image classification models and saliency
  maps. ICLR workshop, arXiv:1312.6034), averaged over ``n`` copies of the input with
  Gaussian noise of ``sigma`` x (input range). The map is the channel-wise maximum of the
  absolute averaged gradient, lightly blurred.
* **Occlusion sensitivity** (Zeiler, M. D., & Fergus, R. (2014). Visualizing and
  understanding convolutional networks. ECCV 2014): slide a grey patch over the image and
  record how much the target class probability drops; each pixel gets the mean drop of the
  patches covering it.

A heatmap shows which pixels the *model* relies on for the class it outputs. It says nothing
about what the person feels, and a plausible-looking map does not make a prediction right.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
import torch

Forward = Callable[[torch.Tensor], torch.Tensor]


def logits_of(out) -> torch.Tensor:
    """Accept a tensor or a model output with a ``logits`` attribute (e.g. ExpressionNet)."""
    return out if isinstance(out, torch.Tensor) else out.logits


def normalise(m: np.ndarray, blur_frac: float = 0.0, pct: float = 99.0) -> np.ndarray:
    """Optional Gaussian blur (sigma = blur_frac x side), then scale to [0, 1] by a percentile."""
    m = np.asarray(m, dtype=np.float32)
    if blur_frac > 0:
        s = blur_frac * max(m.shape)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=s, sigmaY=s)
    m = m - float(np.min(m))
    hi = float(np.percentile(m, pct))
    if hi <= 1e-12:
        hi = float(np.max(m))
    return np.clip(m / hi, 0, 1) if hi > 1e-12 else np.zeros_like(m)


def smoothgrad(
    forward: Forward,
    x: torch.Tensor,
    target: int,
    n_samples: int = 8,
    sigma: float = 0.15,
    batch_size: int = 4,
    seed: int = 0,
    blur_frac: float = 0.03,
) -> np.ndarray:
    """(H, W) SmoothGrad saliency in [0, 1] for one normalised image ``x`` of shape (3, H, W)."""
    if x.ndim != 3:
        raise ValueError("x must be (3, H, W)")
    n_samples = max(1, int(n_samples))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale = float(sigma * (x.max() - x.min()).item())
    total = torch.zeros_like(x)
    done = 0
    while done < n_samples:
        b = min(batch_size, n_samples - done)
        noise = torch.randn((b, *x.shape), generator=gen).to(x.device, x.dtype) * scale
        xb = (x.unsqueeze(0) + noise).detach().requires_grad_(True)
        with torch.enable_grad():
            logit = logits_of(forward(xb))[:, target].sum()
            (g,) = torch.autograd.grad(logit, xb)
        total += g.sum(0).detach()
        done += b
    sal = (total / n_samples).abs().amax(0).cpu().numpy()
    return normalise(sal, blur_frac)


@torch.no_grad()
def occlusion(
    forward: Forward,
    x: torch.Tensor,
    target: int,
    patch_frac: float = 0.2,
    stride_frac: float = 0.1,
    fill: float = 0.0,
    batch_size: int = 32,
) -> np.ndarray:
    """(H, W) occlusion sensitivity in [0, 1]: mean drop of P(target) under a sliding patch.

    ``fill`` is the patch value in normalised input space (0 = the dataset mean colour).
    """
    if x.ndim != 3:
        raise ValueError("x must be (3, H, W)")
    _, h, w = x.shape
    ph, pw = max(1, round(patch_frac * h)), max(1, round(patch_frac * w))
    sh, sw = max(1, round(stride_frac * h)), max(1, round(stride_frac * w))
    ys = list(range(0, max(1, h - ph) + 1, sh))
    xs = list(range(0, max(1, w - pw) + 1, sw))
    if ys[-1] != h - ph:
        ys.append(max(0, h - ph))
    if xs[-1] != w - pw:
        xs.append(max(0, w - pw))
    p0 = logits_of(forward(x.unsqueeze(0))).softmax(-1)[0, target].item()
    pos = [(y, xx) for y in ys for xx in xs]
    drops = []
    for i in range(0, len(pos), batch_size):
        chunk = pos[i : i + batch_size]
        xb = x.unsqueeze(0).repeat(len(chunk), 1, 1, 1)
        for j, (y, xx) in enumerate(chunk):
            xb[j, :, y : y + ph, xx : xx + pw] = fill
        drops.append(p0 - logits_of(forward(xb)).softmax(-1)[:, target])
    d = torch.cat(drops).cpu().numpy()
    acc = np.zeros((h, w), np.float64)
    cnt = np.zeros((h, w), np.float64)
    for (y, xx), v in zip(pos, d, strict=True):
        acc[y : y + ph, xx : xx + pw] += v
        cnt[y : y + ph, xx : xx + pw] += 1
    m = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    return normalise(np.clip(m, 0, None), blur_frac=0.03)


METHODS = ("smoothgrad", "occlusion")


def explain(
    forward: Forward, x: torch.Tensor, target: int, method: str = "smoothgrad", **kw
) -> np.ndarray:
    if method == "smoothgrad":
        return smoothgrad(forward, x, target, **kw)
    if method == "occlusion":
        return occlusion(forward, x, target, **kw)
    raise ValueError(f"method must be one of {METHODS}")


# --- colour and geometry -------------------------------------------------------------------

# Perceptually ordered dark-to-bright ramp (black-red-yellow-white "inferno"-like), as RGB.
_STOPS = np.array(
    [
        [0.00, 0, 0, 4],
        [0.25, 87, 16, 110],
        [0.50, 188, 55, 84],
        [0.75, 249, 142, 9],
        [1.00, 252, 255, 164],
    ],
    dtype=np.float32,
)


def colorize(m: np.ndarray, alpha_gamma: float = 1.5, floor: float = 0.25) -> np.ndarray:
    """(H, W) map in [0, 1] -> (H, W, 4) uint8 RGBA.

    Alpha grows with the value (``((m - floor) / (1 - floor)) ** alpha_gamma``), so the
    least important pixels stay fully transparent and the face remains visible.
    """
    m = np.clip(np.asarray(m, dtype=np.float32), 0, 1)
    rgb = np.stack([np.interp(m, _STOPS[:, 0], _STOPS[:, k]) for k in (1, 2, 3)], axis=-1)
    a = 255 * np.power(np.clip((m - floor) / (1 - floor), 0, 1), alpha_gamma)
    return np.concatenate([rgb, a[..., None]], axis=-1).round().astype(np.uint8)


def blend(rgb: np.ndarray, m: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Heatmap over an RGB uint8 image (for the crop thumbnail)."""
    rgba = colorize(m).astype(np.float32)
    a = alpha * rgba[..., 3:4] / 255
    return (rgb.astype(np.float32) * (1 - a) + rgba[..., :3] * a).round().astype(np.uint8)


def align_matrix(
    box: tuple[float, float, float, float],
    landmarks: np.ndarray | None,
    size: int,
    margin: float = 0.25,
) -> np.ndarray:
    """2x3 affine matrix (frame -> aligned crop) matching ``prosopo.data.face.align_face``."""
    from prosopo.data.face import _TEMPLATE_112

    if landmarks is not None:
        scale = size / 112.0 / (1.0 + margin)
        offset = size * (1.0 - 1.0 / (1.0 + margin)) / 2.0
        dst = _TEMPLATE_112 * scale + offset
        m, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), dst)
        if m is not None:
            return m.astype(np.float64)
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    side = round(max(w, h) * (1.0 + margin))
    x0, y0 = round(cx - side / 2), round(cy - side / 2)
    s = size / side
    return np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], dtype=np.float64)


def to_frame(m: np.ndarray, matrix: np.ndarray, frame_hw: tuple[int, int]) -> np.ndarray:
    """Warp a crop-space map back to frame coordinates (zero outside the crop)."""
    h, w = frame_hw
    inv = cv2.invertAffineTransform(matrix)
    return cv2.warpAffine(
        np.asarray(m, np.float32), inv, (w, h), flags=cv2.INTER_LINEAR, borderValue=0
    )


def png_data_url(img: np.ndarray) -> str:
    """RGB or RGBA uint8 array -> ``data:image/png;base64,...`` (encoded in memory)."""
    import base64

    if img.ndim == 3 and img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    elif img.ndim == 3:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        bgr = img
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def grid(m: np.ndarray, n: int = 16) -> list[list[float]]:
    """Coarse n x n average of a map, for clients that prefer numbers to PNGs."""
    small = cv2.resize(np.asarray(m, np.float32), (n, n), interpolation=cv2.INTER_AREA)
    return [[round(float(v), 4) for v in row] for row in small]


__all__ = [
    "METHODS",
    "align_matrix",
    "blend",
    "colorize",
    "explain",
    "grid",
    "logits_of",
    "normalise",
    "occlusion",
    "png_data_url",
    "smoothgrad",
    "to_frame",
]
