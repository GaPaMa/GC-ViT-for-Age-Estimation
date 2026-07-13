import math
import random
from typing import Callable, Optional, Sequence, Tuple

import cv2
import numpy as np


# ----------------------------
# Utilities
# ----------------------------

def _to_uint8(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0, 255)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    return img


def _feather_mask(mask: np.ndarray, k: int = 21) -> np.ndarray:
    """Feather hard binary mask to soft alpha [0,1]."""
    if k % 2 == 0:
        k += 1
    mask = mask.astype(np.float32)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mmax = mask.max() or 1.0
    return (mask / mmax).astype(np.float32)


def _hist_match_simple(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Simple per-channel mean/std match of src to ref (RGB)."""
    out = src.astype(np.float32)
    for c in range(3):
        s = src[..., c].astype(np.float32)
        r = ref[..., c].astype(np.float32)
        s_std = s.std() or 1.0
        r_std = r.std() or 1.0
        out[..., c] = (s - s.mean()) * (r_std / s_std) + r.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def _mask_to_square_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return a square (y0, x0, y1, x1) bounding box that encloses the mask."""
    ys, xs = np.where(mask > 0.5)
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = mask.shape
    height = y1 - y0 + 1
    width = x1 - x0 + 1

    side = max(height, width)
    side = max(1, min(side, min(h, w)))

    cy = (y0 + y1) / 2.0
    cx = (x0 + x1) / 2.0
    y0 = int(round(cy - side / 2.0))
    x0 = int(round(cx - side / 2.0))

    y0 = max(0, min(y0, h - side))
    x0 = max(0, min(x0, w - side))
    y1 = y0 + side - 1
    x1 = x0 + side - 1
    return y0, x0, y1, x1


# ----------------------------
# Region templates (no external model required)
# ----------------------------

def _ellipse_mask(h: int, w: int, center: Tuple[float, float], axes: Tuple[float, float], angle: float = 0.0) -> np.ndarray:
    y, x = np.ogrid[:h, :w]
    cy, cx = center
    ay, ax = axes
    angle = math.radians(angle)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    yy = (y - cy)
    xx = (x - cx)
    x_rot =  cos_a * xx + sin_a * yy
    y_rot = -sin_a * xx + cos_a * yy
    mask = (x_rot**2) / (ax**2) + (y_rot**2) / (ay**2) <= 1.0
    return mask.astype(np.float32)


def templated_face_regions(h: int, w: int) -> dict:
    """Return a dict of plausible face subregion masks in image coords.
    Assumes the face is roughly centered (typical aligned crops)."""
    cy, cx = h * 0.50, w * 0.50
    # region sizes scale with image
    masks = {
        "forehead": _ellipse_mask(h, w, (h * 0.33, cx), (h * 0.16, w * 0.28)),
        "cheek_l": _ellipse_mask(h, w, (h * 0.55, w * 0.32), (h * 0.20, w * 0.18), angle=10),
        "cheek_r": _ellipse_mask(h, w, (h * 0.55, w * 0.68), (h * 0.20, w * 0.18), angle=-10),
        "mouth_chin": _ellipse_mask(h, w, (h * 0.75, cx), (h * 0.16, w * 0.28)),
        "nose": _ellipse_mask(h, w, (h * 0.55, cx), (h * 0.14, w * 0.10)),
    }
    # Slight random jitter to avoid seams being identical every time
    jitter = int(0.03 * min(h, w))
    if jitter > 0:
        for k, m in masks.items():
            dy = random.randint(-jitter, jitter)
            dx = random.randint(-jitter, jitter)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            masks[k] = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST)
    return masks


# ----------------------------
# Main augmentation class
# ----------------------------

class FaceRegionReplacer:
    """
    Segmented region replacement for faces.

    - Works in two modes:
      (A) self-flip replacement (no donor image needed)
      (B) donor replacement (requires donor_sampler)

    - Label mixing for regression: y' = (1-λ)*y_src + λ*y_donor, where λ is the replaced area fraction.

    Args:
      p: probability to apply augmentation per image
      use_donor_prob: probability to use donor mode (else self-flip)
      num_regions: int or (min,max) number of regions to replace
      age_tolerance: try to sample donors within ±t years (if donor_sampler supports filtering)
      color_match: 'simple' | 'none'
      feather: kernel size for soft mask edges (odd int); 0 disables feathering
      donor_sampler: callable(age: float) -> (donor_img_rgb: np.ndarray, donor_label: float)
      region_provider: callable(h,w)->dict[str, mask] (default templated regions)
      mix_labels: whether to mix labels when donor used
    """
    def __init__(
        self,
        p: float = 0.25,
        use_donor_prob: float = 0.6,
        num_regions: Sequence[int] | int = (1, 2),
        age_tolerance: int = 5,
        color_match: str = "simple",
        feather: int = 21,
        donor_sampler: Optional[Callable[[float, int], Tuple[np.ndarray, float]]] = None,
        region_provider: Optional[Callable[[int, int], dict]] = None,
        mix_labels: bool = True,
    ):
        self.p = p
        self.use_donor_prob = use_donor_prob
        if isinstance(num_regions, int):
            self.num_regions = (num_regions, num_regions)
        else:
            values = tuple(int(value) for value in num_regions)
            if len(values) != 2:
                raise ValueError("num_regions must be an integer or a two-item range")
            self.num_regions = values
        self.age_tolerance = age_tolerance
        self.color_match = color_match
        self.feather = feather
        self.donor_sampler = donor_sampler
        self.region_provider = region_provider or templated_face_regions
        self.mix_labels = mix_labels

    def _choose_regions(self, h: int, w: int) -> Tuple[np.ndarray, list]:
        masks = self.region_provider(h, w)
        kmin, kmax = self.num_regions
        if not 1 <= kmin <= kmax <= len(masks):
            raise ValueError(f"num_regions must satisfy 1 <= min <= max <= {len(masks)}")
        k = random.randint(kmin, kmax)
        names = random.sample(list(masks.keys()), k=k)
        m = np.clip(sum(masks[n] for n in names), 0, 1)
        return m.astype(np.float32), names

    def __call__(
        self,
        image_rgb: np.ndarray,
        label: float,
        rng: Optional[random.Random] = None,
        return_debug: bool = False,
    ):
        if rng is None:
            rng = random
        debug_out = None
        if return_debug:
            debug_out = {
                "applied": False,
                "donor_used": False,
                "region_names": [],
                "region_mask": None,
                "bbox": None,
            }
        if rng.random() > self.p:
            if return_debug:
                return image_rgb, label, debug_out
            return image_rgb, label

        h, w = image_rgb.shape[:2]
        region_mask, names = self._choose_regions(h, w)
        if return_debug:
            debug_out.update({
                "region_names": names,
                "region_mask": region_mask.copy(),
                "bbox": _mask_to_square_bbox(region_mask),
            })
        if region_mask.sum() < 1:
            if return_debug:
                return image_rgb, label, debug_out
            return image_rgb, label

        # Make a soft alpha mask
        alpha = _feather_mask(region_mask, k=max(self.feather, 1)) if self.feather > 0 else region_mask.astype(np.float32)
        alpha = alpha[..., None]  # HWC, 1 channel
        area_frac = float(region_mask.mean())  # proxy for λ
        if return_debug:
            debug_out.update({
                "applied": True,
                "alpha": alpha[..., 0].copy(),
                "area_frac": area_frac,
            })

        use_donor = (self.donor_sampler is not None) and (rng.random() < self.use_donor_prob)
        if use_donor:
            donor_img, donor_label = self.donor_sampler(label, self.age_tolerance)
            donor_img = cv2.resize(donor_img, (w, h), interpolation=cv2.INTER_LINEAR)
            src_patch = image_rgb
            don_patch = donor_img
            if self.color_match == "simple":
                don_patch = _hist_match_simple(don_patch, src_patch)
            blended = (1 - alpha) * image_rgb.astype(np.float32) + alpha * don_patch.astype(np.float32)
            out = _to_uint8(blended)
            new_label = (1 - area_frac) * label + area_frac * (float(donor_label) if self.mix_labels else label)
            if return_debug:
                debug_out.update({
                    "donor_used": True,
                    "donor_label": float(donor_label),
                    "donor_image_raw": donor_img.copy(),
                    "donor_image": don_patch.copy(),
                })
                return out, float(new_label), debug_out
            return out, float(new_label)
        else:
            # self-flip within same image
            flipped = cv2.flip(image_rgb, 1)
            blended = (1 - alpha) * image_rgb.astype(np.float32) + alpha * flipped.astype(np.float32)
            out = _to_uint8(blended)
            if return_debug:
                return out, label, debug_out
            return out, label
