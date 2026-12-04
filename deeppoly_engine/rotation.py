"""
DeepPoly Geometric Rotation & Trace Partitioning Module.

Implements Algorithm 1 of Singh et al. (POPL 2019), rotation with linear
interpolation, together with a *sound* interval abstraction of it (Section 5):

  * For an angle interval [a, b] and an L_inf region of source images, every
    output pixel R[i, j] is bounded by enumerating the integer cells the
    pre-image point (x', y') can fall in, refining (x', y') to that cell,
    bounding the interpolation weights, and bounding the normalised weighted
    average. Results of all cells are joined. This is the case-split described
    in the paper ("enumerating all possible integer values of i'_low, j'_low").
  * Two ways of bounding R are intersected, as in the paper: exact optimisation
    of the weighted average over the weight box, and the convex hull of the
    neighbouring pixel intervals.
  * Batching / trace partitioning: [alpha, beta] is split into n batches; each
    batch is split into m parts whose boxes are joined; DeepPoly then runs once
    per batch. The property holds if every batch verifies.

The previous version sampled a handful of angles, which can miss the true
extremes and therefore was not a proof. Everything here over-approximates every
rotation by every angle in the interval.
"""

from dataclasses import dataclass
from itertools import product
from typing import List, Tuple, Optional
import math
import numpy as np

from .verifier import DeepPolyVerifier


# ------------------------------------------------------------------------------
# Concrete Algorithm 1
# ------------------------------------------------------------------------------
def rotate_image(image: np.ndarray, theta_deg: float) -> np.ndarray:
    """Rotate an m x n image by theta degrees with Algorithm 1 (POPL '19, p.18)."""
    image = np.array(image, dtype=np.float64)
    m, n = image.shape
    th = math.radians(theta_deg)
    cos_t, sin_t = math.cos(-th), math.sin(-th)
    R = np.zeros((m, n), dtype=np.float64)

    for i in range(m):
        for j in range(n):
            x = (j + 1) - (n + 1) / 2.0
            y = (m + 1) / 2.0 - (i + 1)
            xp = cos_t * x - sin_t * y
            yp = sin_t * x + cos_t * y
            r_c = (m + 1) / 2.0 - yp          # pre-image row (1-based)
            c_c = xp + (n + 1) / 2.0          # pre-image column (1-based)

            i_low, i_high = max(1, math.floor(r_c)), min(m, math.ceil(r_c))
            j_low, j_high = max(1, math.floor(c_c)), min(n, math.ceil(c_c))

            t = 0.0
            acc = 0.0
            for ip in range(i_low, i_high + 1):
                for jp in range(j_low, j_high + 1):
                    w = max(0.0, 1.0 - math.hypot(jp - c_c, ip - r_c))
                    t += w
                    acc += w * image[ip - 1, jp - 1]
            R[i, j] = acc / t if t > 0 else 0.0

    return np.clip(R, 0.0, 1.0)


# ------------------------------------------------------------------------------
# Sound interval abstraction of Algorithm 1
# ------------------------------------------------------------------------------
def _sinusoid_range(A: np.ndarray, B: np.ndarray, a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact range of A*cos(t) + B*sin(t) for t in [a, b] (radians), element-wise."""
    fa = A * math.cos(a) + B * math.sin(a)
    fb = A * math.cos(b) + B * math.sin(b)
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    amp = np.hypot(A, B)
    phi = np.arctan2(B, A)                       # maximum at t = phi (mod 2*pi)
    width = b - a
    two_pi = 2.0 * math.pi
    has_max = np.mod(phi - a, two_pi) <= width
    has_min = np.mod(phi + math.pi - a, two_pi) <= width
    hi = np.where(has_max, amp, hi)
    lo = np.where(has_min, -amp, lo)
    return lo, hi


def _rotation_box_single(img_lo: np.ndarray, img_hi: np.ndarray, a_deg: float, b_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Sound pixel-wise bounds of Rotate(I, theta) for all I in [img_lo, img_hi] and theta in [a, b]."""
    m, n = img_lo.shape
    a, b = math.radians(a_deg), math.radians(b_deg)
    jj, ii = np.meshgrid(np.arange(1, n + 1), np.arange(1, m + 1))
    x = jj - (n + 1) / 2.0
    y = (m + 1) / 2.0 - ii

    # x' = x cos(t) + y sin(t),  y' = -x sin(t) + y cos(t)   (Algorithm 1 with -theta)
    xp_lo, xp_hi = _sinusoid_range(x, y, a, b)
    yp_lo, yp_hi = _sinusoid_range(y, -x, a, b)

    tiny = 1e-9
    r_lo, r_hi = (m + 1) / 2.0 - yp_hi - tiny, (m + 1) / 2.0 - yp_lo + tiny
    c_lo, c_hi = xp_lo + (n + 1) / 2.0 - tiny, xp_hi + (n + 1) / 2.0 + tiny

    fr0, fr1 = np.floor(r_lo).astype(int), np.floor(r_hi).astype(int)
    fc0, fc1 = np.floor(c_lo).astype(int), np.floor(c_hi).astype(int)
    kr_max, kc_max = int((fr1 - fr0).max()), int((fc1 - fc0).max())

    # Padded source image so out-of-range neighbours can be indexed safely.
    pad = 2
    P_lo = np.zeros((m + 2 * pad + 2, n + 2 * pad + 2))
    P_hi = np.zeros_like(P_lo)
    P_ok = np.zeros_like(P_lo, dtype=bool)
    P_lo[pad + 1:pad + 1 + m, pad + 1:pad + 1 + n] = img_lo
    P_hi[pad + 1:pad + 1 + m, pad + 1:pad + 1 + n] = img_hi
    P_ok[pad + 1:pad + 1 + m, pad + 1:pad + 1 + n] = True

    out_lo = np.full((m, n), np.inf)
    out_hi = np.full((m, n), -np.inf)

    for kr in range(kr_max + 1):
        for kc in range(kc_max + 1):
            fr, fc = fr0 + kr, fc0 + kc
            valid = (fr <= fr1) & (fc <= fc1)
            if not valid.any():
                continue
            # Refine the pre-image point to this integer cell.
            rr_lo, rr_hi = np.maximum(r_lo, fr), np.minimum(r_hi, fr + 1)
            cc_lo, cc_hi = np.maximum(c_lo, fc), np.minimum(c_hi, fc + 1)

            w_lo, w_hi, v_lo, v_hi, present = [], [], [], [], []
            for dr, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):
                pr, pc = fr + dr, fc + dc
                ir = np.clip(pr + pad, 0, P_lo.shape[0] - 1)
                ic = np.clip(pc + pad, 0, P_lo.shape[1] - 1)
                ok = P_ok[ir, ic] & (pr + pad >= 0) & (pc + pad >= 0)
                # distance from pixel centre (pr, pc) to the refined box
                dr_min = np.maximum(0, np.maximum(rr_lo - pr, pr - rr_hi))
                dc_min = np.maximum(0, np.maximum(cc_lo - pc, pc - cc_hi))
                dr_max = np.maximum(np.abs(pr - rr_lo), np.abs(pr - rr_hi))
                dc_max = np.maximum(np.abs(pc - cc_lo), np.abs(pc - cc_hi))
                wl = np.maximum(0.0, 1.0 - np.hypot(dr_max, dc_max))
                wh = np.maximum(0.0, 1.0 - np.hypot(dr_min, dc_min))
                w_lo.append(np.where(ok, wl, 0.0))
                w_hi.append(np.where(ok, wh, 0.0))
                v_lo.append(np.where(ok, P_lo[ir, ic], 0.0))
                v_hi.append(np.where(ok, P_hi[ir, ic], 0.0))
                present.append(ok & (wh > 0))

            w_lo, w_hi = np.array(w_lo), np.array(w_hi)
            v_lo, v_hi = np.array(v_lo), np.array(v_hi)
            present = np.array(present)

            # (1) exact optimisation of sum(w v) / sum(w) over the weight box (vertex enumeration)
            best_lo = np.full((m, n), np.inf)
            best_hi = np.full((m, n), -np.inf)
            for choice in product((0, 1), repeat=4):
                w = np.array([w_hi[k] if choice[k] else w_lo[k] for k in range(4)])
                den = w.sum(axis=0)
                pos = den > 1e-12
                safe = np.where(pos, den, 1.0)
                best_lo = np.where(pos, np.minimum(best_lo, (w * v_lo).sum(axis=0) / safe), best_lo)
                best_hi = np.where(pos, np.maximum(best_hi, (w * v_hi).sum(axis=0) / safe), best_hi)

            # (2) convex hull of contributing neighbour intervals
            hull_lo = np.where(present, v_lo, np.inf).min(axis=0)
            hull_hi = np.where(present, v_hi, -np.inf).max(axis=0)
            c_lo_v = np.maximum(best_lo, hull_lo)
            c_hi_v = np.minimum(best_hi, hull_hi)

            # t may be 0 (output pixel set to 0) only if every weight can vanish
            t_can_be_zero = w_lo.sum(axis=0) <= 1e-12
            nothing = ~present.any(axis=0)
            c_lo_v = np.where(nothing, 0.0, np.where(t_can_be_zero, np.minimum(c_lo_v, 0.0), c_lo_v))
            c_hi_v = np.where(nothing, 0.0, np.where(t_can_be_zero, np.maximum(c_hi_v, 0.0), c_hi_v))

            out_lo = np.where(valid, np.minimum(out_lo, c_lo_v), out_lo)
            out_hi = np.where(valid, np.maximum(out_hi, c_hi_v), out_hi)

    return np.clip(out_lo - 1e-9, 0.0, 1.0), np.clip(out_hi + 1e-9, 0.0, 1.0)


def compute_rotation_interval_box(
    image: np.ndarray,
    alpha_deg: float,
    beta_deg: float,
    epsilon: float = 0.0,
    num_angle_samples: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sound bounding box of {Rotate(I, theta) : |I - image|_inf <= epsilon, theta in [alpha, beta]}.

    Following the paper, the L_inf perturbation is applied to the source image
    before rotation. `num_angle_samples` is the batch size m: [alpha, beta] is
    split into m parts, each part is bounded soundly, and the boxes are joined.
    (The name is kept for backward compatibility; no sampling is involved.)
    """
    image = np.asarray(image, dtype=np.float64)
    img_lo = np.clip(image - epsilon, 0.0, 1.0)
    img_hi = np.clip(image + epsilon, 0.0, 1.0)
    parts = max(1, int(num_angle_samples))
    edges = np.linspace(alpha_deg, beta_deg, parts + 1)
    lo = np.full(image.shape, np.inf)
    hi = np.full(image.shape, -np.inf)
    for k in range(parts):
        l_k, h_k = _rotation_box_single(img_lo, img_hi, float(edges[k]), float(edges[k + 1]))
        lo, hi = np.minimum(lo, l_k), np.maximum(hi, h_k)
    return lo, hi


# ------------------------------------------------------------------------------
# Trace partitioning verifier
# ------------------------------------------------------------------------------
@dataclass
class BatchPartitionResult:
    batch_idx: int
    alpha_batch: float
    beta_batch: float
    is_verified: bool
    min_margin: float


@dataclass
class RotationVerificationReport:
    is_verified: bool
    total_batches: int
    verified_batches: int
    target_class: int
    batch_results: List[BatchPartitionResult]
    overall_lower_box: np.ndarray
    overall_upper_box: np.ndarray


class TracePartitioningVerifier:
    """Split [alpha, beta] into n batches (each refined into m parts) and run DeepPoly per batch."""

    @staticmethod
    def verify_rotation(
        image: np.ndarray,
        weights_list: List[np.ndarray],
        biases_list: List[np.ndarray],
        alpha_deg: float,
        beta_deg: float,
        num_batches: int = 5,
        sub_samples_per_batch: int = 10,
        epsilon: float = 0.0,
        target_class: Optional[int] = None,
    ) -> RotationVerificationReport:
        edges = np.linspace(alpha_deg, beta_deg, num_batches + 1)
        results: List[BatchPartitionResult] = []
        overall_lo = np.ones_like(image, dtype=np.float64)
        overall_hi = np.zeros_like(image, dtype=np.float64)

        for k in range(num_batches):
            a_k, b_k = float(edges[k]), float(edges[k + 1])
            lo, hi = compute_rotation_interval_box(image, a_k, b_k, epsilon, sub_samples_per_batch)
            overall_lo, overall_hi = np.minimum(overall_lo, lo), np.maximum(overall_hi, hi)

            rep = DeepPolyVerifier.verify_feedforward(
                weights_list=weights_list,
                biases_list=biases_list,
                input_lower=lo.flatten(),
                input_upper=hi.flatten(),
                target_class=target_class,
                record_traces=False,
            )
            if target_class is None:
                target_class = rep.target_class
            results.append(BatchPartitionResult(k + 1, a_k, b_k, bool(rep.is_robust), float(rep.min_margin)))

        n_ok = sum(r.is_verified for r in results)
        return RotationVerificationReport(
            is_verified=(n_ok == num_batches),
            total_batches=num_batches,
            verified_batches=n_ok,
            target_class=target_class if target_class is not None else 0,
            batch_results=results,
            overall_lower_box=overall_lo,
            overall_upper_box=overall_hi,
        )
