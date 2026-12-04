"""
Unit Test: Rotation Algorithm 1 and Trace Partitioning
"""

import pytest
import numpy as np
from deeppoly_engine.rotation import rotate_image, compute_rotation_interval_box, TracePartitioningVerifier


def test_rotation_identity():
    # 5x5 test image
    img = np.zeros((5, 5), dtype=np.float64)
    img[2, 2] = 1.0  # Center pixel

    # Rotate by 0 degrees should return the identical image
    rot0 = rotate_image(img, 0.0)
    assert np.allclose(img, rot0, atol=1e-5), "0-degree rotation must equal original image"


def test_rotation_interval_bounding():
    # 6x6 test image
    img = np.zeros((6, 6), dtype=np.float64)
    img[2:4, 2:4] = 0.8

    low_box, high_box = compute_rotation_interval_box(
        image=img,
        alpha_deg=-10.0,
        beta_deg=10.0,
        epsilon=0.01,
        num_angle_samples=15
    )

    # Invariant: low_box <= original <= high_box
    assert np.all(low_box <= img + 0.01 + 1e-6)
    assert np.all(high_box >= img - 0.01 - 1e-6)
    assert np.all(low_box <= high_box)
    print("\n[SUCCESS] Rotation bounding boxes validated!")


def test_trace_partitioning_verifier():
    # Synthetic 2-layer network for 4x4 image
    img = np.zeros((4, 4), dtype=np.float64)
    img[1:3, 1:3] = 1.0
    W1 = np.ones((2, 16), dtype=np.float64) * 0.1
    b1 = np.zeros(2, dtype=np.float64)
    W2 = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    b2 = np.array([1.0, 0.0], dtype=np.float64)

    report = TracePartitioningVerifier.verify_rotation(
        image=img,
        weights_list=[W1, W2],
        biases_list=[b1, b2],
        alpha_deg=-5.0,
        beta_deg=5.0,
        num_batches=2,
        sub_samples_per_batch=3,
        epsilon=0.01,
        target_class=0
    )
    assert report.total_batches == 2
    assert len(report.batch_results) == 2
    assert report.overall_lower_box.shape == (4, 4)
    assert report.overall_upper_box.shape == (4, 4)


if __name__ == "__main__":
    test_rotation_identity()
    test_rotation_interval_bounding()


def test_rotation_box_is_sound_for_every_angle():
    """The interval box must contain Rotate(I, theta) for any theta in range and any I in the eps-ball."""
    rng = np.random.default_rng(0)
    img = np.zeros((10, 10), dtype=np.float64)
    img[3:7, 2:8] = rng.uniform(0.3, 1.0, size=(4, 6))
    alpha, beta, eps = -7.0, 9.0, 0.02
    lo, hi = compute_rotation_interval_box(img, alpha, beta, epsilon=eps, num_angle_samples=4)
    thetas = list(np.linspace(alpha, beta, 41)) + list(rng.uniform(alpha, beta, 40))
    for th in thetas:
        noisy = np.clip(img + rng.uniform(-eps, eps, size=img.shape), 0.0, 1.0)
        rot = rotate_image(noisy, th)
        assert np.all(rot >= lo - 1e-7) and np.all(rot <= hi + 1e-7), f"unsound at theta={th}"


def test_rotation_box_is_exact_at_a_single_angle():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, size=(8, 8))
    lo, hi = compute_rotation_interval_box(img, 12.0, 12.0, epsilon=0.0, num_angle_samples=1)
    rot = rotate_image(img, 12.0)
    assert np.allclose(lo, rot, atol=1e-6) and np.allclose(hi, rot, atol=1e-6)
