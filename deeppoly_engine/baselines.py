"""
Baseline Comparative Verifiers:
Implements Interval Bound Propagation (IBP / Box Domain) to illustrate
over-approximation errors and demonstrate DeepPoly's precision advantage.
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from .bounds import Interval


@dataclass
class IBPReport:
    is_robust: bool
    target_class: int
    predicted_class: int
    output_intervals: List[Interval]
    margins: List[Tuple[int, float, float]]  # (competitor_class, lower_margin, upper_margin)
    min_margin: float


class IBPVerifier:
    """
    Standard Interval Bound Propagation (Box Abstract Domain).
    Propagates intervals independently through layers without relational tracking.
    """

    @staticmethod
    def verify_feedforward(
        weights_list: List[np.ndarray],
        biases_list: List[np.ndarray],
        input_lower: np.ndarray,
        input_upper: np.ndarray,
        target_class: Optional[int] = None,
        activation: str = "relu"
    ) -> IBPReport:
        num_inputs = len(input_lower)
        curr_l = input_lower.copy().astype(np.float64)
        curr_u = input_upper.copy().astype(np.float64)

        num_layers = len(weights_list)

        for layer_idx in range(num_layers):
            W = weights_list[layer_idx].astype(np.float64)
            b = biases_list[layer_idx].astype(np.float64)
            is_last = (layer_idx == num_layers - 1)

            # Affine forward interval propagation
            # W+ = max(W, 0), W- = min(W, 0)
            W_pos = np.maximum(0.0, W)
            W_neg = np.minimum(0.0, W)

            new_l = W_pos @ curr_l + W_neg @ curr_u + b
            new_u = W_pos @ curr_u + W_neg @ curr_l + b

            if not is_last:
                if activation.lower() == "relu":
                    curr_l = np.maximum(0.0, new_l)
                    curr_u = np.maximum(0.0, new_u)
                elif activation.lower() == "sigmoid":
                    curr_l = 1.0 / (1.0 + np.exp(-np.clip(new_l, -50, 50)))
                    curr_u = 1.0 / (1.0 + np.exp(-np.clip(new_u, -50, 50)))
                elif activation.lower() == "tanh":
                    curr_l = np.tanh(np.clip(new_l, -50, 50))
                    curr_u = np.tanh(np.clip(new_u, -50, 50))
            else:
                curr_l = new_l
                curr_u = new_u

        output_intervals = [Interval(float(curr_l[i]), float(curr_u[i])) for i in range(len(curr_l))]
        
        # Clean midpoint prediction
        clean_out = 0.5 * (curr_l + curr_u)
        predicted_class = int(np.argmax(clean_out))
        if target_class is None:
            target_class = predicted_class

        # Independent margin computation: l(x_k - x_j) = l(x_k) - u(x_j)
        margins = []
        for j in range(len(output_intervals)):
            if j == target_class:
                continue
            margin_low = output_intervals[target_class].lower - output_intervals[j].upper
            margin_high = output_intervals[target_class].upper - output_intervals[j].lower
            margins.append((j, float(margin_low), float(margin_high)))

        min_margin = min([m[1] for m in margins]) if margins else 0.0
        is_robust = all(m[1] > 0.0 for m in margins)

        return IBPReport(
            is_robust=is_robust,
            target_class=target_class,
            predicted_class=predicted_class,
            output_intervals=output_intervals,
            margins=margins,
            min_margin=min_margin
        )
