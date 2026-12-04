"""
DeepPoly Robustness Verifier:
Performs end-to-end abstract interpretation, computes certified output margin bounds,
and constructs formal safety certificates.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from .bounds import Interval, LinearForm
from .domain import DeepPolyDomain, NeuronState, NeuronRegime
from .transformers import AffineTransformer, ReLUTransformer, SigmoidTanhTransformer
from .backsub import BackSubstitutionEngine


@dataclass
class MarginResult:
    competitor_class: int
    target_class: int
    symbolic_lower: str
    concrete_lower: float
    concrete_upper: float
    is_positive: bool  # True if concrete_lower > 0


@dataclass
class RobustnessReport:
    is_robust: bool
    target_class: int
    predicted_class: int
    clean_logits: np.ndarray
    domain: DeepPolyDomain
    output_indices: List[int]
    margins: List[MarginResult]
    min_margin: float
    total_neurons: int
    active_neurons: int
    inactive_neurons: int
    crossing_neurons: int
    layer_stats: List[Dict[str, Any]]
    backsub_traces: Dict[str, Any] = field(default_factory=dict)


class DeepPolyVerifier:
    """
    End-to-end formal certification engine for Feedforward Neural Networks.
    """

    @staticmethod
    def verify_feedforward(
        weights_list: List[np.ndarray],
        biases_list: List[np.ndarray],
        input_lower: np.ndarray,
        input_upper: np.ndarray,
        target_class: Optional[int] = None,
        activation: str = "relu",
        input_names: Optional[List[str]] = None,
        record_traces: bool = True
    ) -> RobustnessReport:
        """
        Runs complete DeepPoly abstract interpretation on a multi-layer feedforward network.
        
        Args:
            weights_list: List of weight matrices [W_1, W_2, ..., W_L]
            biases_list: List of bias vectors [b_1, b_2, ..., b_L]
            input_lower: 1D array of input lower bounds
            input_upper: 1D array of input upper bounds
            target_class: Index of class to prove robust (defaults to argmax of clean center prediction)
            activation: Activation function ("relu", "sigmoid", "tanh")
            input_names: Optional custom names for input variables
            record_traces: Whether to store back-substitution step history
        """
        num_inputs = len(input_lower)
        input_intervals = [Interval(float(input_lower[i]), float(input_upper[i])) for i in range(num_inputs)]
        
        domain = DeepPolyDomain(num_inputs=num_inputs, input_intervals=input_intervals, input_names=input_names)
        num_layers = len(weights_list)

        curr_input_indices = list(range(num_inputs))
        layer_stats = []

        # -----------------------------------------------------------------
        # Forward Abstract Interpretation Pass
        # -----------------------------------------------------------------
        for layer_idx in range(num_layers):
            W = weights_list[layer_idx]
            b = biases_list[layer_idx]
            is_last_layer = (layer_idx == num_layers - 1)

            # 1. Affine Transformation
            affine_names = [f"x{domain.total_vars + i + 1}" for i in range(len(b))]
            affine_indices = AffineTransformer.transform_layer(
                domain=domain,
                weights=W,
                biases=b,
                input_var_indices=curr_input_indices,
                output_names=affine_names,
                layer_idx=layer_idx + 1
            )

            # 2. Activation Function (if not last layer)
            if not is_last_layer:
                act_indices = []
                num_active = 0
                num_inactive = 0
                num_crossing = 0

                for idx in affine_indices:
                    act_name = f"x{domain.total_vars + 1}"
                    if activation.lower() == "relu":
                        act_idx = ReLUTransformer.transform_neuron(
                            domain=domain,
                            input_var_idx=idx,
                            output_name=act_name,
                            layer_idx=layer_idx + 1
                        )
                    elif activation.lower() in ["sigmoid", "tanh"]:
                        act_idx = SigmoidTanhTransformer.transform_neuron(
                            domain=domain,
                            input_var_idx=idx,
                            kind=activation.lower(),
                            output_name=act_name,
                            layer_idx=layer_idx + 1
                        )
                    else:
                        raise ValueError(f"Unsupported activation: {activation}")

                    st = domain.neurons[act_idx]
                    if st.regime == NeuronRegime.RELU_ACTIVE:
                        num_active += 1
                    elif st.regime == NeuronRegime.RELU_INACTIVE:
                        num_inactive += 1
                    elif st.regime == NeuronRegime.RELU_CROSSING:
                        num_crossing += 1

                    act_indices.append(act_idx)

                layer_stats.append({
                    "layer": layer_idx + 1,
                    "num_neurons": len(affine_indices),
                    "active": num_active,
                    "inactive": num_inactive,
                    "crossing": num_crossing
                })
                curr_input_indices = act_indices
            else:
                output_indices = affine_indices

        # Compute clean prediction at midpoint of input region
        mid_input = 0.5 * (input_lower + input_upper)
        curr_val = mid_input
        for layer_idx in range(num_layers):
            W = weights_list[layer_idx]
            b = biases_list[layer_idx]
            curr_val = W @ curr_val + b
            if layer_idx < num_layers - 1:
                if activation.lower() == "relu":
                    curr_val = np.maximum(0, curr_val)
                elif activation.lower() == "sigmoid":
                    curr_val = 1.0 / (1.0 + np.exp(-np.clip(curr_val, -50, 50)))
                elif activation.lower() == "tanh":
                    curr_val = np.tanh(np.clip(curr_val, -50, 50))
        clean_logits = curr_val
        predicted_class = int(np.argmax(clean_logits))

        if target_class is None:
            target_class = predicted_class

        # -----------------------------------------------------------------
        # Margin Verification Pass: x_{target} - x_j > 0
        # -----------------------------------------------------------------
        margins: List[MarginResult] = []
        backsub_traces = {}
        target_var_idx = output_indices[target_class]

        for c_idx, out_idx in enumerate(output_indices):
            if c_idx == target_class:
                continue

            # Create difference variable: x_diff = x_{target} - x_{c_idx}
            dim = domain.total_vars
            diff_coeffs = np.zeros(dim, dtype=np.float64)
            diff_coeffs[target_var_idx] = 1.0
            diff_coeffs[out_idx] = -1.0
            diff_form = LinearForm(coeffs=diff_coeffs, bias=0.0)

            # Back-substitute through network to compute tight concrete lower bound
            diff_intv, trace = BackSubstitutionEngine.backsubstitute(
                domain=domain,
                initial_lower_form=diff_form,
                initial_upper_form=diff_form,
                record_trace=record_traces
            )

            margin_name = f"margin_{c_idx}"
            backsub_traces[margin_name] = trace

            margins.append(
                MarginResult(
                    competitor_class=c_idx,
                    target_class=target_class,
                    symbolic_lower=f"x_{target_var_idx + 1} - x_{out_idx + 1}",
                    concrete_lower=diff_intv.lower,
                    concrete_upper=diff_intv.upper,
                    is_positive=(diff_intv.lower > 0.0)
                )
            )

        min_margin = min([m.concrete_lower for m in margins]) if margins else 0.0
        is_robust = (clean_logits[target_class] == np.max(clean_logits)) and all(m.is_positive for m in margins)

        # Compute aggregate neuron stats
        total_neurons = sum([s.get("num_neurons", 0) for s in layer_stats])
        total_active = sum([s.get("active", 0) for s in layer_stats])
        total_inactive = sum([s.get("inactive", 0) for s in layer_stats])
        total_crossing = sum([s.get("crossing", 0) for s in layer_stats])

        return RobustnessReport(
            is_robust=is_robust,
            target_class=target_class,
            predicted_class=predicted_class,
            clean_logits=clean_logits,
            domain=domain,
            output_indices=output_indices,
            margins=margins,
            min_margin=min_margin,
            total_neurons=total_neurons,
            active_neurons=total_active,
            inactive_neurons=total_inactive,
            crossing_neurons=total_crossing,
            layer_stats=layer_stats,
            backsub_traces=backsub_traces
        )
