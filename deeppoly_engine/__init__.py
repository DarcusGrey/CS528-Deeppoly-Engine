"""
DeepPoly Verification Engine (POPL 2019)
Standalone Python/NumPy implementation of the DeepPoly Abstract Domain.
"""

from .bounds import Interval, LinearForm
from .domain import DeepPolyDomain, NeuronState, NeuronRegime
from .transformers import AffineTransformer, ReLUTransformer, SigmoidTanhTransformer
from .backsub import BackSubstitutionEngine, BackSubStep
from .verifier import DeepPolyVerifier, RobustnessReport, MarginResult
from .baselines import IBPVerifier, IBPReport
from .rotation import rotate_image, compute_rotation_interval_box, TracePartitioningVerifier, RotationVerificationReport

__all__ = [
    "Interval",
    "LinearForm",
    "DeepPolyDomain",
    "NeuronState",
    "NeuronRegime",
    "AffineTransformer",
    "ReLUTransformer",
    "SigmoidTanhTransformer",
    "BackSubstitutionEngine",
    "BackSubStep",
    "DeepPolyVerifier",
    "RobustnessReport",
    "MarginResult",
    "IBPVerifier",
    "IBPReport",
    "rotate_image",
    "compute_rotation_interval_box",
    "TracePartitioningVerifier",
    "RotationVerificationReport"
]
