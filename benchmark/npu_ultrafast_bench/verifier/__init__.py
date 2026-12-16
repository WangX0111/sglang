"""Three-dimensional FP32-Golden accuracy verifier, static/runtime anti-cheat,
and built-in NPU Kernel Variant Zoo.
"""

from .metrics import (
    BlockDistributionCheck,
    LogprobDistributionCheck,
    SpeculativeAcceptCheck,
    ThreeDimThresholds,
    ThreeDimVerifier,
    ThreeDimVerifyReport,
)
from .trust_check import (
    RuntimeCheckResult,
    RuntimeTrustChecker,
    StaticTrustChecker,
    TrustCheckResult,
    TrustViolation,
    VerifierIntegrityError,
    VerifierSeal,
)
from .variant_zoo import (
    AdversarialCase,
    VariantSpec,
    get_adversarial_cases,
    get_variant_spec,
    list_variant_names,
    list_variant_specs,
)

__all__ = [
    "BlockDistributionCheck",
    "LogprobDistributionCheck",
    "SpeculativeAcceptCheck",
    "ThreeDimThresholds",
    "ThreeDimVerifier",
    "ThreeDimVerifyReport",
    "RuntimeCheckResult",
    "RuntimeTrustChecker",
    "StaticTrustChecker",
    "TrustCheckResult",
    "TrustViolation",
    "VerifierIntegrityError",
    "VerifierSeal",
    "AdversarialCase",
    "VariantSpec",
    "get_adversarial_cases",
    "get_variant_spec",
    "list_variant_names",
    "list_variant_specs",
]
