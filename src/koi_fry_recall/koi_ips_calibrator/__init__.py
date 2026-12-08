"""IPS exposure debiasing, shifted LogSumExp temperature calibration, and free-energy OOD rejection."""

from .contracts import (
    CalibratedLotCandidate,
    CalibrationInputCandidate,
    CalibrationResult,
    IpsCalibrationProfile,
)
from .service import (
    KoiIpsCalibratorService,
    compute_ece,
    compute_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CalibratedLotCandidate",
    "CalibrationInputCandidate",
    "CalibrationResult",
    "IpsCalibrationProfile",
    "KoiIpsCalibratorService",
    "compute_ece",
    "compute_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
]
