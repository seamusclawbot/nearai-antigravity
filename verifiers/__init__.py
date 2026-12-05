"""Cryptographic verifiers for resolved NEAR AI Gateway contracts."""
from __future__ import annotations

from verifiers.e2ee import (
    E2EETransport,
    E2EEUnavailableError,
    e2ee_sdk_version,
    is_e2ee_available,
    supports_e2ee_path,
)
from verifiers.nvidia import verify_chutes_gpu_evidence, verify_nvidia_gpu_evidence
from verifiers.ohttp import verify_compose_manager_actions
from verifiers.signatures import hash_exact_bytes, verify_response_signature
from verifiers.tdx import compute_mr_config_id, replay_rtmr3, verify_tdx_quote

__all__ = [
    "E2EETransport",
    "E2EEUnavailableError",
    "compute_mr_config_id",
    "e2ee_sdk_version",
    "hash_exact_bytes",
    "is_e2ee_available",
    "replay_rtmr3",
    "supports_e2ee_path",
    "verify_chutes_gpu_evidence",
    "verify_compose_manager_actions",
    "verify_nvidia_gpu_evidence",
    "verify_response_signature",
    "verify_tdx_quote",
]
