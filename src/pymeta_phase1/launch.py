"""Set CUDA determinism prerequisites before any CUDA work."""

import os

SUPPORTED_CUBLAS_WORKSPACES = {":16:8"}
DEFAULT_CUBLAS_WORKSPACE = ":16:8"


def configure_cuda_environment():
    existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = DEFAULT_CUBLAS_WORKSPACE
    elif existing not in SUPPORTED_CUBLAS_WORKSPACES:
        raise ValueError(f"unsupported CUBLAS_WORKSPACE_CONFIG: {existing!r}")
    return os.environ["CUBLAS_WORKSPACE_CONFIG"]
