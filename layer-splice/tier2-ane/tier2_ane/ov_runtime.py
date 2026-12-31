"""OpenVINO stage provider for the Neural Conductor (Intel iGPU / NPU).

The Apple ANE path submits an ANEC program through libane_python.so. On
non-Apple hosts (Intel Core Ultra: Arc iGPU via ``intel_gpu`` or AI Boost NPU
via ``intel_vpu``) the same fp16 matmul(+ReLU) stages are compiled with the
OpenVINO graph compiler and executed through the GPU/NPU plugin.

Backend names accepted by :class:`tier2_ane.ane_runtime.Tier2NeuralEngine`:
``igpu`` / ``ov-gpu`` (device GPU), ``npu`` / ``ov-npu`` (device NPU) and
``ov`` (first available of GPU, NPU, CPU). The compiled stages expose the same
``in_view`` / ``out_view`` / ``run()`` / ``close()`` surface as the ANE
``_PreparedStage``, so the engine's projection path is unchanged.
"""

from __future__ import annotations

import numpy as np

OV_BACKEND_DEVICES = {
    "igpu": "GPU",
    "ov-gpu": "GPU",
    "npu": "NPU",
    "ov-npu": "NPU",
    "ov": "auto",
}


def _load_openvino():
    try:
        import openvino as ov
        import openvino.opset13 as ops
    except Exception as exc:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "OpenVINO is required for the ov/igpu/npu backend (pip install openvino)"
        ) from exc
    return ov, ops


def resolve_ov_device(backend: str, core) -> str:
    """Map a backend name to a concrete OpenVINO device string."""
    wanted = OV_BACKEND_DEVICES[backend]
    available = list(core.available_devices)
    if wanted != "auto":
        if wanted not in available:
            raise RuntimeError(
                f"OpenVINO device {wanted} not available (devices: {available})"
            )
        return wanted
    for dev in ("GPU", "NPU", "CPU"):
        if dev in available:
            return dev
    raise RuntimeError(f"No usable OpenVINO device (devices: {available})")


class OpenVINOStage:
    """One resident fp16 matmul (x @ weight.T, optional ReLU) on an OV device.

    weight is stored like ``nn.Linear`` (out_dim, in_dim), matching the ANEC
    stages in artifacts/h13: the temporal projection is (1024, 1024) with a
    64-row batch; the legacy three-layer package is three (256, 256) stages
    with a single-row batch (the last stage has no ReLU).
    """

    def __init__(
        self,
        weight: np.ndarray,
        *,
        backend: str = "igpu",
        batch: int,
        relu: bool = True,
        device: str | None = None,
    ) -> None:
        ov, ops = _load_openvino()
        w = np.ascontiguousarray(np.asarray(weight, dtype=np.float16))
        if w.ndim != 2:
            raise ValueError(f"weight must be 2-D, got shape {w.shape}")
        if not np.isfinite(w).all():
            raise ValueError("weight must be finite")
        self.out_dim, self.in_dim = int(w.shape[0]), int(w.shape[1])
        self.batch = int(batch)

        self.core = ov.Core()
        self.device = device or resolve_ov_device(backend, self.core)

        params = ops.parameter([self.batch, self.in_dim], np.float16, name="x")
        w_const = ops.constant(w, name="w")  # (out, in)
        transposed = ops.transpose(w_const, ops.constant(np.array([1, 0], dtype=np.int64)))
        y = ops.matmul(params, transposed, False, False)
        if relu:
            y = ops.relu(y)
        model = ov.Model([ops.result(y, name="y")], [params], "tier2_stage")

        self._compiled = self.core.compile_model(
            model, self.device, {"PERFORMANCE_HINT": "LATENCY"}
        )
        self._request = self._compiled.create_infer_request()
        # Batch-1 stages keep the flat 1-D surface the ANE stages expose for
        # the legacy three-layer package; batched stages surface (batch, dim).
        view_in = (self.in_dim,) if self.batch == 1 else (self.batch, self.in_dim)
        view_out = (self.out_dim,) if self.batch == 1 else (self.batch, self.out_dim)
        self._in_flat = np.zeros(self.batch * self.in_dim, dtype=np.float16)
        self._out_flat = np.zeros(self.batch * self.out_dim, dtype=np.float16)
        self._in_view = self._in_flat.view().reshape(view_in)
        self._out_view = self._out_flat.view().reshape(view_out)

    @property
    def in_view(self) -> np.ndarray:
        return self._in_view

    @property
    def out_view(self) -> np.ndarray:
        return self._out_view

    def run(self) -> None:
        res = self._request.infer(
            [self._in_flat.reshape(self.batch, self.in_dim)]
        )
        self._out_flat[...] = np.asarray(res[0], dtype=np.float16).reshape(-1)

    def close(self) -> None:
        self._request = None
        self._compiled = None
