"""Export the frozen Conductor policy tile (256x256 fp16) to OpenVINO IR for OVMS/NPU.

Same fixture as hailo_policy.py: one reproducible tile built from the first
calibration prompt. Produces <out>/openvino_model.{xml,bin} plus tile.json
with the weights hash, so the runtime backend can reject stale packs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tier2_ane.conductor import Policy
from tier2_ane.horizon import WIDTH
from tier2_ane.trajectories import load_real_trace_trajectories

RECEIPTS = Path(__file__).resolve().parents[1] / 'receipts'


def build_policy():
    calibration, _ = load_real_trace_trajectories(RECEIPTS)
    if not calibration:
        raise ValueError('missing recorded calibration trajectories')
    return Policy(calibration[0].tokens.tolist())


def export(out_dir: Path, weights: np.ndarray | None = None) -> Path:
    if weights is None:
        policy = build_policy()
        weights = policy.weights  # (WIDTH, WIDTH) fp16
    if weights.shape != (WIDTH, WIDTH) or weights.dtype != np.float16:
        raise ValueError(f'unexpected tile: {weights.shape} {weights.dtype}')

    import openvino as ov
    from openvino import opset13 as ops

    ov.Core()  # warm
    # One matmul: query[1,1,256] @ weights[1,256,256] -> scores[1,1,256], fp16 end to end.
    # Weights are an INPUT (not a constant) so one deployed IR serves any tile.
    w = ops.parameter([1, WIDTH, WIDTH], np.float16, 'weights')
    q = ops.parameter([1, 1, WIDTH], np.float16, 'query')
    scores = ops.matmul(q, w, False, False, 'scores')
    # OVMS 2026.5 REST cannot serialize FP16 outputs (even with binary_data_output);
    # convert to FP32 at the boundary so the JSON path works. Compute stays fp16.
    out = ops.convert(scores, np.float32, 'scores_f32')
    model = ov.Model([out], [q, w], 'conductor_tile')
    ov.save_model(model, str(out_dir / 'openvino_model.xml'), compress_to_fp16=False)

    from hashlib import sha256
    manifest = {
        'target': 'ovms-npu',
        'layout': 'query@weights-v1',
        'width': WIDTH,
        'weights_sha256': sha256(weights.astype('<f2', copy=False).tobytes()).hexdigest(),
    }
    (out_dir / 'tile.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='artifacts/ovms-tile')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export(out)
    print(f'exported {out}/openvino_model.xml + tile.json')


if __name__ == '__main__':
    main()