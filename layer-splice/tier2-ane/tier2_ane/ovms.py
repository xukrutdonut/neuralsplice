"""OVMS-backed NPU conductor tile. One resident tile per engine, served over REST."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .backend import NpuConductorBackend, ProjectFn, _check_query, _check_weights
from .horizon import WIDTH


class OVMSUnavailable(RuntimeError):
    """The OVMS server or the requested model is unavailable."""


def _weights_sha(weights: np.ndarray) -> str:
    return sha256(weights.astype('<f2', copy=False).tobytes()).hexdigest()


class OVMSConductorBackend(NpuConductorBackend):
    """Serve a 256x256 fp16 tile through an OVMS model server over REST.

    The model takes the query as raw little-endian fp16 bytes appended after the
    JSON body (OVMS cannot carry fp16 in JSON) and returns fp32 scores.
    """

    engines = 1

    def __init__(self, pack: Path, *, url: str = 'http://127.0.0.1:8006',
                 model: str = 'conductor-tile-256', timeout: float = 10.0):
        self.pack = pack
        self.url = url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self._active = Lock()

    def _manifest(self, weights: np.ndarray) -> dict:
        _check_weights(weights)
        manifest = json.loads((self.pack / 'tile.json').read_text())
        if manifest.get('weights_sha256') != _weights_sha(weights):
            raise ValueError('weights do not match the OVMS pack')
        return manifest

    @contextmanager
    def resident(self, weights: np.ndarray, engine: int, slot: int) -> Iterator[ProjectFn]:
        if engine != 0 or slot != 0:
            raise ValueError('engine or slot out of range')
        self._manifest(weights)
        if not self._active.acquire(blocking=False):
            raise RuntimeError('tile is already resident')
        try:
            meta = json.loads(urlopen(f'{self.url}/v2/models/{self.model}',
                                      timeout=self.timeout).read())
            inputs = {inp['name']: inp['shape'] for inp in meta.get('inputs', [])}
            if 'query' not in inputs and len(inputs) >= 2:
                # IR inputs are auto-named (Parameter_N); map by shape.
                by_shape = {}
                for inp in meta.get('inputs', []):
                    by_shape.setdefault(tuple(inp['shape']), inp['name'])
                q_name = by_shape.get((1, 1, WIDTH))
                w_name = by_shape.get((1, WIDTH, WIDTH))
                if not q_name or not w_name:
                    raise OVMSUnavailable(f'unexpected model inputs: {inputs}')
            else:
                q_name, w_name = 'query', 'weights'
            js = json.dumps({'inputs': [
                {'name': q_name, 'shape': [1, 1, WIDTH], 'datatype': 'FP16'},
                {'name': w_name, 'shape': [1, WIDTH, WIDTH], 'datatype': 'FP16'}]}).encode()
            endpoint = f'{self.url}/v2/models/{self.model}/infer'
            header = {'Content-Type': 'application/json',
                      'inference-header-content-length': str(len(js))}
            weights_bytes = weights.astype('<f2', copy=False).reshape(1, WIDTH, WIDTH).tobytes()

            def project(query):
                _check_query(query)
                body = js + query.astype('<f2', copy=False).tobytes() + weights_bytes
                req = Request(endpoint, data=body, headers=header)
                try:
                    raw = urlopen(req, timeout=self.timeout).read()
                except (HTTPError, URLError) as exc:
                    raise OVMSUnavailable(f'OVMS inference failed: {exc}') from exc
                payload = json.loads(raw)
                outputs = payload.get('outputs') or []
                if len(outputs) != 1:
                    raise ValueError('expected exactly one output')
                scores = np.asarray(outputs[0]['data'], dtype=np.float16).reshape(WIDTH)
                if not np.isfinite(scores).all():
                    raise ValueError('invalid OVMS scores')
                return scores

            yield project
        finally:
            self._active.release()