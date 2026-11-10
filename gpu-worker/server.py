#!/usr/bin/env python3
"""CUDA inference sidecar for Neural Aquarium.

Weights are transferred to VRAM once and retained there. Each generation sends
only the compact per-cell feature matrix; newly born cells arrive as weight patches.
The binary wire format is intentionally small and versioned by four-byte magic.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch

LOG = logging.getLogger("neural-life-gpu")
INPUT_SIZE = 29
HIDDEN_SIZE = 64
OUTPUT_SIZE = 27
WEIGHT_COUNT = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * OUTPUT_SIZE + OUTPUT_SIZE
W1_END = INPUT_SIZE * HIDDEN_SIZE
B1_END = W1_END + HIDDEN_SIZE
W2_END = B1_END + HIDDEN_SIZE * OUTPUT_SIZE


def _json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


class Model:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.device = torch.device("cuda:0")
        requested = os.getenv("LIFE_GPU_PRECISION", "fp16").lower()
        self.dtype = torch.float16 if requested == "fp16" else torch.float32
        self.precision = "fp16" if self.dtype == torch.float16 else "fp32"
        self.cells = 0
        self.w1: torch.Tensor | None = None
        self.b1: torch.Tensor | None = None
        self.w2: torch.Tensor | None = None
        self.b2: torch.Tensor | None = None
        self.last_infer_ms = 0.0
        self.inferences = 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def health(self) -> dict[str, Any]:
        with self.lock:
            props = torch.cuda.get_device_properties(self.device)
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            return {
                "ok": True,
                "backend": "cuda",
                "device": props.name,
                "computeCapability": f"{props.major}.{props.minor}",
                "precision": self.precision,
                "cellsLoaded": self.cells,
                "vramTotalBytes": total_bytes,
                "vramFreeBytes": free_bytes,
                "lastInferenceMs": round(self.last_infer_ms, 3),
                "inferences": self.inferences,
            }

    def initialize(self, body: bytes) -> None:
        if len(body) < 12 or body[:4] != b"NLW1":
            raise ValueError("invalid initialize header")
        cells, weight_count = struct.unpack_from("<II", body, 4)
        if weight_count != WEIGHT_COUNT:
            raise ValueError(f"weight count mismatch: {weight_count} != {WEIGHT_COUNT}")
        expected = 12 + cells * WEIGHT_COUNT * 4
        if len(body) != expected:
            raise ValueError(f"initialize size mismatch: got {len(body)}, expected {expected}")
        if cells <= 0:
            raise ValueError("cell count must be positive")

        # np.frombuffer keeps a view over the request body. Each sliced tensor is
        # copied directly to CUDA in FP16 by .to(), avoiding a second full FP32
        # host-side copy of the model.
        host = np.frombuffer(body, dtype="<f4", offset=12).reshape(cells, WEIGHT_COUNT)
        with self.lock:
            # Release a previous model (e.g. engine container restart) before reloading.
            self.w1 = self.b1 = self.w2 = self.b2 = None
            self.cells = 0
            gc.collect()
            torch.cuda.empty_cache()
            self.w1 = torch.from_numpy(host[:, :W1_END].reshape(cells, HIDDEN_SIZE, INPUT_SIZE)).transpose(1, 2).to(self.device, dtype=self.dtype)
            self.b1 = torch.from_numpy(host[:, W1_END:B1_END].copy()).to(self.device, dtype=self.dtype)
            self.w2 = torch.from_numpy(host[:, B1_END:W2_END].reshape(cells, OUTPUT_SIZE, HIDDEN_SIZE)).transpose(1, 2).to(self.device, dtype=self.dtype)
            self.b2 = torch.from_numpy(host[:, W2_END:].copy()).to(self.device, dtype=self.dtype)
            self.cells = cells
            torch.cuda.synchronize(self.device)
        LOG.info("loaded %s cells into %s (%s)", f"{cells:,}", torch.cuda.get_device_name(self.device), self.precision)

    @torch.inference_mode()
    def infer(self, body: bytes) -> bytes:
        if len(body) < 12 or body[:4] != b"NLI1":
            raise ValueError("invalid inference header")
        cells, input_size = struct.unpack_from("<II", body, 4)
        if input_size != INPUT_SIZE:
            raise ValueError("input size mismatch")
        expected = 12 + cells * INPUT_SIZE * 4
        if len(body) != expected:
            raise ValueError(f"inference size mismatch: got {len(body)}, expected {expected}")
        host = np.frombuffer(body, dtype="<f4", offset=12).reshape(cells, INPUT_SIZE)
        with self.lock:
            if self.w1 is None or cells != self.cells:
                raise RuntimeError(f"model not initialized for {cells} cells")
            started = torch.cuda.Event(enable_timing=True)
            ended = torch.cuda.Event(enable_timing=True)
            started.record()
            inp_all = torch.from_numpy(host).to(self.device, dtype=self.dtype)
            output_all = torch.empty((cells, OUTPUT_SIZE), device=self.device, dtype=self.dtype)
            # Bounded chunks keep activation/workspace memory predictable on 6-GB cards.
            chunk_size = int(os.getenv("LIFE_GPU_BATCH_CELLS", "65536"))
            for start in range(0, cells, chunk_size):
                end = min(cells, start + chunk_size)
                hidden = torch.bmm(inp_all[start:end].unsqueeze(1), self.w1[start:end]).squeeze(1)
                hidden = torch.tanh(hidden + self.b1[start:end])
                output = torch.bmm(hidden.unsqueeze(1), self.w2[start:end]).squeeze(1)
                output_all[start:end] = torch.tanh(output + self.b2[start:end])
            ended.record()
            torch.cuda.synchronize(self.device)
            self.last_infer_ms = float(started.elapsed_time(ended))
            self.inferences += 1
            output_host = output_all.float().cpu().numpy().astype("<f4", copy=False)
            header = struct.pack("<4sII", b"NLO1", cells, OUTPUT_SIZE)
            return header + output_host.tobytes(order="C")

    def patch(self, body: bytes) -> None:
        if len(body) < 8 or body[:4] != b"NLP2":
            raise ValueError("invalid patch header")
        count = struct.unpack_from("<I", body, 4)[0]
        targets = np.empty((count,), dtype=np.int64)
        parents = np.empty((count,), dtype=np.int64)
        change_targets: list[int] = []
        change_indexes: list[int] = []
        change_values: list[float] = []
        offset = 8
        for row in range(count):
            if offset + 12 > len(body):
                raise ValueError("truncated child patch")
            target, parent, change_count = struct.unpack_from("<III", body, offset)
            offset += 12
            targets[row] = target
            parents[row] = parent
            for _ in range(change_count):
                if offset + 8 > len(body):
                    raise ValueError("truncated mutation record")
                weight_index, value = struct.unpack_from("<If", body, offset)
                offset += 8
                if weight_index >= WEIGHT_COUNT:
                    raise ValueError("mutation weight index out of range")
                change_targets.append(target)
                change_indexes.append(weight_index)
                change_values.append(value)
        if offset != len(body):
            raise ValueError("unexpected trailing bytes in child patch")
        with self.lock:
            if self.w1 is None or self.b1 is None or self.w2 is None or self.b2 is None:
                raise RuntimeError("model is not initialized")
            if count and (targets.min() < 0 or parents.min() < 0 or targets.max() >= self.cells or parents.max() >= self.cells):
                raise ValueError("child patch cell id out of range")
            target_index = torch.from_numpy(targets).to(self.device)
            parent_index = torch.from_numpy(parents).to(self.device)
            # Copy the parent's complete genome on-GPU. Only sparse mutations
            # travel from Go, avoiding a 14.7-KB transfer for every new cell.
            self.w1[target_index] = self.w1[parent_index]
            self.b1[target_index] = self.b1[parent_index]
            self.w2[target_index] = self.w2[parent_index]
            self.b2[target_index] = self.b2[parent_index]
            if change_targets:
                ct = torch.tensor(change_targets, device=self.device, dtype=torch.long)
                wi = torch.tensor(change_indexes, device=self.device, dtype=torch.long)
                values = torch.tensor(change_values, device=self.device, dtype=self.dtype)
                mask = wi < W1_END
                if mask.any():
                    i = wi[mask]
                    self.w1[ct[mask], i % INPUT_SIZE, i // INPUT_SIZE] = values[mask]
                mask = (wi >= W1_END) & (wi < B1_END)
                if mask.any():
                    self.b1[ct[mask], wi[mask] - W1_END] = values[mask]
                mask = (wi >= B1_END) & (wi < W2_END)
                if mask.any():
                    i = wi[mask] - B1_END
                    self.w2[ct[mask], i % HIDDEN_SIZE, i // HIDDEN_SIZE] = values[mask]
                mask = wi >= W2_END
                if mask.any():
                    self.b2[ct[mask], wi[mask] - W2_END] = values[mask]



MODEL = Model()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, data: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        max_bytes = int(os.getenv("LIFE_GPU_MAX_REQUEST_BYTES", str(16 * 1024**3)))
        if length <= 0 or length > max_bytes:
            raise ValueError(f"request body length {length} is outside allowed range")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("incomplete request body")
        return body

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            try:
                self._send(200, _json_bytes(MODEL.health()))
            except Exception as exc:  # noqa: BLE001
                self._send(503, _json_bytes({"ok": False, "error": str(exc)}))
            return
        self._send(404, _json_bytes({"error": "not found"}))

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_body()
            if self.path == "/v1/initialize":
                MODEL.initialize(body)
                result = _json_bytes(MODEL.health())
                self._send(200, result)
            elif self.path == "/v1/infer":
                self._send(200, MODEL.infer(body), "application/octet-stream")
            elif self.path == "/v1/patch":
                MODEL.patch(body)
                self._send(200, b'{"ok":true}')
            else:
                self._send(404, _json_bytes({"error": "not found"}))
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            self._send(507, _json_bytes({"error": f"CUDA out of memory: {exc}"}))
        except Exception as exc:  # noqa: BLE001
            LOG.exception("request failed")
            self._send(400, _json_bytes({"error": str(exc)}))


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check NVIDIA driver and NVIDIA Container Toolkit.")
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    host = os.getenv("LIFE_GPU_ADDR", "0.0.0.0")
    port = int(os.getenv("LIFE_GPU_PORT", "8091"))
    LOG.info("starting CUDA worker: %s; torch=%s; cuda=%s", torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
