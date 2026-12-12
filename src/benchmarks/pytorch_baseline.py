"""Baseline 2: Regresión Lineal Vectorizada en PyTorch (fp32) con perfilado completo."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from src.data.csv_pipeline import generate_scalability_matrix
from src.utils.exceptions import BenchmarkExecutionError
from src.utils.logger import get_logger

logger = get_logger(__name__, Path("logs/pipeline.log"))

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@dataclass
class BenchmarkResult:
    platform: str
    n: int
    d: int
    epochs: int
    warmup_ms: float
    epoch_ms: float
    total_compute_ms: float
    transfer_ms: float
    mse: float
    r2: float


class PyTorchLinearRegressionBaseline:
    """Ejecuta descenso de gradiente vectorizado fp32 en PyTorch (CPU/CUDA/MPS) o fallback NumPy."""

    def __init__(self, device_preference: str = "auto") -> None:
        self.use_torch = torch is not None
        if not self.use_torch:
            logger.warning("PyTorch no está instalado. Se usará NumPy CPU como fallback de referencia.")
            self.device_name = "CPU_NUMPY"
            self.device = None
            return

        if device_preference == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device_preference)
        self.device_name = self.device.type.upper()
        logger.info("Baseline 2 (PyTorch) inicializado en dispositivo: %s", self.device)

    def _sync(self) -> None:
        if not self.use_torch or self.device is None:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _run_numpy_fallback(
        self, X_np: np.ndarray, y_np: np.ndarray, alpha: float, epochs: int
    ) -> BenchmarkResult:
        m, d = X_np.shape
        y_col = y_np.reshape(-1, 1)
        t_w0 = time.perf_counter()
        _ = np.zeros((4, 4), dtype=np.float32) @ np.zeros((4, 1), dtype=np.float32)
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

        theta = np.zeros((d, 1), dtype=np.float32)
        factor = np.float32(alpha / float(m))
        t_c0 = time.perf_counter()
        for _ in range(epochs):
            err = X_np @ theta - y_col
            grad = X_np.T @ err
            theta -= factor * grad
        total_compute_ms = (time.perf_counter() - t_c0) * 1000.0

        pred = X_np @ theta
        ss_res = float(np.sum((pred - y_col) ** 2))
        ss_tot = float(np.sum((y_col - np.mean(y_col)) ** 2))
        mse = ss_res / m
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        return BenchmarkResult(
            platform="NumPy_CPU_Fallback",
            n=m,
            d=d - 1,
            epochs=epochs,
            warmup_ms=round(warmup_ms, 4),
            epoch_ms=round(total_compute_ms / epochs, 4),
            total_compute_ms=round(total_compute_ms, 4),
            transfer_ms=0.0,
            mse=round(mse, 6),
            r2=round(r2, 6),
        )

    def run_single(
        self,
        X_np: np.ndarray,
        y_np: np.ndarray,
        alpha: float = 0.05,
        epochs: int = 100,
    ) -> BenchmarkResult:
        """Ejecuta un experimento controlado y devuelve tiempos y precisión fp32."""
        try:
            if not self.use_torch:
                return self._run_numpy_fallback(X_np, y_np, alpha, epochs)

            m, d = X_np.shape

            # 1. Warm-up
            t_w0 = time.perf_counter()
            _ = torch.matmul(
                torch.zeros((8, 8), device=self.device, dtype=torch.float32),
                torch.zeros((8, 1), device=self.device, dtype=torch.float32),
            )
            self._sync()
            warmup_ms = (time.perf_counter() - t_w0) * 1000.0

            # 2. Transferencia Host -> Device
            t_h2d0 = time.perf_counter()
            X = torch.from_numpy(X_np).to(self.device, dtype=torch.float32)
            y = torch.from_numpy(y_np).reshape(-1, 1).to(self.device, dtype=torch.float32)
            theta = torch.zeros((d, 1), dtype=torch.float32, device=self.device)
            self._sync()
            h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

            # 3. Cómputo de E épocas fijas
            factor = alpha / float(m)
            t_c0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(epochs):
                    err = X @ theta - y
                    grad = X.T @ err
                    theta -= factor * grad
            self._sync()
            total_compute_ms = (time.perf_counter() - t_c0) * 1000.0

            # 4. Transferencia Device -> Host y métricas fp32
            t_d2h0 = time.perf_counter()
            with torch.no_grad():
                pred = X @ theta
                ss_res = float(torch.sum((pred - y) ** 2).item())
                ss_tot = float(torch.sum((y - torch.mean(y)) ** 2).item())
                _ = theta.cpu().numpy()
            self._sync()
            d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

            mse = ss_res / m
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

            return BenchmarkResult(
                platform=f"PyTorch_{self.device_name}",
                n=m,
                d=d - 1,
                epochs=epochs,
                warmup_ms=round(warmup_ms, 4),
                epoch_ms=round(total_compute_ms / epochs, 4),
                total_compute_ms=round(total_compute_ms, 4),
                transfer_ms=round(h2d_ms + d2h_ms, 4),
                mse=round(mse, 6),
                r2=round(r2, 6),
            )
        except Exception as exc:
            logger.error("Error ejecutando baseline PyTorch (N=%d, D=%d): %s", X_np.shape[0], X_np.shape[1] - 1, exc)
            raise BenchmarkExecutionError(str(exc)) from exc

    def run_scalability_suite(
        self,
        ns: Sequence[int] = (1_000, 10_000, 100_000),
        ds: Sequence[int] = (2, 10, 50),
        alpha: float = 0.05,
        epochs: int = 100,
    ) -> List[Dict]:
        """Ejecuta la matriz de escalabilidad N x D registrando métricas detalladas."""
        results: List[Dict] = []
        for n in ns:
            for d in ds:
                if n >= 1_000_000 and d >= 50 and self.device_name == "CPU":
                    logger.warning("Escala alta en CPU (N=%d, D=%d): el tiempo de ejecución puede ser elevado.", n, d)
                X_np, y_np = generate_scalability_matrix(n, d)
                res = self.run_single(X_np, y_np, alpha=alpha, epochs=epochs)
                logger.info(
                    "[%s] N=%7d | D=%3d | ms/época=%8.4f | transf=%7.3f ms | MSE=%.5f | R²=%.5f",
                    res.platform,
                    res.n,
                    res.d,
                    res.epoch_ms,
                    res.transfer_ms,
                    res.mse,
                    res.r2,
                )
                results.append(asdict(res))
        return results
