"""Ingesta de 3 CSV iniciales, generación incremental de 3 CSV aleatorios y matrices de escalabilidad."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.utils.exceptions import CSVValidationError, DataGenerationError
from src.utils.logger import get_logger

logger = get_logger(__name__, Path("logs/pipeline.log"))

REQUIRED_COLUMNS: List[str] = [
    "edad",
    "rango_edad",
    "problema_general",
    "sesiones_asistidas",
    "nivel_estres_inicial",
    "horas_sueno",
    "apoyo_social",
    "indice_bienestar_final",
]

FEATURE_COLUMNS: List[str] = [
    "edad",
    "sesiones_asistidas",
    "nivel_estres_inicial",
    "horas_sueno",
    "apoyo_social",
]

TARGET_COLUMN: str = "indice_bienestar_final"

PROBLEMAS_GENERALES: List[str] = [
    "Ansiedad",
    "Depresión",
    "Estrés Laboral",
    "Problemas Familiares",
    "Duelo",
    "Autoestima",
]


def asignar_rango_edad(edad: int) -> str:
    """Clasifica una edad numérica en rangos etarios estándar."""
    if edad < 18:
        return "Menor de 18"
    if edad <= 25:
        return "18-25"
    if edad <= 35:
        return "26-35"
    if edad <= 45:
        return "36-45"
    if edad <= 60:
        return "46-60"
    return "60+"


class DataSource(ABC):
    """Abstracción de fuente de datos (Principio de Inversión de Dependencias)."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Carga y devuelve el conjunto de datos consolidado."""


class PsychologyCSVRepository(DataSource):
    """Gestiona la lectura de 3 CSV base y la creación de 3 CSV aleatorios incrementales."""

    BASE_FILES = ("clinica_norte.csv", "clinica_centro.csv", "clinica_sur.csv")

    def __init__(self, raw_dir: Path, generated_dir: Path, seed: int = 42) -> None:
        self.raw_dir = raw_dir
        self.generated_dir = generated_dir
        self.rng = np.random.default_rng(seed)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.generated_dir.mkdir(parents=True, exist_ok=True)

    def _synthesize_psychology_df(self, n_rows: int) -> pd.DataFrame:
        try:
            edades = self.rng.integers(18, 72, size=n_rows)
            rangos = [asignar_rango_edad(int(e)) for e in edades]
            problemas = self.rng.choice(
                PROBLEMAS_GENERALES,
                size=n_rows,
                p=[0.28, 0.20, 0.22, 0.13, 0.08, 0.09],
            )
            sesiones = self.rng.integers(1, 25, size=n_rows)
            estres = self.rng.uniform(3.0, 10.0, size=n_rows).round(2)
            sueno = self.rng.uniform(4.0, 9.5, size=n_rows).round(2)
            apoyo = self.rng.uniform(1.0, 10.0, size=n_rows).round(2)

            ruido = self.rng.normal(0.0, 2.5, size=n_rows)
            bienestar = (
                42.0
                + 1.35 * sesiones
                - 2.80 * estres
                + 3.10 * sueno
                + 1.95 * apoyo
                + 0.05 * edades
                + ruido
            ).clip(0.0, 100.0).round(2)

            return pd.DataFrame(
                {
                    "edad": edades,
                    "rango_edad": rangos,
                    "problema_general": problemas,
                    "sesiones_asistidas": sesiones,
                    "nivel_estres_inicial": estres,
                    "horas_sueno": sueno,
                    "apoyo_social": apoyo,
                    "indice_bienestar_final": bienestar,
                }
            )
        except Exception as exc:
            logger.error("Error sintetizando registros psicológicos: %s", exc)
            raise DataGenerationError(str(exc)) from exc

    def ensure_initial_three_csvs(self, rows_per_file: int = 1000) -> List[Path]:
        """Verifica que existan los 3 CSV iniciales en data/raw/; si falta alguno, lo genera."""
        paths: List[Path] = []
        for fname in self.BASE_FILES:
            fpath = self.raw_dir / fname
            if not fpath.exists():
                logger.warning("CSV inicial '%s' ausente. Generando archivo semilla...", fname)
                df = self._synthesize_psychology_df(rows_per_file)
                df.to_csv(fpath, index=False, encoding="utf-8")
                logger.info("CSV inicial creado: %s (%d filas)", fpath, len(df))
            else:
                logger.info("CSV inicial detectado: %s", fpath)
            paths.append(fpath)
        return paths

    def generate_three_random_feed_csvs(self, rows_per_file: int = 1500) -> List[Path]:
        """Genera 3 nuevos archivos CSV aleatorios en data/generated/ para retroalimentar el pipeline."""
        feed_paths: List[Path] = []
        for idx in range(1, 4):
            fpath = self.generated_dir / f"random_feed_{idx}.csv"
            df = self._synthesize_psychology_df(rows_per_file)
            df.to_csv(fpath, index=False, encoding="utf-8")
            logger.info("CSV aleatorio #%d generado: %s (%d filas)", idx, fpath, len(df))
            feed_paths.append(fpath)
        return feed_paths

    def _validate_dataframe(self, df: pd.DataFrame, source_name: str) -> pd.DataFrame:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            logger.error("Esquema inválido en '%s'. Faltan columnas: %s", source_name, missing)
            raise CSVValidationError(f"Columnas faltantes en {source_name}: {missing}")

        nulls = int(df.isna().sum().sum())
        if nulls > 0:
            logger.warning("Se detectaron %d valores nulos en '%s'. Aplicando limpieza.", nulls, source_name)
            df = df.dropna().reset_index(drop=True)
        return df

    def load(self) -> pd.DataFrame:
        """Lee, valida y consolida los 3 CSV iniciales y los 3 CSV aleatorios."""
        raw_files = sorted(self.raw_dir.glob("*.csv"))
        gen_files = sorted(self.generated_dir.glob("random_feed_*.csv"))
        all_files = raw_files + gen_files

        if not all_files:
            logger.error("No se encontraron archivos CSV en %s ni %s.", self.raw_dir, self.generated_dir)
            raise CSVValidationError("No hay archivos CSV disponibles para cargar.")

        frames: List[pd.DataFrame] = []
        for path in all_files:
            try:
                df = pd.read_csv(path, encoding="utf-8")
                df = self._validate_dataframe(df, path.name)
                df["origen_archivo"] = path.name
                frames.append(df)
                logger.info("CSV leído y validado: %-22s | filas=%d", path.name, len(df))
            except CSVValidationError:
                raise
            except Exception as exc:
                logger.error("Fallo inesperado al leer '%s': %s", path, exc)
                raise CSVValidationError(f"No se pudo leer {path.name}") from exc

        consolidated = pd.concat(frames, ignore_index=True)
        logger.info("Dataset consolidado listo: %d registros totales desde %d archivos.", len(consolidated), len(all_files))
        return consolidated

    @staticmethod
    def to_design_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Convierte el DataFrame consolidado en (X_bias, y) estandarizado en float32."""
        X_raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
        mean = X_raw.mean(axis=0, keepdims=True)
        std = np.where(X_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, X_raw.std(axis=0, keepdims=True))
        X_norm = (X_raw - mean) / std
        X_bias = np.hstack([np.ones((len(df), 1), dtype=np.float32), X_norm])
        return np.ascontiguousarray(X_bias, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32)


def generate_scalability_matrix(
    n_samples: int,
    n_features: int,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """Genera datos sintéticos controlados (N=10^3..10^6, D=2..100+) en float32 con sesgo."""
    try:
        rng = np.random.default_rng(seed)
        X_raw = rng.standard_normal((n_samples, n_features), dtype=np.float32)
        true_w = rng.uniform(-2.0, 2.0, size=(n_features,)).astype(np.float32)
        noise = rng.normal(0.0, 0.1, size=(n_samples,)).astype(np.float32)
        y = X_raw @ true_w + 3.5 + noise

        mean = X_raw.mean(axis=0, keepdims=True)
        std = np.where(X_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, X_raw.std(axis=0, keepdims=True))
        X_norm = (X_raw - mean) / std
        X_bias = np.hstack([np.ones((n_samples, 1), dtype=np.float32), X_norm])
        return np.ascontiguousarray(X_bias, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32)
    except Exception as exc:
        logger.error("Error generando matriz sintética N=%d, D=%d: %s", n_samples, n_features, exc)
        raise DataGenerationError(str(exc)) from exc
