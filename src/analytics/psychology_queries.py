"""Módulo de consultas analíticas sobre asistencia psicológica por rango de edad y problema general."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__, Path("logs/pipeline.log"))


class PsychologyAnalyticsService:
    """Provee consultas filtradas, tablas cruzadas y resúmenes estadísticos."""

    ORDEN_RANGOS = ["Menor de 18", "18-25", "26-35", "36-45", "46-60", "60+"]

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    def consultar_pacientes(
        self,
        rango_edad: Optional[str] = None,
        problema_general: Optional[str] = None,
    ) -> pd.DataFrame:
        """Filtra pacientes por rango de edad y/o problema general."""
        filtered = self.df
        if rango_edad:
            filtered = filtered[filtered["rango_edad"] == rango_edad]
        if problema_general:
            filtered = filtered[
                filtered["problema_general"].str.lower() == problema_general.strip().lower()
            ]

        if filtered.empty:
            logger.warning(
                "Consulta sin registros para rango_edad='%s', problema_general='%s'.",
                rango_edad or "TODOS",
                problema_general or "TODOS",
            )
        else:
            logger.info(
                "Consulta psicológica: %d pacientes (rango=%s, problema=%s) | bienestar medio=%.2f",
                len(filtered),
                rango_edad or "TODOS",
                problema_general or "TODOS",
                float(filtered["indice_bienestar_final"].mean()),
            )
        return filtered

    def tabla_cruzada_edad_problema(self) -> pd.DataFrame:
        """Genera la matriz de frecuencias Rango de Edad x Problema General."""
        tabla = pd.crosstab(self.df["rango_edad"], self.df["problema_general"])
        orden_presente = [r for r in self.ORDEN_RANGOS if r in tabla.index]
        return tabla.reindex(orden_presente)

    def resumen_por_problema(self) -> pd.DataFrame:
        """Agrupa métricas clínicas promedio por problema general."""
        return (
            self.df.groupby("problema_general", as_index=False)
            .agg(
                total_pacientes=("edad", "count"),
                edad_promedio=("edad", "mean"),
                sesiones_promedio=("sesiones_asistidas", "mean"),
                estres_promedio=("nivel_estres_inicial", "mean"),
                bienestar_promedio=("indice_bienestar_final", "mean"),
            )
            .sort_values("total_pacientes", ascending=False)
            .round(2)
        )

    def resumen_por_rango_edad(self) -> pd.DataFrame:
        """Agrupa métricas clínicas promedio por rango de edad."""
        res = (
            self.df.groupby("rango_edad", as_index=False)
            .agg(
                total_pacientes=("edad", "count"),
                problema_mas_frecuente=("problema_general", lambda s: s.mode().iat[0]),
                sesiones_promedio=("sesiones_asistidas", "mean"),
                bienestar_promedio=("indice_bienestar_final", "mean"),
            )
            .round(2)
        )
        res["orden"] = res["rango_edad"].apply(
            lambda r: self.ORDEN_RANGOS.index(r) if r in self.ORDEN_RANGOS else 99
        )
        return res.sort_values("orden").drop(columns=["orden"]).reset_index(drop=True)
