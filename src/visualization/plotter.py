"""Generación de gráficas científicas con la paleta Coolors 'Ocean Blue Serenity'."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.exceptions import VisualizationError
from src.utils.logger import get_logger

logger = get_logger(__name__, Path("logs/pipeline.log"))

OCEAN_BLUE_SERENITY = [
    "#03045E",  # Deep Twilight
    "#023E8A",  # French Blue
    "#0077B6",  # Bright Teal Blue
    "#0096C7",  # Blue Green
    "#00B4D8",  # Turquoise Surf
    "#48CAE4",  # Sky Aqua
    "#90E0EF",  # Frosted Blue
    "#ADE8F4",  # Frosted Blue Light
    "#CAF0F8",  # Light Cyan
]


class OceanPlotter:
    """Construye figuras de alta resolución (300 DPI) con identidad Ocean Blue Serenity."""

    def __init__(self, output_dir: Path = Path("reports/figures")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")
        plt.rcParams.update(
            {
                "figure.dpi": 300,
                "axes.edgecolor": "#023E8A",
                "axes.labelcolor": "#03045E",
                "text.color": "#03045E",
                "xtick.color": "#023E8A",
                "ytick.color": "#023E8A",
                "grid.color": "#ADE8F4",
            }
        )

    def plot_scalability_and_breakeven(self, bench_df: pd.DataFrame, fixed_d: int = 50) -> Path:
        """Grafica tiempo por época (ms) vs N en escala log-log y marca el Break-even Point."""
        try:
            subset = bench_df[bench_df["d"] == fixed_d].sort_values("n")
            if subset.empty:
                available_d = sorted(bench_df["d"].unique().tolist())
                logger.warning("No hay datos para D=%d. Usando D=%d.", fixed_d, available_d[-1])
                fixed_d = int(available_d[-1])
                subset = bench_df[bench_df["d"] == fixed_d].sort_values("n")

            fig, ax = plt.subplots(figsize=(9.2, 5.2))
            platforms = list(subset["platform"].unique())
            color_map: Dict[str, str] = {
                p: OCEAN_BLUE_SERENITY[i % len(OCEAN_BLUE_SERENITY)] for i, p in enumerate(platforms)
            }

            for plat in platforms:
                sub = subset[subset["platform"] == plat]
                ax.plot(
                    sub["n"],
                    sub["epoch_ms"],
                    marker="o",
                    linewidth=2.4,
                    markersize=6.5,
                    label=plat,
                    color=color_map[plat],
                )

            # Detección automática del Break-even Point entre WebGPU y CPU
            cpu_candidates = [p for p in platforms if "CPU" in p]
            if "WebGPU_WGSL" in platforms and cpu_candidates:
                cpu_key = cpu_candidates[0]
                wg = subset[subset["platform"] == "WebGPU_WGSL"].set_index("n")["epoch_ms"]
                cpu = subset[subset["platform"] == cpu_key].set_index("n")["epoch_ms"]
                common = sorted(wg.index.intersection(cpu.index))
                faster = [n for n in common if wg[n] < cpu[n]]
                if faster:
                    be_n = faster[0]
                    ax.axvline(be_n, color="#00B4D8", linestyle="--", linewidth=1.8)
                    ax.annotate(
                        f"Break-even Point (N ≈ {be_n:,})",
                        xy=(be_n, wg[be_n]),
                        xytext=(be_n * 1.35, wg[be_n] * 2.0),
                        arrowprops={"arrowstyle": "->", "color": "#03045E", "lw": 1.4},
                        fontsize=9,
                        fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.3", "fc": "#CAF0F8", "ec": "#0077B6"},
                    )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(
                f"Escalabilidad y Punto de Quiebre — Regresión Lineal Vectorizada (D={fixed_d}, fp32)",
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Instancias (N) — Escala Logarítmica")
            ax.set_ylabel("Tiempo por Época (ms) — Escala Logarítmica")
            ax.legend(frameon=True, facecolor="#CAF0F8", edgecolor="#0077B6")

            out = self.output_dir / f"scalability_breakeven_D{fixed_d}.png"
            fig.tight_layout()
            fig.savefig(out)
            plt.close(fig)
            logger.info("Gráfica de escalabilidad guardada en %s", out)
            return out
        except Exception as exc:
            logger.error("Fallo al graficar escalabilidad: %s", exc)
            raise VisualizationError(str(exc)) from exc

    def plot_psychology_heatmap(self, crosstab_df: pd.DataFrame) -> Path:
        """Genera heatmap de consultas psicológicas por Rango de Edad y Problema General."""
        try:
            fig, ax = plt.subplots(figsize=(9.5, 5.2))
            cmap = sns.blend_palette(
                ["#CAF0F8", "#90E0EF", "#48CAE4", "#0096C7", "#0077B6", "#023E8A", "#03045E"],
                as_cmap=True,
            )
            sns.heatmap(crosstab_df, annot=True, fmt="d", cmap=cmap, linewidths=0.7, ax=ax)
            ax.set_title(
                "Consultas Psicológicas por Rango de Edad y Problema General",
                fontweight="bold",
                pad=12,
            )
            ax.set_xlabel("Problema General")
            ax.set_ylabel("Rango de Edad")

            out = self.output_dir / "psychology_edad_problema_heatmap.png"
            fig.tight_layout()
            fig.savefig(out)
            plt.close(fig)
            logger.info("Heatmap psicológico guardado en %s", out)
            return out
        except Exception as exc:
            logger.error("Fallo al graficar heatmap psicológico: %s", exc)
            raise VisualizationError(str(exc)) from exc

    def plot_problem_distribution(self, resumen_df: pd.DataFrame) -> Path:
        """Gráfica de barras horizontales de consultas totales por problema general."""
        try:
            fig, ax = plt.subplots(figsize=(8.8, 4.8))
            palette = OCEAN_BLUE_SERENITY[: len(resumen_df)]
            sns.barplot(
                data=resumen_df,
                y="problema_general",
                x="total_pacientes",
                hue="problema_general",
                palette=palette,
                legend=False,
                ax=ax,
            )
            for container in ax.containers:
                ax.bar_label(container, padding=4, color="#03045E", fontweight="bold")
            ax.set_title("Distribución de Pacientes por Problema General", fontweight="bold", pad=12)
            ax.set_xlabel("Total de Pacientes")
            ax.set_ylabel("Problema General")

            out = self.output_dir / "psychology_problem_distribution.png"
            fig.tight_layout()
            fig.savefig(out)
            plt.close(fig)
            logger.info("Gráfica de distribución psicológica guardada en %s", out)
            return out
        except Exception as exc:
            logger.error("Fallo al graficar distribución de problemas: %s", exc)
            raise VisualizationError(str(exc)) from exc
