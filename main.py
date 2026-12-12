"""Punto de entrada CLI para el pipeline completo de Regresión Lineal Vectorizada y Analítica."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.analytics.psychology_queries import PsychologyAnalyticsService
from src.benchmarks.pytorch_baseline import PyTorchLinearRegressionBaseline
from src.data.csv_pipeline import PsychologyCSVRepository
from src.utils.exceptions import PipelineError
from src.utils.logger import get_logger
from src.visualization.plotter import OceanPlotter

logger = get_logger("main", Path("logs/pipeline.log"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline WebGPU/PyTorch de Regresión Lineal Vectorizada y Analítica Psicológica."
    )
    parser.add_argument("--scales", nargs="+", type=int, default=[1_000, 10_000, 100_000], help="Escalas N.")
    parser.add_argument("--features", nargs="+", type=int, default=[2, 10, 50], help="Dimensiones D.")
    parser.add_argument("--epochs", type=int, default=100, help="Número de épocas fijas E.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Tasa de aprendizaje.")
    parser.add_argument("--rango-edad", type=str, default="26-35", help="Filtro de consulta por rango de edad.")
    parser.add_argument("--problema", type=str, default="Ansiedad", help="Filtro de consulta por problema general.")
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    try:
        logger.info("=================================================================")
        logger.info("Iniciando Pipeline: Regresión Lineal Vectorizada + Consultas CSV")
        logger.info("=================================================================")

        # 1. Lectura de 3 CSV iniciales + creación de 3 CSV aleatorios incrementales
        repo = PsychologyCSVRepository(Path("data/raw"), Path("data/generated"), seed=42)
        repo.ensure_initial_three_csvs(rows_per_file=1000)
        repo.generate_three_random_feed_csvs(rows_per_file=1500)
        df_psicologia = repo.load()

        # 2. Consultas analíticas sobre asistencia psicológica
        analytics = PsychologyAnalyticsService(df_psicologia)
        resumen_problema = analytics.resumen_por_problema()
        resumen_edad = analytics.resumen_por_rango_edad()
        tabla_cruzada = analytics.tabla_cruzada_edad_problema()

        logger.info("\n--- Resumen por Problema General ---\n%s", resumen_problema.to_string(index=False))
        logger.info("\n--- Resumen por Rango de Edad ---\n%s", resumen_edad.to_string(index=False))
        analytics.consultar_pacientes(rango_edad=args.rango_edad, problema_general=args.problema)

        # 3. Entrenamiento de referencia sobre los 6 CSV consolidados (Psicología)
        X_psi, y_psi = repo.to_design_matrix(df_psicologia)
        pytorch_bench = PyTorchLinearRegressionBaseline(device_preference="auto")
        psi_res = pytorch_bench.run_single(X_psi, y_psi, alpha=args.alpha, epochs=args.epochs)
        logger.info(
            "Dataset Psicológico Consolidado (N=%d, D=%d): MSE=%.4f | R²=%.4f | %.4f ms/época",
            psi_res.n,
            psi_res.d,
            psi_res.mse,
            psi_res.r2,
            psi_res.epoch_ms,
        )

        # 4. Suite de escalabilidad (Baseline 2: PyTorch)
        results = pytorch_bench.run_scalability_suite(
            ns=args.scales,
            ds=args.features,
            alpha=args.alpha,
            epochs=args.epochs,
        )

        bench_dir = Path("data/benchmarks")
        bench_dir.mkdir(parents=True, exist_ok=True)
        pytorch_path = bench_dir / "pytorch_results.json"
        pytorch_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Resultados Baseline PyTorch exportados en %s", pytorch_path)

        # 5. Consolidar con resultados del navegador (WebGPU WGSL + TensorFlow.js) si existen
        bench_df = pd.DataFrame(results)
        web_json = bench_dir / "web_results.json"
        if web_json.exists():
            web_data = json.loads(web_json.read_text(encoding="utf-8"))
            bench_df = pd.concat([bench_df, pd.DataFrame(web_data)], ignore_index=True)
            logger.info("Resultados WebGPU/TF.js integrados desde %s.", web_json)
        else:
            logger.warning(
                "No se encontró %s. Ejecuta web/index.html en el navegador y guarda web_results.json "
                "para incluir WebGPU WGSL y TensorFlow.js en la gráfica comparativa.",
                web_json,
            )

        # 6. Generación de gráficas Ocean Blue Serenity
        plotter = OceanPlotter(Path("reports/figures"))
        plotter.plot_scalability_and_breakeven(bench_df, fixed_d=max(args.features))
        plotter.plot_psychology_heatmap(tabla_cruzada)
        plotter.plot_problem_distribution(resumen_problema)

        logger.info("Pipeline finalizado exitosamente.")

    except PipelineError as exc:
        logger.error("Error controlado del pipeline: %s", exc)
    except Exception as exc:
        logger.critical("Excepción crítica no controlada: %s", exc, exc_info=True)
        raise


if __name__ == "__main__":
    run_pipeline(parse_args())
