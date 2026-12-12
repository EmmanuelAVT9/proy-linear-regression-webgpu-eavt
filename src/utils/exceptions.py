"""Jerarquía de excepciones personalizadas del dominio."""


class PipelineError(Exception):
    """Excepción base para el pipeline de Regresión Lineal Vectorizada."""


class CSVValidationError(PipelineError):
    """Se lanza cuando un archivo CSV carece de columnas válidas o está corrupto."""


class DataGenerationError(PipelineError):
    """Se lanza cuando falla la síntesis de archivos CSV aleatorios o matrices de escala."""


class BenchmarkExecutionError(PipelineError):
    """Se lanza cuando ocurre un fallo al ejecutar o consolidar benchmarks."""


class VisualizationError(PipelineError):
    """Se lanza cuando falla la generación o guardado de gráficos."""
