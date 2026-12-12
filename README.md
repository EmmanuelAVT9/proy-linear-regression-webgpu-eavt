# Regresión Lineal Vectorizada en WebGPU (WGSL)

Pipeline de aceleración GPGPU nativo en el navegador mediante **WebGPU** y **WGSL (WebGPU Shading Language)** para resolver Regresión Lineal Vectorizada vía **Descenso de Gradiente**, acompañado de un módulo de experimentación, benchmarking comparativo (**WebGPU WGSL vs. TensorFlow.js vs. PyTorch**) y analítica de consultas psicológicas en Python bajo principios SOLID.

---

## Arquitectura del Proyecto

```text
proy-linear-regression-webgpu-eavt/
├── data/
│   ├── raw/                        # 3 CSV iniciales de entrenamiento
│   │   ├── clinica_norte.csv
│   │   ├── clinica_centro.csv
│   │   └── clinica_sur.csv
│   ├── generated/                  # 3 CSV aleatorios incrementales (generados por el pipeline)
│   └── benchmarks/                 # Resultados JSON/CSV consolidados
├── web/
│   ├── index.html                  # Runner interactivo WebGPU WGSL vs. TensorFlow.js
│   └── src/
│       ├── shaders/
│       │   ├── forward_error.wgsl  # Kernel 1: residuales e = X * theta - y
│       │   ├── grad_reduce.wgsl    # Kernel 2: X^T * e con reducción en workgroup memory
│       │   └── update_theta.wgsl   # Kernel 3: reducción final + actualización de theta
│       ├── webgpu_engine.js        # Storage/Uniform/Staging Buffers y profiling GPU
│       ├── tfjs_baseline.js        # Baseline 1: TensorFlow.js (WebGPU / WebGL)
│       └── main.js                 # Orquestador UI, carga CSV y exportación JSON
├── src/
│   ├── utils/
│   │   ├── logger.py               # Logs coloreados (INFO, WARNING, ERROR) con colorlog
│   │   └── exceptions.py           # Jerarquía de excepciones personalizadas
│   ├── data/
│   │   └── csv_pipeline.py         # Lectura de 3 CSV base + creación de 3 CSV aleatorios
│   ├── benchmarks/
│   │   └── pytorch_baseline.py     # Baseline 2: PyTorch tradicional (fp32)
│   ├── analytics/
│   │   └── psychology_queries.py   # Consultas por rango de edad y problema general
│   └── visualization/
│       └── plotter.py              # Gráficas 300 DPI con paleta Ocean Blue Serenity
├── reports/
│   └── figures/                    # Figuras generadas automáticamente
├── main.py                         # Punto de entrada CLI del pipeline completo
├── requirements.txt
└── README.md
```

---

## Formulación Matemática y Diseño WGSL

Regla de actualización vectorizada en precisión simple (`fp32`):

$$\theta := \theta - \frac{\alpha}{m} X^T (X\theta - y)$$

El cómputo se divide en **3 Compute Shaders** despachados secuencialmente por época sin contención atómica global:

1. **`forward_error.wgsl`**: Calcula $e_i = (X\theta)_i - y_i$ utilizando instrucciones `fma` (Fused Multiply-Add), con `@workgroup_size(256)`.
2. **`grad_reduce.wgsl`**: Aplica un bucle *grid-stride* y reducción en árbol dentro de memoria compartida (`var<workgroup> shared_sum: array<f32, 256>`) sincronizada con `workgroupBarrier()` para obtener sumas parciales de $X^T e$.
3. **`update_theta.wgsl`**: Consolida los bloques parciales por atributo $j$ y actualiza $\theta_j \leftarrow \theta_j - \frac{\alpha}{m} g_j$.

---

## Paleta Visual — Coolors *Ocean Blue Serenity*

| Uso | Nombre | HEX |
| :--- | :--- | :--- |
| Serie WebGPU WGSL / Títulos | Deep Twilight | `#03045E` |
| Serie PyTorch / Ejes | French Blue | `#023E8A` |
| Serie TensorFlow.js | Bright Teal Blue | `#0077B6` |
| Acentos / Anotaciones | Blue Green | `#0096C7` |
| Break-even Point | Turquoise Surf | `#00B4D8` |
| Barras / Heatmap medio | Sky Aqua | `#48CAE4` |
| Grillas / Áreas claras | Frosted Blue | `#90E0EF` / `#ADE8F4` |
| Fondos suaves | Light Cyan | `#CAF0F8` |

---

## Instalación y Ejecución

### 1. Entorno Python
```bash
python3 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ejecutar Pipeline Python (3 CSV iniciales + 3 CSV aleatorios + Consultas + PyTorch Baseline)
```bash
python3 main.py
```
Opciones CLI disponibles:
```bash
python3 main.py --scales 1000 10000 100000 --features 2 10 50 --epochs 100
python3 main.py --rango-edad "26-35" --problema "Ansiedad"
```

### 3. Ejecutar Benchmark WebGPU (WGSL) vs. TensorFlow.js en el Navegador
```bash
python3 -m http.server 8000
```
1. Abre `http://localhost:8000/web/index.html` en Chrome, Edge o navegador compatible con WebGPU.
2. Configura las escalas ($N \in \{10^3, 10^4, 10^5, 10^6\}$, $D \in [2, 100+]$) y ejecuta el benchmark.
3. Descarga `web_results.json`, guárdalo en `data/benchmarks/web_results.json` y ejecuta nuevamente `python3 main.py` para generar la gráfica consolidada y detectar el **Break-even Point**.

---

## Flujo Recomendado de Git (Conventional Commits)

```bash
git init -b main
git add .gitignore requirements.txt
git commit -m "chore(init): initialize project structure and python dependencies"

git add src/utils/
git commit -m "feat(utils): add colorlog colored logging and custom exception hierarchy"

git add src/data/ data/raw/
git commit -m "feat(data): add 3 base CSV datasets, 3 random CSV generator, and scalability suite"

git add web/src/shaders/ web/src/webgpu_engine.js
git commit -m "feat(wgsl): implement vectorized gradient descent compute shaders with workgroup memory"

git add web/index.html web/src/tfjs_baseline.js web/src/main.js src/benchmarks/
git commit -m "perf(benchmark): add TensorFlow.js and PyTorch fp32 baselines with profiling metrics"

git add src/analytics/ src/visualization/ main.py
git commit -m "feat(analytics): add psychology consultation queries and Ocean Blue Serenity plots"

git remote add origin https://github.com/<tu-usuario>/proy-linear-regression-webgpu-eavt.git
git push -u origin main

# Último commit exclusivo de Documentación
git add README.md reports/figures/
git commit -m "docs: add complete project documentation, WGSL architecture guide, and benchmark protocol"
git push origin main
```
