import { WebGPULinearRegression } from "./webgpu_engine.js";
import { runTFJSBaseline } from "./tfjs_baseline.js";

const outputEl = document.getElementById("output");
const runBtn = document.getElementById("runBtn");
const exportBtn = document.getElementById("exportBtn");
const scalesInput = document.getElementById("scalesInput");
const featuresInput = document.getElementById("featuresInput");
const epochsInput = document.getElementById("epochsInput");

let latestResults = [];

function log(level, message) {
  const ts = new Date().toISOString().split("T")[1].slice(0, 8);
  outputEl.textContent += `[${ts}] [${level}] ${message}\n`;
  outputEl.scrollTop = outputEl.scrollHeight;
}

async function loadShaders() {
  const [forward, gradReduce, updateTheta] = await Promise.all([
    fetch("./src/shaders/forward_error.wgsl").then((r) => r.text()),
    fetch("./src/shaders/grad_reduce.wgsl").then((r) => r.text()),
    fetch("./src/shaders/update_theta.wgsl").then((r) => r.text()),
  ]);
  return { forward, gradReduce, updateTheta };
}

function generateSyntheticData(n, d) {
  const dBias = d + 1;
  const X = new Float32Array(n * dBias);
  const y = new Float32Array(n);
  const weights = new Float32Array(d);
  for (let j = 0; j < d; j++) weights[j] = ((j % 5) - 2) * 0.65;

  for (let i = 0; i < n; i++) {
    const off = i * dBias;
    X[off] = 1.0;
    let target = 3.5;
    for (let j = 0; j < d; j++) {
      const val = (Math.random() - 0.5) * 2.0;
      X[off + j + 1] = val;
      target += val * weights[j];
    }
    y[i] = target + (Math.random() - 0.5) * 0.2;
  }
  return { X, y, dBias };
}

runBtn.addEventListener("click", async () => {
  outputEl.textContent = "";
  latestResults = [];
  exportBtn.disabled = true;

  try {
    const scales = scalesInput.value.split(",").map((v) => parseInt(v.trim(), 10)).filter(Boolean);
    const d = parseInt(featuresInput.value, 10) || 50;
    const epochs = parseInt(epochsInput.value, 10) || 100;

    log("INFO", "Cargando y compilando shaders WGSL...");
    const shaders = await loadShaders();
    const engine = new WebGPULinearRegression();
    const { warmupMs } = await engine.init(shaders);
    log("INFO", `WebGPU inicializado (warm-up: ${warmupMs.toFixed(2)} ms).`);

    for (const n of scales) {
      log("INFO", `Generando dataset sintético N=${n.toLocaleString()}, D=${d}...`);
      const { X, y, dBias } = generateSyntheticData(n, d);

      const rWG = await engine.fit(X, y, n, dBias, { alpha: 0.05, epochs });
      const { theta: _t1, ...wgClean } = rWG;
      latestResults.push(wgClean);
      log(
        "INFO",
        `[WebGPU_WGSL] N=${n} | ${rWG.epoch_ms} ms/época | transf=${rWG.transfer_ms} ms | MSE=${rWG.mse} | R²=${rWG.r2}`
      );

      const rTF = await runTFJSBaseline(X, y, n, dBias, { alpha: 0.05, epochs, backend: "webgpu" });
      const { theta: _t2, ...tfClean } = rTF;
      latestResults.push(tfClean);
      log(
        "INFO",
        `[${rTF.platform}] N=${n} | ${rTF.epoch_ms} ms/época | transf=${rTF.transfer_ms} ms | MSE=${rTF.mse} | R²=${rTF.r2}`
      );
    }

    exportBtn.disabled = false;
    log("INFO", "Suite completada. Pulsa 'Exportar web_results.json' y guárdalo en data/benchmarks/.");
  } catch (err) {
    log("ERROR", err.message || String(err));
  }
});

exportBtn.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(latestResults, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "web_results.json";
  link.click();
});
