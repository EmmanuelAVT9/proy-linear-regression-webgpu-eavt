/**
 * Baseline 1: TensorFlow.js (backend WebGPU / WebGL) en fp32.
 */

export async function runTFJSBaseline(
  XFlat,
  yVec,
  m,
  d,
  { alpha = 0.05, epochs = 100, backend = "webgpu" } = {}
) {
  if (typeof tf === "undefined") {
    throw new Error("TensorFlow.js no está cargado en el documento.");
  }

  let activeBackend = backend;
  const tWarmup0 = performance.now();
  try {
    await tf.setBackend(activeBackend);
    await tf.ready();
  } catch {
    activeBackend = "webgl";
    await tf.setBackend(activeBackend);
    await tf.ready();
  }
  const warmupMs = performance.now() - tWarmup0;

  const tH2D0 = performance.now();
  const X = tf.tensor2d(XFlat, [m, d], "float32");
  const y = tf.tensor2d(yVec, [m, 1], "float32");
  let theta = tf.zeros([d, 1], "float32");
  const lrOverM = tf.scalar(alpha / m, "float32");
  await theta.data();
  const h2dMs = performance.now() - tH2D0;

  const tCompute0 = performance.now();
  for (let ep = 0; ep < epochs; ep++) {
    const nextTheta = tf.tidy(() => {
      const err = tf.sub(tf.matMul(X, theta), y);
      const grad = tf.matMul(X, err, true, false);
      return tf.sub(theta, tf.mul(grad, lrOverM));
    });
    theta.dispose();
    theta = nextTheta;
  }

  const tD2H0 = performance.now();
  const thetaArr = await theta.data();
  const tEnd = performance.now();

  const totalComputeMs = tD2H0 - tCompute0;
  const d2hMs = tEnd - tD2H0;

  const { mse, r2 } = tf.tidy(() => {
    const pred = tf.matMul(X, theta);
    const diff = tf.sub(pred, y);
    const ssRes = tf.sum(tf.square(diff)).dataSync()[0];
    const yMean = tf.mean(y);
    const ssTot = tf.sum(tf.square(tf.sub(y, yMean))).dataSync()[0];
    return { mse: ssRes / m, r2: ssTot > 0 ? 1.0 - ssRes / ssTot : 0.0 };
  });

  X.dispose();
  y.dispose();
  theta.dispose();
  lrOverM.dispose();

  return {
    platform: `TFJS_${activeBackend.toUpperCase()}`,
    n: m,
    d: d - 1,
    epochs,
    warmup_ms: Number(warmupMs.toFixed(4)),
    epoch_ms: Number((totalComputeMs / epochs).toFixed(4)),
    total_compute_ms: Number(totalComputeMs.toFixed(4)),
    transfer_ms: Number((h2dMs + d2hMs).toFixed(4)),
    mse: Number(mse.toFixed(6)),
    r2: Number(r2.toFixed(6)),
    theta: Array.from(thetaArr),
  };
}
