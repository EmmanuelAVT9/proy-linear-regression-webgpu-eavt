/**
 * Motor nativo de Regresión Lineal Vectorizada en WebGPU (WGSL).
 * Gestiona explícitamente Storage Buffers, Uniform Buffers y Staging Buffers.
 */

export class WebGPULinearRegression {
  constructor() {
    this.device = null;
    this.pipelines = {};
    this.warmupMs = 0;
  }

  async init(shaderSources) {
    if (!navigator.gpu) {
      throw new Error("WebGPU no está disponible en este navegador.");
    }

    const t0 = performance.now();
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("No se detectó un adaptador GPU compatible con WebGPU.");
    }

    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });

    const fwdMod = this.device.createShaderModule({ code: shaderSources.forward });
    const gradMod = this.device.createShaderModule({ code: shaderSources.gradReduce });
    const updMod = this.device.createShaderModule({ code: shaderSources.updateTheta });

    this.pipelines.forward = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: fwdMod, entryPoint: "main" },
    });
    this.pipelines.gradReduce = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: gradMod, entryPoint: "main" },
    });
    this.pipelines.updateTheta = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: updMod, entryPoint: "main" },
    });

    this.warmupMs = performance.now() - t0;
    return { warmupMs: this.warmupMs, limits: adapter.limits };
  }

  async fit(XFlat, yVec, m, d, { alpha = 0.05, epochs = 100 } = {}) {
    if (!this.device) {
      throw new Error("El motor WebGPU debe inicializarse con init() antes de fit().");
    }

    const numBlocks = Math.min(Math.ceil(m / 256), 256);

    // 1. Transferencia Host -> Device (CPU -> GPU)
    const tUpload0 = performance.now();
    const paramsBufData = new ArrayBuffer(16);
    const dv = new DataView(paramsBufData);
    dv.setUint32(0, m, true);
    dv.setUint32(4, d, true);
    dv.setFloat32(8, alpha, true);
    dv.setUint32(12, numBlocks, true);

    const uniformBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const xBuf = this.device.createBuffer({
      size: XFlat.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const yBuf = this.device.createBuffer({
      size: yVec.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const thetaBuf = this.device.createBuffer({
      size: d * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const errBuf = this.device.createBuffer({
      size: m * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const partialBuf = this.device.createBuffer({
      size: d * numBlocks * 4,
      usage: GPUBufferUsage.STORAGE,
    });

    this.device.queue.writeBuffer(uniformBuf, 0, paramsBufData);
    this.device.queue.writeBuffer(xBuf, 0, XFlat);
    this.device.queue.writeBuffer(yBuf, 0, yVec);
    this.device.queue.writeBuffer(thetaBuf, 0, new Float32Array(d));
    await this.device.queue.onSubmittedWorkDone();
    const h2dMs = performance.now() - tUpload0;

    const bgFwd = this.device.createBindGroup({
      layout: this.pipelines.forward.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: yBuf } },
        { binding: 3, resource: { buffer: thetaBuf } },
        { binding: 4, resource: { buffer: errBuf } },
      ],
    });
    const bgGrad = this.device.createBindGroup({
      layout: this.pipelines.gradReduce.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: errBuf } },
        { binding: 3, resource: { buffer: partialBuf } },
      ],
    });
    const bgUpd = this.device.createBindGroup({
      layout: this.pipelines.updateTheta.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: partialBuf } },
        { binding: 2, resource: { buffer: thetaBuf } },
      ],
    });

    // 2. Bucle de descenso de gradiente en GPU
    const tCompute0 = performance.now();
    const fwdGroups = Math.ceil(m / 256);

    for (let ep = 0; ep < epochs; ep++) {
      const encoder = this.device.createCommandEncoder();

      const p1 = encoder.beginComputePass();
      p1.setPipeline(this.pipelines.forward);
      p1.setBindGroup(0, bgFwd);
      p1.dispatchWorkgroups(fwdGroups);
      p1.end();

      const p2 = encoder.beginComputePass();
      p2.setPipeline(this.pipelines.gradReduce);
      p2.setBindGroup(0, bgGrad);
      p2.dispatchWorkgroups(numBlocks, d);
      p2.end();

      const p3 = encoder.beginComputePass();
      p3.setPipeline(this.pipelines.updateTheta);
      p3.setBindGroup(0, bgUpd);
      p3.dispatchWorkgroups(d);
      p3.end();

      this.device.queue.submit([encoder.finish()]);
    }
    await this.device.queue.onSubmittedWorkDone();
    const totalComputeMs = performance.now() - tCompute0;

    // 3. Transferencia Device -> Host (GPU -> CPU)
    const tDownload0 = performance.now();
    const stagingTheta = this.device.createBuffer({
      size: d * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const copyEnc = this.device.createCommandEncoder();
    copyEnc.copyBufferToBuffer(thetaBuf, 0, stagingTheta, 0, d * 4);
    this.device.queue.submit([copyEnc.finish()]);

    await stagingTheta.mapAsync(GPUMapMode.READ);
    const theta = new Float32Array(stagingTheta.getMappedRange().slice(0));
    stagingTheta.unmap();
    const d2hMs = performance.now() - tDownload0;

    [uniformBuf, xBuf, yBuf, thetaBuf, errBuf, partialBuf, stagingTheta].forEach((b) => b.destroy());

    const { mse, r2 } = evaluateMetricsFP32(XFlat, yVec, theta, m, d);

    return {
      platform: "WebGPU_WGSL",
      n: m,
      d: d - 1,
      epochs,
      warmup_ms: Number(this.warmupMs.toFixed(4)),
      epoch_ms: Number((totalComputeMs / epochs).toFixed(4)),
      total_compute_ms: Number(totalComputeMs.toFixed(4)),
      transfer_ms: Number((h2dMs + d2hMs).toFixed(4)),
      mse: Number(mse.toFixed(6)),
      r2: Number(r2.toFixed(6)),
      theta: Array.from(theta),
    };
  }
}

export function evaluateMetricsFP32(XFlat, yVec, theta, m, d) {
  let yMean = 0.0;
  for (let i = 0; i < m; i++) yMean += yVec[i];
  yMean /= m;

  let ssRes = 0.0;
  let ssTot = 0.0;
  for (let i = 0; i < m; i++) {
    let pred = 0.0;
    const off = i * d;
    for (let j = 0; j < d; j++) pred += XFlat[off + j] * theta[j];
    const diff = pred - yVec[i];
    ssRes += diff * diff;
    const dy = yVec[i] - yMean;
    ssTot += dy * dy;
  }
  const mse = ssRes / m;
  const r2 = ssTot > 0 ? 1.0 - ssRes / ssTot : 0.0;
  return { mse, r2 };
}
