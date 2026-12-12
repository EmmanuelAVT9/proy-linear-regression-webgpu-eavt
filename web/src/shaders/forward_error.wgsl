// Kernel 1: Cálculo paralelo del vector de residuales e = X * theta - y

struct Params {
    m: u32,          // Número de instancias (N)
    d: u32,          // Número de atributos incluyendo sesgo (D + 1)
    alpha: f32,      // Tasa de aprendizaje
    num_blocks: u32, // Cantidad de bloques de reducción
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> error_vec: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.m) {
        return;
    }

    var pred: f32 = 0.0;
    let row_offset = i * params.d;
    for (var j: u32 = 0u; j < params.d; j = j + 1u) {
        pred = fma(X[row_offset + j], theta[j], pred);
    }
    error_vec[i] = pred - y[i];
}
