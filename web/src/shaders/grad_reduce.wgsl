// Kernel 2: Producto X^T * e con bucle grid-stride y reducción paralela en memoria compartida

struct Params {
    m: u32,
    d: u32,
    alpha: f32,
    num_blocks: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> error_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_grads: array<f32>;

const WG_SIZE: u32 = 256u;
var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let tid = lid.x;
    let block_id = wid.x;
    let feature_j = wid.y;
    let stride_total = params.num_blocks * WG_SIZE;

    var acc: f32 = 0.0;
    var i: u32 = block_id * WG_SIZE + tid;
    while (i < params.m) {
        acc = fma(X[i * params.d + feature_j], error_vec[i], acc);
        i = i + stride_total;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    // Reducción paralela en árbol (tree reduction)
    var s: u32 = WG_SIZE >> 1u;
    while (s > 0u) {
        if (tid < s) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        partial_grads[feature_j * params.num_blocks + block_id] = shared_sum[0];
    }
}
