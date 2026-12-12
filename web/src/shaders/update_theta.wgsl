// Kernel 3: Reducción final por característica y actualización de parámetros theta

struct Params {
    m: u32,
    d: u32,
    alpha: f32,
    num_blocks: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partial_grads: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;

const WG_SIZE: u32 = 256u;
var<workgroup> shared_final: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let tid = lid.x;
    let feature_j = wid.x;

    var val: f32 = 0.0;
    if (tid < params.num_blocks) {
        val = partial_grads[feature_j * params.num_blocks + tid];
    }
    shared_final[tid] = val;
    workgroupBarrier();

    var s: u32 = WG_SIZE >> 1u;
    while (s > 0u) {
        if (tid < s) {
            shared_final[tid] = shared_final[tid] + shared_final[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        let grad = shared_final[0] / f32(params.m);
        theta[feature_j] = theta[feature_j] - params.alpha * grad;
    }
}
