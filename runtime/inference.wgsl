@group(0) @binding(0) var<storage, read> features: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= arrayLength(&output)) { return; }
    var value = 1.0 + weights[64];
    for (var h = 0u; h < 8u; h += 1u) {
        var dot = weights[48u + h];
        for (var f = 0u; f < 6u; f += 1u) {
            dot += features[row * 6u + f] * weights[h * 6u + f];
        }
        value += max(dot, 0.0) * weights[56u + h];
    }
    output[row] = clamp(value, 0.25, 2.5);
}
