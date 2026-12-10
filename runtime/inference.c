#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API
#endif

static float relu(float x) { return x > 0.0f ? x : 0.0f; }
static float bound(float x) { return x < .25f ? .25f : (x > 2.5f ? 2.5f : x); }

#include "pinned.h"

API const char *forge_id(void) { return FORGE_ID; }

API void forge_float(const float *x, size_t count, float *out, const float *w, int input, int hidden) {
    const float *bias = w + input * hidden;
    const float *output = bias + hidden;
    for (size_t v = 0; v < count; ++v, x += input) {
        float sum = 1.0f + output[hidden];
        for (int h = 0; h < hidden; ++h) {
            float dot = bias[h];
            for (int f = 0; f < input; ++f) dot += x[f] * w[h * input + f];
            sum += relu(dot) * output[h];
        }
        out[v] = bound(sum);
    }
}

#ifndef FORGE_PORTABLE_ONLY
API void forge_special(const float *x, size_t count, float *out) {
    for (size_t v = 0; v < count; ++v, x += 6) out[v] = pinned(x);
}
#endif

#if !defined(FORGE_PORTABLE_ONLY) && !defined(FORGE_FLOAT_ONLY)
static int unpack(const uint8_t *p, int i, int bits) {
    if (bits == 8) return p[i] < 128 ? p[i] : p[i] - 256;
    const int val = (p[i >> 1] >> (4 * (i & 1))) & 15;
    return val < 8 ? val : val - 16;
}

API void forge_packed(const float *x, size_t count, float *out,
                      const uint8_t *p, const float *scales, int bits) {
    for (size_t v = 0; v < count; ++v, x += 6) {
        float sum = 1.0f + unpack(p, 64, bits) * scales[3];
        for (int h = 0; h < 8; ++h) {
            float dot = 0.0f;
            for (int f = 0; f < 6; ++f) dot += x[f] * unpack(p, h * 6 + f, bits);
            dot = dot * scales[0] + unpack(p, 48 + h, bits) * scales[1];
            sum += relu(dot) * (unpack(p, 56 + h, bits) * scales[2]);
        }
        out[v] = bound(sum);
    }
}
#endif
