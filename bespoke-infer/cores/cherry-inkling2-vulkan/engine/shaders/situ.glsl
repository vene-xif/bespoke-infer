// Exact SiTU epilogue, shared by situ.comp and mmv6.comp so both paths stay bit-identical.
// gate = first F rows, up = next F rows of each (row, expert) gate_up tensor.
#ifndef SITU_GLSL
#define SITU_GLSL
float situ_act(float g, float u, float beta, float lb) {
    float a = beta * tanh_s(g / beta) * sigmoid(g);
    if (lb > 0.0) u = lb * tanh_s(u / lb);
    return a * u;
}
#endif
