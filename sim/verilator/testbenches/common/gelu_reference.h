#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>

// Signed INT8 fixed-point with four fractional bits; independent floating
// point golden calculation. Round to nearest, ties to even.
inline uint8_t gelu_reference(uint8_t code, unsigned frac=4) {
    const int input = code < 128 ? int(code) : int(code) - 256;
    const double scale=std::ldexp(1.0,frac);
    const double x = input / scale;
    const double y = (scale/2) * x * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) *
                               (x + 0.044715 * x*x*x)));
    return uint8_t(std::clamp(std::nearbyint(y), -128.0, 127.0));
}

// Independent host SiLU calculation with the selected fixed-point format.
inline uint8_t silu_reference(uint8_t code, unsigned frac=4) {
    const double x=(code<128?int(code):int(code)-256)/std::ldexp(1.0,frac);
    return uint8_t(std::clamp(std::nearbyint(std::ldexp(x/(1+std::exp(-x)),frac)),-128.0,127.0));
}
