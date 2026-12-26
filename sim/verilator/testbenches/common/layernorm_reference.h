#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

inline int signed_code(uint8_t x) { return x < 128 ? int(x) : int(x)-256; }
// Independent FP64 population statistics, signed Q4 x/gamma/beta/output.
// Epsilon = 2^-16 in real-value units (1/256 in raw-code variance).
inline std::vector<uint8_t> layernorm_reference(const std::vector<uint8_t>& x,
                                                const std::vector<uint8_t>& gamma,
                                                const std::vector<uint8_t>& beta, unsigned input_frac=4, bool rms=false) {
    std::vector<uint8_t> out;
    if(x.empty()) return out;
    double mean=0, var=0;
    const double scale=std::ldexp(1.0,input_frac);
    for(auto v:x) mean+=signed_code(v)/scale;
    mean/=x.size();
    if(rms) mean=0;
    for(auto v:x) {
        double d=signed_code(v)/scale-mean;
        var+=d*d;
    }
    var/=x.size();
    for(unsigned i=0;i<x.size();++i) {
        double normalized=(signed_code(x[i])/scale-mean)/std::sqrt(var+1.0/65536);
        double y=normalized*signed_code(gamma[i])+(rms?0:signed_code(beta[i]));
        out.push_back(uint8_t(std::clamp(std::nearbyint(y),-128.0,127.0)));
    }
    return out;
}
