#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
inline std::vector<uint8_t> softmax_reference(const std::vector<uint8_t>& in,unsigned row,bool causal){
    unsigned n=in.size(),valid=causal?std::min(n,row+1):n;
    std::vector<uint8_t> result(n,0);
    if(!valid)return result;
    auto code=[](uint8_t x){return x<128?int(x):int(x)-256;};
    int max=-128;
    for(unsigned i=0;i<valid;++i)max=std::max(max,code(in[i]));
    double sum=0;
    for(unsigned i=0;i<valid;++i)sum+=std::exp((code(in[i])-max)/16.0);
    for(unsigned i=0;i<valid;++i)
        result[i]=uint8_t(std::nearbyint(127*std::exp((code(in[i])-max)/16.0)/sum));
    return result;
}
