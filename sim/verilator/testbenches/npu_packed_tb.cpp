// Execute Python-compiled raw program bytes with DDR payload, no C++ instruction construction.
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <verilated.h>
#include "Vnpu_packed.h"
#include "Vnpu_packed___024root.h"
#include "common/npu_program_test.h"
#include "common/axi_memory.h"
#include "common/packed_profile.h"
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
static Bytes read_bytes(const fs::path& p){
    std::ifstream f(p,std::ios::binary);
    if(!f)throw std::runtime_error("Cannot read fixture "+p.string());
    return Bytes(std::istreambuf_iterator<char>(f),{});
}
static Bytes unhex(const std::string&s){
    Bytes out;
    if(s.size()%2)throw std::runtime_error("Invalid hex");
    for(size_t i=0;i<s.size();i+=2)out.push_back(uint8_t(std::stoul(s.substr(i,2),nullptr,16)));
    return out;
}
struct Tensor{std::string name;unsigned addr;Bytes bytes;bool guarded=true;bool cache=false;};
static int run(const fs::path&path){
    auto raw=read_bytes(path/"program.bin"),sram=read_bytes(path/"sram.bin"),ddr=read_bytes(path/"ddr.bin");
    std::ifstream check(path/"checks.txt");
    std::string header;std::getline(check,header);std::istringstream fields(header);
    uint32_t base,output,ucode_base=0xF600;unsigned count,instructions;
    if(!(fields>>base>>output>>count>>instructions)||instructions*16!=raw.size())return 1;
    std::string optional;
    if(fields>>optional){
        size_t consumed=0;
        ucode_base=std::stoul(optional,&consumed,10);
        if(consumed!=optional.size() || (fields>>optional))return 1;
    }
    if(ucode_base<0x1000||ucode_base>0xFFF0||ucode_base%16||
       sram.size()!=65536 || raw.empty() || raw.size()%16 || raw.size()>65536-ucode_base ||
       !std::equal(raw.begin(),raw.end(),sram.begin()+ucode_base))return 1;
    std::vector<Tensor> expected,audits;std::vector<uint32_t> reads;std::vector<unsigned> guards;Bytes result;
    int expected_argmax=-1, expected_token=-1;
    unsigned min_overlap=0;
    for(char type;check>>type;){
        if(type=='T'||type=='S'||type=='D'||type=='C'){
            Tensor t;std::string hex;check>>t.name>>t.addr>>hex;t.bytes=unhex(hex);
            t.guarded=type!='S';
            t.cache=type=='C';
            if(type=='D'||type=='C')audits.push_back(t);else expected.push_back(t);
        }
        else if(type=='G'){unsigned addr;check>>addr;if(addr>=ucode_base)return 1;guards.push_back(addr);}
        else if(type=='R'){uint32_t addr;unsigned n;check>>addr>>n;for(unsigned i=0;i<n;++i)reads.push_back(addr+i);}
        else if(type=='O'){std::string hex;check>>hex;result=unhex(hex);}
        else if(type=='L'){check>>expected_argmax;}
        else if(type=='K'){check>>expected_token;}
        else if(type=='P'){check>>min_overlap;}
        else return 1;
    }
    if(expected.empty()||result.size()!=count||reads.empty())return 1;
    size_t write_count=count;
    for(const auto& t:audits)write_count+=t.bytes.size();
    AxiMemory bus;
    // Keep regression memory stalls unchanged. A deliberate opt-in
    // sensitivity run measures the same workload with continuous R beats.
    if (const char* stream = std::getenv("TINY_NPU_STREAM_READS")) {
        if (std::string(stream) != "1") throw std::runtime_error("TINY_NPU_STREAM_READS must be 1 when set");
        bus.stream_reads = true;
        std::cout << "MEMORY MODEL: continuous eligible R beats (not default stalled regression)\n";
    }
    for(unsigned i=0;i<ddr.size();++i)bus.mem[base+i]=ddr[i];
    std::vector<std::pair<uint16_t,uint8_t>> initial;
    for(unsigned i=0;i<ucode_base;++i)if(sram[i])initial.emplace_back(i,sram[i]);
    PackedProfile profile;
    unsigned measured=0;
    int status=run_npu_program_test<Vnpu_packed>(path.filename().string().c_str(),{},initial,[&](Vnpu_packed&top){
        const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;
        for(const auto&t:expected){
            for(unsigned i=0;i<t.bytes.size();++i)if(mem[t.addr+i]!=t.bytes[i]){
                if(++errors<=10)std::cerr<<"FAIL "<<t.name<<"["<<i<<"] expected "<<unsigned(t.bytes[i])<<" got "<<unsigned(mem[t.addr+i])<<'\n';
            }
            if(t.guarded&&(mem[t.addr-1]!=0xA5||mem[t.addr+t.bytes.size()]!=0xA5))++errors;
        }
        for(unsigned a:guards)if(mem[a]!=0xA5)++errors;
        bool ok=!errors&&!bus.failed&&bus.reads==reads&&bus.writes.size()==write_count;
        size_t wi=0;
        for(const auto& t:audits){
            for(size_t i=0;i<t.bytes.size();++i,++wi)
                ok &= bus.mem[t.addr+i]==t.bytes[i] && wi<bus.writes.size() && bus.writes[wi]==t.addr+i;
            ok &= bus.mem[t.addr-1]==0xA5&&bus.mem[t.addr+t.bytes.size()]==0xA5;
        }
        for(unsigned i=0;i<count;++i,++wi)ok &= bus.mem[output+i]==result[i] && wi<bus.writes.size() && bus.writes[wi]==output+i;
        const auto layer_count=std::count_if(audits.begin(),audits.end(),[](const Tensor&t){return !t.cache;});
        if(ok&&layer_count)std::cout<<"PASS: "<<layer_count<<" independent DDR layer snapshots and guards\n";
        ok &= bus.mem[output-1]==0xA5&&bus.mem[output+count]==0xA5;
        if(expected_token>=0){
            if(count!=4)return false;
            uint32_t token=0;
            Bytes actual(4);
            for(unsigned i=0;i<4;++i){actual[i]=bus.mem[output+i];token|=uint32_t(actual[i])<<(8*i);}
            ok &= token==uint32_t(expected_token);
            if(ok){
                std::ofstream dump(path/"actual_token.bin",std::ios::binary);
                dump.write(reinterpret_cast<const char*>(actual.data()),actual.size());
                ok &= bool(dump);
                std::cout<<"PASS: on-chip token "<<token<<'\n';
            }
        }
        if(expected_argmax>=0){
            if(count%4 || count==0)return false;
            Bytes actual(count);
            int argmax=-1;int64_t best=INT64_MIN;
            for(unsigned i=0;i<count;++i)actual[i]=bus.mem[output+i];
            for(unsigned i=0;i<count/4;++i){
                uint32_t bits=0;
                for(unsigned k=0;k<4;++k)bits|=uint32_t(actual[i*4+k])<<(8*k);
                int64_t score=bits&0x80000000u ? int64_t(bits)-0x100000000LL:bits;
                if(score>best){best=score;argmax=int(i);}
            }
            ok &= argmax==expected_argmax;
            if(ok){
                std::ofstream dump(path/"actual_logits.bin",std::ios::binary);
                dump.write(reinterpret_cast<const char*>(actual.data()),actual.size());
                ok &= bool(dump);
                std::cout<<"PASS: "<<count/4<<" raw vocabulary logits, argmax "<<argmax<<'\n';
            }
        }
        if(ok)std::cout<<"PASS: Python packed "<<path.filename().string()<<", "<<instructions<<" raw instructions, "<<expected.size()<<" tensors, DMA and guards\n";
        else std::cerr<<"FAIL: packed program "<<errors<<" SRAM mismatches or DMA errors\n";
        return ok;
    },std::max(500000u,64u*(unsigned(write_count)+unsigned(reads.size()))),[&](Vnpu_packed&top,unsigned cycle){bus.step(top,cycle);},raw,ucode_base,
        [&](Vnpu_packed&top){profile.observe(top);},&measured);
    if(status) return status;
    profile.print();
    if(!profile.validate(raw,measured,reads.size(),write_count)||profile.gemm_dma_overlap<min_overlap){
        std::cerr<<"FAIL: profile does not reconcile with program cycles, instructions, or DMA bytes\n";
        return 1;
    }
    const auto cache_count=std::count_if(audits.begin(),audits.end(),[](const Tensor&t){return t.cache;});
    if(cache_count){
        // Export actual bus bytes, not the expected values from checks.txt.
        // A caller must use a fresh fixture directory and successful exit.
        std::ofstream dump(path/"actual_cache.bin",std::ios::binary);
        for(const auto&t:audits)if(t.cache){
            for(size_t i=0;i<t.bytes.size();++i)dump.put(char(bus.mem.at(t.addr+i)));
        }
        dump.close();
        if(!dump)return 1;
        std::cout<<"PASS: "<<cache_count<<" independent DDR K/V cache tensors and guards\n";
    }
    return 0;
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    if(argc==2) return run(fs::absolute(argv[1]));
    fs::path root=fs::absolute(PACKED_FIXTURE_DIR);
    return run(root/"single")||run(root/"stack")||run(root/"multihead")||run(root/"tinyshape")||run(root/"scaled")||run(root/"mixed")||run(root/"mixed10")||run(root/"head")||run(root/"relocated")||run(root/"greedy")||run(root/"greedy_tie")||run(root/"greedy_last")||run(root/"greedy_single")||run(root/"reuse_deep")||run(root/"reuse_logits")||run(root/"reuse_greedy")||run(root/"compact_wide")||run(root/"compact_hidden")||run(root/"strided_wide")||run(root/"strided_small")||run(root/"prefetch_vocab")||run(root/"prefetch_tail")||run(root/"aligned_logits")||run(root/"aligned_odd")||run(root/"fast_select_tie")||run(root/"fast_projection");
}
