#include <verilated.h>
#include "Vsystolic_small_param.h"
#include "common/array_index_test.h"
int main(int argc,char** argv) {
    Verilated::commandArgs(argc,argv);
    run_array_index_checks<Vsystolic_small_param,3>();
    return 0;
}
