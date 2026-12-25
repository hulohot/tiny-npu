# Export actual filled routed geometry independently of extraction / IR analysis.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
set platform "$::env(ORFS_ROOT)/flow/platforms/sky130hd"
set macro sky130_sram_2kbyte_1rw1r_32x512_8
read_liberty "$platform/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
read_liberty "$::env(OPENRAM_ROOT)/$macro/${macro}_TT_1p8V_25C.lib"
read_db "$result/5_route.odb"
read_sdc "$result/5_route.sdc"
set_propagated_clock [all_clocks]
source "$::env(ASIC_RUN)/global_connect.tcl"
global_connect
write_db "$result/6_final.odb"
write_sdc -no_timestamp "$result/6_final.sdc"
source "$::env(ORFS_ROOT)/flow/scripts/deleteRoutingObstructions.tcl"
deleteRoutingObstructions
write_def "$result/6_final.def"
exit
