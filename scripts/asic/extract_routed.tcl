# Independent OpenRCX process: power-grid/SAIF analysis deliberately not run.
# Actual extracted SPEF is kept before a new process performs STA.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
set platform "$::env(ORFS_ROOT)/flow/platforms/sky130hd"
set macro sky130_sram_2kbyte_1rw1r_32x512_8
read_liberty "$platform/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
read_liberty "$::env(OPENRAM_ROOT)/$macro/${macro}_TT_1p8V_25C.lib"
read_db "$result/6_final.odb"
read_sdc "$result/6_final.sdc"
set_propagated_clock [all_clocks]
source "$platform/setRC.tcl"
define_process_corner -ext_model_index 0 X
set_extraction_rules_file "$platform/rcx_patterns.rules"
extract_parasitics
write_spef "$result/6_final.spef"
exit
