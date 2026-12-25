# STA uses the actual routed parasitics, not estimated placement RC.
# Physical-only fillers are omitted from the STA database; all signal cells,
# nets, clocks and extracted wire RC are unchanged.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
set platform "$::env(ORFS_ROOT)/flow/platforms/sky130hd"
set macro sky130_sram_2kbyte_1rw1r_32x512_8
read_liberty "$platform/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
read_liberty "$::env(OPENRAM_ROOT)/$macro/${macro}_TT_1p8V_25C.lib"
read_db "$result/5_2_route.odb"
read_sdc "$result/5_2_route.sdc"
set_propagated_clock [all_clocks]
read_spef "$result/6_final.spef"
report_clock_properties
report_clock_min_period -include_port_paths
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_tns -max -digits 4
report_tns -min -digits 4
puts "setup violation count [sta::endpoint_violation_count max]"
puts "hold violation count [sta::endpoint_violation_count min]"
report_checks -path_delay max -group_path_count 12 -endpoint_path_count 1 -format full_clock_expanded
report_checks -path_delay min -group_path_count 12 -endpoint_path_count 1 -format full_clock_expanded
exit
