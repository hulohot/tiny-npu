# A single equivalent drive-strength change, selected using the actual
# extracted pass-3 SPEF.  Do not alter timing constraints or logic.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
set platform "$::env(ORFS_ROOT)/flow/platforms/sky130hd"
set macro sky130_sram_2kbyte_1rw1r_32x512_8
read_liberty "$platform/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
read_liberty "$::env(OPENRAM_ROOT)/$macro/${macro}_TT_1p8V_25C.lib"
read_db "$result/5_2_route_input.odb"
read_sdc "$result/5_2_route_input.sdc"
set_propagated_clock [all_clocks]
source "$platform/setRC.tcl"
set_routing_layers -signal met1-met5 -clock met3-met5
set b [ord::get_db_block]
set name _361064_
set i [$b findInst $name]
if {$i == "NULL" || [[$i getMaster] getName] != "sky130_fd_sc_hd__nand3_1"} {
  error "Unexpected source cell for the setup ECO"
}
proc pin_nets {inst} {
  set pairs [dict create]
  foreach it [$inst getITerms] {
    set n [$it getNet]
    if {$n == "NULL"} {error "Unexpected unconnected pin"}
    dict set pairs [[$it getMTerm] getName] [$n getName]
  }
  return $pairs
}
proc equal_pin_nets {a b} {
  if {[dict size $a] != [dict size $b]} {return 0}
  dict for {pin net} $a {
    if {![dict exists $b $pin] || [dict get $b $pin] ne $net} {return 0}
  }
  return 1
}
set prior [pin_nets $i]
set expected [dict create A {sram.sram0.select_a[0]} B net12439 C _329115_ Y _329116_ VGND VSS VNB VSS VPB VDD VPWR VDD]
if {![equal_pin_nets $prior $expected]} {
  error "Unexpected source pin connectivity"
}
puts "ECO pre [[$i getMaster] getName] [$i getLocation]: $prior"
global_route -start_incremental
replace_cell $name sky130_fd_sc_hd__nand3_4
detailed_placement -max_displacement {10 10}
check_placement -placeable -verbose
global_route -end_incremental
set i [$b findInst $name]
if {[[$i getMaster] getName] != "sky130_fd_sc_hd__nand3_4" || ![equal_pin_nets [pin_nets $i] $prior]} {
  error "ECO master or pin connectivity mismatch"
}
puts "ECO post [[$i getMaster] getName] [$i getLocation]: [pin_nets $i]"
write_sdc -no_timestamp "$result/5_2_eco_dirty.sdc"
write_db "$result/5_2_eco_dirty.odb"
exit
