set macros {}
foreach inst [[ord::get_db_block] getInsts] {
    if {[[$inst getMaster] getName] eq "sky130_sram_2kbyte_1rw1r_32x512_8"} {
        lappend macros [$inst getName]
    }
}
set macros [lsort -dictionary $macros]
if {[llength $macros]!=32} {error "Expected exactly 32 real SRAM macros"}
# 4 rows of 8, two rows on each side of central compute/control area.
# Keep the prior compact coordinates exactly reproducible. Roomy adds
# 120 um horizontal and 200 um vertical macro-channel spacing.
# Neither floorplan claims compatibility with a particular shuttle.
if {![info exists npu_layout]} {set npu_layout compact}
switch -- $npu_layout {
    compact {set ys {150 650 3040 3540}; set x0 130; set pitch 760}
    roomy {set ys {150 850 3650 4350}; set x0 150; set pitch 880}
    expanded {set ys {150 1050 4450 5350}; set x0 180; set pitch 1010}
    default {error "Unknown SRAM macro floorplan: $npu_layout"}
}
for {set i 0} {$i<32} {incr i} {
    set x [expr {$x0+$pitch*($i%8)}]
    set y [lindex $ys [expr {$i/8}]]
    place_macro -macro_name [lindex $macros $i] -location [list $x $y] -orientation R0
}
