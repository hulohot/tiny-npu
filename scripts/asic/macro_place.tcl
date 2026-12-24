set macros {}
foreach inst [[ord::get_db_block] getInsts] {
    if {[[$inst getMaster] getName] eq "sky130_sram_2kbyte_1rw1r_32x512_8"} {
        lappend macros [$inst getName]
    }
}
set macros [lsort -dictionary $macros]
if {[llength $macros]!=32} {error "Expected exactly 32 real SRAM macros"}
# 4 rows of 8, two rows on each side of central compute/control area.
# Spacious first baseline; no claim of fitting a specific shuttle.
set ys {150 650 3040 3540}
for {set i 0} {$i<32} {incr i} {
    set x [expr {130+760*($i%8)}]
    set y [lindex $ys [expr {$i/8}]]
    place_macro -macro_name [lindex $macros $i] -location [list $x $y] -orientation R0
}
