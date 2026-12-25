# Exact #101 checkpoint; one signal-wire repair, no global reroute.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
read_db "$result/5_2_route_input.odb"
set b [ord::get_db_block]
set tech [ord::get_db_tech]
set n [$b findNet net3418]
if {$n == "NULL" || [llength [$n getITerms]] != 2 || [llength [$n getBTerms]] != 0} {
  error "Unexpected source net"
}
proc pins {net} {
  set result {}
  foreach pin [$net getITerms] {
    lappend result "[[$pin getInst] getName]/[[$pin getMTerm] getName]"
  }
  return [lsort $result]
}
set prior_pins [pins $n]
set old [$n getWire]
if {[$old length] != 151} {error "Unexpected source wire"}
proc decode_paths {wire} {
  set d [odb::new_dbWireDecoder]
  odb::dbWireDecoder_begin $d $wire
  set paths {}
  set path {}
  while {1} {
    set op [odb::dbWireDecoder_next $d]
    switch -- $op {
      0 {
        if {[llength $path]} {lappend paths $path}
        set layer [odb::dbWireDecoder_getLayer $d]
        set type [odb::dbWireDecoder_getWireType $d]
        set path [list [list path [$layer getName] $type]]
      }
      4 {lappend path [list point {*}[odb::dbWireDecoder_getPoint $d] [odb::dbWireDecoder_getProperty $d]]}
      5 {lappend path [list point_ext {*}[odb::dbWireDecoder_getPoint_ext $d] [odb::dbWireDecoder_getProperty $d]]}
      7 {lappend path [list techvia [[odb::dbWireDecoder_getTechVia $d] getName]]}
      12 {lappend paths $path; break}
      default {error "Unexpected source opcode $op"}
    }
  }
  odb::delete_dbWireDecoder $d
  return $paths
}
set paths [decode_paths $old]
if {[llength $paths] != 30} {error "Unexpected source path count"}
set expected {}
set trimmed 0; set extended 0; set moved 0
foreach p $paths {
  if {$p eq {{path met5 ROUTED} {point 2915940 149940 0} {point 2915940 151300 0}}} {
    incr trimmed
    set p {{path met5 ROUTED} {point_ext 2915940 150030 710 0} {point 2915940 151300 0}}
  }
  if {$p eq {{path met4 ROUTED} {point 2915940 147900 0} {point 2915940 149940 0}}} {
    incr extended
    set p {{path met4 ROUTED} {point 2915940 147900 0} {point 2915940 150030 0}}
  }
  if {$p eq {{path met4 ROUTED} {point 2915940 149940 0} {techvia M4M5_PR}}} {
    incr moved
    set p {{path met4 ROUTED} {point 2915940 150030 0} {techvia M4M5_PR}}
  }
  lappend expected $p
}
if {$trimmed != 1 || $extended != 1 || $moved != 1} {
  error "Exact source geometry did not match"
}
set nw [odb::dbWire_create $b]
set enc [odb::new_dbWireEncoder]
odb::dbWireEncoder_begin $enc $nw
foreach p $expected {
  foreach item $p {
    lassign $item type a v c prop
    switch $type {
      path {odb::dbWireEncoder_newPath $enc [$tech findLayer $a] $v}
      point {
        if {$c != 0} {error "Unexpected point property"}
        odb::dbWireEncoder_addPoint $enc $a $v
      }
      point_ext {
        if {$prop != 0} {error "Unexpected extended point property"}
        odb::dbWireEncoder_addPoint $enc $a $v $c
      }
      techvia {odb::dbWireEncoder_addTechVia $enc [$tech findVia $a]}
      default {error "Unexpected item $item"}
    }
  }
}
odb::dbWireEncoder_end $enc
odb::delete_dbWireEncoder $enc
if {[decode_paths $nw] ne $expected} {error "Encoded wire differs from exact intended paths"}
$nw attach $n
if {[pins $n] ne $prior_pins || ![design_is_routed -verbose]} {
  error "Connectivity or route completeness changed"
}
puts "Spacing ECO net3418: same two terminals, 30 paths, three edits, 27 unchanged."
puts "Before: [lindex $paths 11]; [lindex $paths 12]; [lindex $paths 27]"
puts "After: [lindex $expected 11]; [lindex $expected 12]; [lindex $expected 27]"
write_db "$result/5_2_route.odb"
exit
