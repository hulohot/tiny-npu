# Independent read-only layout checks, each in its own process.
set result "$::env(ASIC_RUN)/output/results/sky130hd/tiny_npu_full/base"
set reports "$::env(ASIC_RUN)/output/reports/sky130hd/tiny_npu_full/base"
read_db "$result/5_2_route.odb"
if {![design_is_routed -verbose]} {error "Design not fully routed"}
switch -- $::env(DRC_MODE) {
  local {
    drt::check_drc -box {2910000 143000 2926000 157000} -output_file "$reports/local_spacing_drc.rpt"
    if {[file size "$reports/local_spacing_drc.rpt"] != 0} {error "Local spacing check failed"}
  }
  tile {
    # The full-box checker exceeded the 9.7 GiB local memory limit.
    # Independently check overlapping tiles covering the entire 7200×5000 µm die.
    set col $::env(DRC_COL)
    set row $::env(DRC_ROW)
    if {$col < 0 || $col > 3 || $row < 0 || $row > 3} {error "Invalid tile"}
    set box [list [expr {max(0, $col*1800000-20000)}] [expr {max(0, $row*1250000-20000)}] [expr {min(7200000, ($col+1)*1800000+20000)}] [expr {min(5000000, ($row+1)*1250000+20000)}]]
    set report "$reports/spacing-tile-${col}-${row}.rpt"
    puts "Independent DRC tile $col/$row: $box"
    drt::check_drc -box $box -output_file $report
    puts "DRC report bytes: [file size $report]"
  }
  antenna {
    check_antennas -report_file "$reports/drt_antennas.log"
  }
  default {error "Unknown check mode"}
}
exit
