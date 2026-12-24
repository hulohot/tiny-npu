"""Fast host-side checks; the actual FPGA flow is exercised separately."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from generate_probe import generate
from summarize import main as summarize
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


class FpgaHelpersTest(unittest.TestCase):
    def test_all_core_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            generate(ROOT/"rtl/npu_top.sv",out)
            layout=json.loads((out/"probe_ports.json").read_text())
            self.assertEqual(layout["input_bits"],179)
            self.assertEqual(layout["output_bits"],211)
            for direction,bits in (("input",179),("output",211)):
                entries=[v for v in layout["ports"].values() if v["direction"]==direction]
                self.assertEqual([i for v in entries for i in range(v["offset"],v["offset"]+v["width"])],list(range(bits)))
            wrapper=(out/"probe.v").read_text()
            for name in layout["ports"]:
                self.assertIn(f".{name}(",wrapper)
            self.assertIn(".clk(clk),.rst_n(rst_n)",wrapper)

    def test_dsp_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"muls.txt";dst=Path(tmp)/"selected.txt"
            prefix=r"npu_fpga_probe/$flatten\core.\gemm.\array.$mul$npu.v:2328$"
            src.write_text("".join(prefix+str(i)+"\n" for i in reversed(range(1000,1256)))+
                           "npu_fpga_probe/controller.$mul$77\n")
            subprocess.run([sys.executable,str(HERE/"select_dsp.py"),str(src),str(dst),
                            "--budget","128"],check=True)
            self.assertEqual(dst.read_text().splitlines(),[prefix+str(i) for i in range(1000,1128)])
            bad=subprocess.run([sys.executable,str(HERE/"select_dsp.py"),str(src),str(dst),
                                "--budget","157"],capture_output=True)
            self.assertNotEqual(bad.returncode,0)

    def test_fit_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            mapped=Path(tmp)/"mapped.json"
            cells={f"core.sram.sram0.mem.{i}":{"type":"DP16KD"} for i in range(32)}
            cells.update({f"mac{i}":{"type":"MULT18X18D"} for i in range(128)})
            cells.update({f"carry{i}":{"type":"CCU2C"} for i in range(41821)})
            mapped.write_text(json.dumps({"modules":{"npu_fpga_probe":{"cells":cells}}}))
            with patch.object(sys,"argv",["summarize",str(mapped)]),contextlib.redirect_stdout(io.StringIO()) as out:
                summarize()
                self.assertIn("83642/83640",out.getvalue())
            with patch.object(sys,"argv",["summarize",str(mapped),"--require-fit"]),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    summarize()

    def test_report_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            mapped=Path(tmp)/"mapped.json";report=Path(tmp)/"report.json"
            cells={f"core.sram.sram0.mem.{i}":{"type":"DP16KD"} for i in range(32)}
            cells.update({f"mac{i}":{"type":"MULT18X18D"} for i in range(128)})
            mapped.write_text(json.dumps({"modules":{"npu_fpga_probe":{"cells":cells}}}))
            report.write_text(json.dumps({"utilization":{"DP16KD":{"used":32,"available":208}},
                                         "fmax":{"clk":{"achieved":42,"constraint":50}}}))
            with patch.object(sys,"argv",["summarize",str(mapped),str(report)]),contextlib.redirect_stdout(io.StringIO()) as out:
                summarize()
                self.assertIn("MISSED",out.getvalue())
            report.write_text(json.dumps({"utilization":{"DP16KD":{"used":209,"available":208}},
                                         "fmax":{"clk":{"achieved":42,"constraint":50}}}))
            with patch.object(sys,"argv",["summarize",str(mapped),str(report)]),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    summarize()


if __name__=="__main__":
    unittest.main()
