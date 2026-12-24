# Tiny NPU Makefile
# Quick reference for common development tasks

# Directories
BUILD_DIR := sim/verilator/build
SIM_DIR := sim/verilator
PYTHON_DIR := python

# Default target
.PHONY: all
all: build

# Configure and build simulation (only if needed)
.PHONY: build
build:
	@if [ ! -f $(BUILD_DIR)/Makefile ]; then \
		mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && cmake ..; \
	fi
	@cd $(BUILD_DIR) && cmake --build . -j$$(nproc)

# Force rebuild (reconfigure + rebuild)
.PHONY: rebuild
rebuild:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && cmake ..
	@cd $(BUILD_DIR) && cmake --build . -j$$(nproc)

# Run all tests
.PHONY: test
test: build
	@cd $(BUILD_DIR) && ctest --output-on-failure

# Run tests without forcing rebuild
.PHONY: run-mac
run-mac:
	@cd $(BUILD_DIR) && ./test_mac_unit

.PHONY: run-systolic
run-systolic:
	@cd $(BUILD_DIR) && ./test_systolic_array

.PHONY: run-smoke
run-smoke:
	@cd $(BUILD_DIR) && ./test_npu_smoke

.PHONY: run-integration
run-integration:
	@cd $(BUILD_DIR) && ./test_integration

.PHONY: run-gpt2
run-gpt2:
	@cd $(BUILD_DIR) && ./test_gpt2_block

# Build + run individual tests (builds only if needed)
.PHONY: test-mac
test-mac: build
	@cd $(BUILD_DIR) && ./test_mac_unit

.PHONY: test-systolic
test-systolic: build
	@cd $(BUILD_DIR) && ./test_systolic_array

.PHONY: test-smoke
test-smoke: build
	@cd $(BUILD_DIR) && ./test_npu_smoke

.PHONY: test-integration
test-integration: build
	@cd $(BUILD_DIR) && ./test_integration

.PHONY: test-gpt2
test-gpt2: build
	@cd $(BUILD_DIR) && ./test_gpt2_block

# Clean build artifacts
.PHONY: clean
clean:
	@rm -rf $(BUILD_DIR)
	@echo "Build directory cleaned"

# Deep clean (including generated files)
.PHONY: distclean
distclean: clean
	@find . -name "*.vcd" -delete
	@find . -name "*.fst" -delete
	@find . -name "*.hex" -delete
	@find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	@find . -name "*.pyc" -delete
	@echo "All generated files cleaned"

# Deterministic benchmark harness
.PHONY: benchmark-deterministic
benchmark-deterministic: build
	@bash scripts/benchmark_deterministic.sh

# First-token evaluation harness (reference vs simulated)
.PHONY: eval-first-token
eval-first-token:
	@python3 -m python.eval_first_token --prepare

# Prompt variation harness (interactive quality check)
.PHONY: eval-prompt-variation
eval-prompt-variation:
	@python3 -m python.eval_prompt_variation

# Generate GPT-2 weights for inference demo
.PHONY: weights
weights:
	@mkdir -p $(BUILD_DIR)/demo_data
	@DEMO_OUTDIR=$(BUILD_DIR)/demo_data python3 $(PYTHON_DIR)/tools/export_gpt2_weights.py
	@DEMO_OUTDIR=$(BUILD_DIR)/demo_data python3 $(PYTHON_DIR)/tools/quantize_pack.py
	@echo "Weights exported to $(BUILD_DIR)/demo_data/"

# Run inference demo (requires weights)
.PHONY: infer
infer: build weights
	@cd $(BUILD_DIR) && ./demo_infer --datadir demo_data --prompt "Hello" --max-tokens 10

# Run inference with custom prompt
# Usage: make infer-prompt PROMPT="Your prompt here"
.PHONY: infer-prompt
infer-prompt: build weights
	@cd $(BUILD_DIR) && ./demo_infer --datadir demo_data --prompt "$(PROMPT)" --max-tokens 10

# Format code (requires verible or verilator)
.PHONY: format
format:
	@find rtl -name "*.sv" -exec verilator --lint-only {} + 2>/dev/null || echo "Verilator format check complete"

# Lint RTL
.PHONY: lint
lint:
	@verilator --lint-only -Wall rtl/npu_top.sv 2>/dev/null || true

# Target-independent synthesis frontend/lowering check, separate from simulation.
.PHONY: synth-smoke
synth-smoke:
	@bash scripts/check_synthesis_smoke.sh

# Check FSM case/default coverage
.PHONY: fpga-ecp5
fpga-ecp5:
	@bash scripts/fpga_map_ecp5.sh

.PHONY: check-fsm-case
check-fsm-case:
	@bash scripts/check_fsm_case_coverage.sh

# Warning summary report
.PHONY: lint-summary
lint-summary:
	@bash scripts/lint_warning_summary.sh

# Help
.PHONY: help
help:
	@echo "Tiny NPU - Available targets:"
	@echo ""
	@echo "  Build:"
	@echo "    make build          - Build (configure only if needed)"
	@echo "    make rebuild        - Force reconfigure + rebuild"
	@echo ""
	@echo "  Test (auto-build if needed):"
	@echo "    make test           - Run all tests via ctest"
	@echo "    make test-mac       - Build (if needed) + run MAC unit test"
	@echo "    make test-systolic  - Build (if needed) + run systolic array test"
	@echo "    make test-smoke     - Build (if needed) + run smoke test"
	@echo "    make test-integration - Build (if needed) + run integration test"
	@echo "    make test-gpt2      - Build (if needed) + run GPT-2 block test"
	@echo ""
	@echo "  Run (no rebuild):"
	@echo "    make run-mac        - Run MAC unit test (no build)"
	@echo "    make run-systolic   - Run systolic array test (no build)"
	@echo "    make run-smoke      - Run smoke test (no build)"
	@echo "    make run-integration- Run integration test (no build)"
	@echo "    make run-gpt2       - Run GPT-2 block test (no build)"
	@echo ""
	@echo "  Inference:"
	@echo "    make benchmark-deterministic - Run deterministic benchmark harness"
	@echo "    make eval-first-token - Evaluate first-token reference vs simulated match rate"
	@echo "    make eval-prompt-variation - Check prompt-set output diversity summary"
	@echo "    make weights        - Export and quantize GPT-2 weights"
	@echo "    make infer          - Run inference demo with default prompt"
	@echo "    make infer-prompt PROMPT=\"...\" - Run with custom prompt"
	@echo ""
	@echo "  Maintenance:"
	@echo "    make clean          - Remove build directory"
	@echo "    make distclean      - Remove all generated files"
	@echo "    make format         - Format SystemVerilog code"
	@echo "    make lint           - Lint RTL with Verilator"
	@echo "    make synth-smoke    - Check full RTL lowering without technology mapping"
	@echo "    make fpga-ecp5      - Map and route a representative ECP5 hardware proxy"
	@echo "    make check-fsm-case - Fail on CASEINCOMPLETE/CASEOVERLAP warnings"
	@echo "    make lint-summary   - Produce warning-class summary CSV"
	@echo "    make help           - Show this help"

# Reproducible open-PDK ASIC feasibility; see docs/ASIC.md for setup.
.PHONY: asic-sky130 asic-sky130-full asic-bank-test
asic-sky130:
	@bash scripts/asic/run_sky130.sh tile4

asic-sky130-full:
	@bash scripts/asic/run_sky130.sh full

asic-bank-test:
	@bash scripts/asic/test_bank.sh
