# RTL throughput baseline and profiling

The packed simulation prints `PROFILE` records after each successful
numerical regression. These counters are collected in the simulator, not in
synthesized RTL. Count only the rising edges in the program execution loop,
excluding reset and AXI-Lite setup. Engine busy includes its completion state;
fetch covers the instruction read request through its valid response. All
remaining edges (including dispatch/start latency) are controller overhead.
The current serialized design must have zero overlapping engine/fetch cycles.
The test reconciles this partition against the independent execution-loop
cycle count, launch counts against raw opcodes, fetch requests against the
instruction count, and DMA byte totals against expected reads and writes.

AXI counts are actual handshakes. Waits count cycles where an address/data
valid is held without ready, or a read/write response is awaited without valid.
The memory model supplies deterministic stalls; the data below is not a
prediction of physical DDR latency or achieved clock frequency.

## Reproduce

Build and run the nine existing synthetic packed fixtures:

```sh
make rebuild
(cd sim/verilator/build && ./test_npu_packed)
```

For the external toy checkpoint (`sshleifer/tiny-gpt2`, hidden size 2,
two layers, vocabulary 50,257), obtain its pinned Flax msgpack and run:

```sh
mkdir -p /tmp/npu-checkpoint
curl -fsSL https://huggingface.co/sshleifer/tiny-gpt2/resolve/5f91d94/flax_model.msgpack -o /tmp/npu-checkpoint/flax_model.msgpack
echo '3cd4987249615ca870f2c18e657a62f0962aecad0eac790dd89362227310fd30  /tmp/npu-checkpoint/flax_model.msgpack' | sha256sum -c
python3 -m python.tools.pack_tiny_gpt2_checkpoint /tmp/npu-checkpoint/flax_model.msgpack /tmp/npu-profile-fixture --tokens 15496 995 0 --residual-frac 11 --logits
(cd sim/verilator/build && ./test_npu_packed /tmp/npu-profile-fixture)
```

No checkpoint or model-generated tensor files are stored in the repository.

## Baseline on RTL at 09f7420 (Verilator 5.032)

| Fixture | Total cycles | GEMM | DMA loads + stores | Fetch + control |
|---|---:|---:|---:|---:|
| Single block | 11,768 | 8,872 | 1,189 | 1,024 |
| Two blocks | 24,768 | 17,654 | 2,792 | 2,848 |
| Multihead | 19,520 | 11,108 | 4,310 | 2,506 |
| Tiny shape | 29,956 | 21,976 | 1,508 | 4,900 |
| Synthetic vocabulary head | 36,136 | 25,397 | 3,805 | 5,318 |
| Real toy checkpoint, full vocabulary | 6,818,288 | 3,647,791 | 3,163,107 | 5,774 |

Full-vocabulary result: all 50,257 raw logits and 98 intermediate tensors
matched the independent quantized golden, argmax 16046.

| Category | Cycles |
|---|---:|
| GEMM (53.5%) | 3,647,791 |
| DMA load | 604,572 |
| DMA store | 2,558,535 |
| Softmax | 172 |
| LayerNorm | 564 |
| GELU | 148 |
| Vector | 732 |
| Instruction fetch | 5,168 |
| Remaining control | 606 |
| **Total** | **6,818,288** |

DMA transferred 100,744 input bytes and 201,028 output bytes using one
AXI transaction per byte. GEMM state histogram (IDs correspond to the enum in
`gemm_engine.sv`):

| State | Cycles |
|---|---:|
| TILE_INIT | 3,162 |
| B_REQ / B_CAPTURE | 809,472 each |
| B_ROW | 50,592 |
| A_REQ / A_CAPTURE | 809,472 each |
| ARRAY_START | 3,162 |
| ARRAY_FEED | 101,184 |
| ARRAY_COLLECT | 50,592 |
| STORE_RESULT | 201,184 |
| DONE_STATE | 27 |

The four operand-request/capture states alone account for 3,237,888 cycles
(47.5% of total). Most of those slots represent zero padding for the tiny
hidden dimension. First optimize partial-tile loading while preserving
zero padding, full tile behavior and golden results. Next address single-byte
DMA, especially vocabulary output. Re-profile after every change; these
fixture-dependent percentages should not be generalized to full-size models.

## Partial-tile operand traversal optimization

B row staging is cleared after each weight-row load, so only valid N columns
need SRAM reads. Padded K rows are written to the array as all-zero rows,
without request/capture cycles. A tile banks are cleared in parallel when the
last weight row is loaded, then only valid M rows and K columns are requested
and captured. Full-size tile traversal and the array compute schedule are
unchanged. The independent GEMM test verifies request/capture counts from
matrix dimensions across irregular tiles, transpose and accumulation.

| Fixture | Baseline | Optimized | Reduction |
|---|---:|---:|---:|
| Directed signed multi-tile GEMM test | 47,463 | 25,567 | 46.1% |
| Single synthetic block | 11,768 | 4,188 | 64.4% |
| Two synthetic blocks | 24,768 | 9,340 | 62.3% |
| Multihead | 19,520 | 10,684 | 45.3% |
| Tiny shape | 29,956 | 10,000 | 66.6% |
| Synthetic vocabulary head | 36,136 | 13,260 | 63.3% |
| Real toy checkpoint, full vocabulary | 6,818,288 | 3,794,508 | 44.3% |

The real checkpoint's GEMM time falls from 3,647,791 to 624,051 cycles
(82.9% reduction); B request/capture now each consume 100,634 cycles, and A
request/capture each consume 6,440. This matches exact real operand counts.
All 50,257 logits are byte-identical to baseline, all 98 tensor checks pass,
and the same result and cycle count pass through the sv2v-converted source.
All nine converted synthetic fixtures pass as well.

The next bottleneck is DMA: 3,163,067 cycles (83.4% of total), predominantly
the 201,028 output bytes at 2,558,535 cycles. Optimize aligned wide AXI beats
while retaining byte granularity at unaligned boundaries; re-profile before
taking on further GEMM changes. The synthesis smoke check preserves 64 KiB
synchronous SRAM and reports no structural problems; coarse operator count
increases from 5,230 to 5,832 (11.5%) due to bulk zeroing logic. This is not
a mapped area or timing result.
