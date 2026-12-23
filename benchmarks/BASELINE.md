# Deterministic Baseline

Generated using Verilator 5.032 and the following commands:

```bash
make rebuild
make test
make benchmark-deterministic
```

Current expected output hashes (`benchmarks/results/deterministic_summary.csv`):

- `test_mac_unit`: `1d5c5c4870c7acae25bc9a05c514895ae03193c695a27fb92d1c98482433f9aa`
- `test_systolic_array`: `e8f6d7a4f59f2d9884dc998a90f68662810fb39dbd6279bfab926cb6e8ede509`
- `test_npu_smoke`: `24df99b0b4144a22819a8878de9e2fa553c114387122b152129c2fdcb6767b6a`
- `test_integration`: `b3433b6d8bfd55a8242501516e59f85a64e622c6ea987729ad7c54f87cf1c40d`
- `test_gpt2_block`: `30fd8eb6a885f895b544d7159cd107c6992a9078b0531bdd94e86be1863c422b`
- `test_microcode_controller`: `bd127a9375827f477be43c08a787c8963b4acb8697172c6d3708f687877d10fe`
- `test_npu_vector`: `ae8bef9950dfc8386019bdcbd632dce3fc3e7161142dbf73b30cc3a914db39ee`
- `test_npu_dma`: `07514e4922741cfb21b4ac8d60008ca2b630baebe58a30c654194a20afcfc3bc`
- `test_npu_gemm`: `bf8f76698f66828290963d88022561d380ec4014452654f8dd9ee7ec6fa25a2c`

- `test_npu_gelu`: `e98808d1953bc8932ade3bb904a835d2fd8232a4b4e0ab6d15cb59355bb75f77`

- `test_npu_layernorm`: `1126a7a7188d888c18ca493008d50fc01af5ff3aad7103f8e9a3ad3087e0fced`

- `test_npu_softmax`: `be2a5ad8bc683705f1d711b8ae496938c7dcaaff8652e5d62cad485b69612373`

- `test_npu_transformer`: `49487222293fbb9b9f71b78e8bf21617044b57d4186792a443f659f4120522a9`

- `test_npu_packed`: `4df03dd9fdaa4a336d7dec5cb32d7141051d5eb04a4dbc8ad5c8f50b53127869`

The instruction fetch now serializes sixteen synchronous SRAM bytes and waits for engine completion before each fetch. Cycle counts in top-level test output change intentionally; the controller and DMA tests also add response-delay, launch-window, and DMA-written instruction regressions. Numerical golden checks are unchanged and all deterministic hashes are stable across repeated runs. Isolated SRAM and controller Yosys checks pass, not full-chip mapped synthesis.

If outputs change, update this file in the same PR and explain why.
