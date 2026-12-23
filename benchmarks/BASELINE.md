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
- `test_integration`: `420397cb396d45c7061f8b7dd41dca2efb497f745144005617c2186feedffb48`
- `test_gpt2_block`: `477c7a4b2bcd5ef3da2160c8f28d75bbfa693d6505474c811c764e1328ecae70`
- `test_microcode_controller`: `5f821dadb5f690fcf91864ff10bf3d5f0b9cc75613bb4e3dbf0433342c541d2f`
- `test_npu_vector`: `e4338984a22123c606431a2264c66568826f6e462d1150fe2393232e8d593529`
- `test_npu_dma`: `183ee771223cad553d17792dc26200432e1b59d139ccffb0326e5cda6dcf5cea`
- `test_npu_gemm`: `159789f559c143ed3396b1e70c3a5a37cf9f5c23aa358901be1e400c5b27e90e`

- `test_npu_gelu`: `12e74ef74c2c3c7369fea5f608ac670993b9d6f826dd030f1cda81af456e467b`

- `test_npu_layernorm`: `d9aad6eb029e6567a2a15f3b5c2698052a0a2d275d5340e956cbad541b09bb08`

- `test_npu_softmax`: `f2d323cdb46fd060034067e64f06f62d9483f9552269f917261ebd0ae68e3963`

- `test_npu_transformer`: `e7c6c55df035b513f6b457ce21051ef9d5ade88dc34fabee7ab268c320d07e29`

- `test_npu_packed`: `9860e7cc16f198446244b2e48802afd1f5483cce7a91d63a1153ac7d13c2e5f8`

The packed regression also executes the head program with a relocated instruction base. Its hash changes due to the added fixture output; all earlier cases and other hashes are unchanged. Host greedy-loop tests are included in CTest separately. The actual checkpoint experiment runs separately and no checkpoint-derived files are in CI.

If outputs change, update this file in the same PR and explain why.
