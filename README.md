# vllm-gaudi2

Optimized vLLM hardware plugin for **Intel Gaudi2 (`HL-225`, 96 GiB HBM2e, 2.45 TB/s)**.

Targets **Gaudi2 only** (not tested on Gaudi1 or Gaudi3). The Python package name remains `vllm_gaudi` for vLLM plugin discovery and upstream compatibility.

> **Testbed & 350 W Power Cap**: All benchmarks below were measured on a single `HL-225` (PCIe Gen3 x16) **hard-capped at 350 W** (stock TDP: 600 W; compute-bound stages such as prefill and high-concurrency decode run power-limited), Ubuntu 24.04, SynapseAI 1.24.2, PyTorch 2.13+hpu, vLLM `v0.34.0`.

## Benchmarks (1× HL-225, **350 W cap**)

### Decode & Serving Overview

| Model | Precision | Decode (`b=1`) | Batch / Multi-User | Quality & Key Optimizations |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (30 GDN + 10 QSA, 256E MoE + PLE + ViT) | W4A8 MoE (`pc`) + FP8 + FP8 KV (`1M` ctx) | `121.6–131.8 tok/s` (`k=0`) · `180.1–204.6` (MTP) | `436.6` (`b=4`) · `741.9` (`b=8`) · **`1,279.9`** (`b=8` MTP) | `38.95 GiB` offline (`52.9 s` load, `3.28×`), 13 TPC-C + MME W4 prefill (`8.97 ms/layer`), 2:1 FlashQLA |
| **Inkling 2 Mini** (26.4B Looped MoE + 23-layer ViT) | FP8 (`inkling2_fp8`) | `133.4–133.5 tok/s` (`c=1`) · `126.7–127.8` (HTTP) | `318.7` (`c=4`) · `487.6` (`c=8`) · HTTP `402.3` (`c=8`) | `25.55 GiB` HBM, 17 TPC-C (`2.87×` `c=1`), 6-layer groups, Gumbel sampler, `570 s` warm warmup (`4.0×`) |
| **Qwen3.8-27B** (48 GDN + 16 GQA) | FP8 + FP8 KV | `65.1 tok/s` (`15.35 ms`) | `449.6` (`b=8`) · `1,185` (`b=32`) · HTTP `268` out / `2,467` tot (`c=8`) · `298` out / `2,744` tot (`c=32`) | GSM8K `95.3%`, NLL `+0.0000`, GDN + FP8 TPC (`-20%` warmup), FlashQLA, MTP / DFlash2 |
| **LiquidAI LFM3** (`1.7B` / `VL-2B` / `Omni-2B`) | FP8 (`e4m3fn`) | `198.3 tok/s` (vendor) · `213.5` (HTTP) | `1,214.6` (`b=8`) · `1,636.0` (`b=32`, greedy `4,245`) · HTTP `1,445–1,460` out (`c=32`) | GSM8K `76.7%`, MMStar `74.4%`, WER `2.51%`, NLL `2.7795`, `G=12` groups + 64-group `_topk` |

### Qwen4-35B-A3B: Long-Context (`1M`) & HTTP E2E

| Workload | Context / Concurrency | Throughput | Latency / Memory / Quality |
|---|---|---|---|
| Sparse QSA decode (`b=1`) | `32K` / `247K` / `1M` | `120.1` / `110.8` / `80.3` (`k=0`) · `207.7` / `155.5` / **`116.4 tok/s`** (`k=2` MTP) | `3.01M–3.82M` FP8 KV tokens (`2.87×–3.64×` @ `1M`), `1M` needle recall PASS |
| Sparse QSA prefill (`b=1`) | `32K–247K` / `1M` | `980–1,082 tok/s` / `622 tok/s` | Paged QSA indexer + 2:1 FlashQLA + MME W4 prefill |
| HTTP `/v1/chat/completions` (`k=0`) | `c=1` / `c=4` / `c=8` (+ 4.5K doc) | `116.0–124.3` / `255.0` / `233.2` out (`612.9` total) `tok/s` | `c=1` TTFT `247–250 ms` · ITL P50 `8.0–12.5 ms` · `126/126` PASS · `39.0 GiB` load peak |

### Comparison vs. Upstream `vllm-project/vllm-gaudi`

Measured on the same single `HL-225` (`350 W` cap) with `vllm bench serve` (`2048` input / `256` output tokens) on **Qwen3.8-27B-FP8**:

| Metric | Upstream `vllm-gaudi` | `vllm-gaudi2` | Speedup |
|---|---:|---:|---:|
| `c=1` decode speed (`1 / TPOT`) | `33.5 tok/s` (`29.84 ms`) | `65.1 tok/s` (`15.35 ms`) | **1.94×** |
| `c=1` serve output throughput | `31.19 tok/s` | `59.8 tok/s` | **1.92×** |
| `c=8` serve output / total throughput | `113.8` / `1,048 tok/s` (`58.48 ms` TPOT) | `268.0` / `2,467 tok/s` (`23.3 ms` TPOT) | **2.35×** |
| `c=32` serve output / total throughput | `145.0` / `1,335 tok/s` (`166.4 ms` TPOT) | `298.2` / `2,744 tok/s` (`4.34 s` TTFT) | **2.06×** |
| **Qwen4-35B-A3B** / **Inkling 2 Mini** / **LiquidAI LFM3** | Not supported | Supported (W4A8/FP8 + custom TPC / MME / HPU backends) | — |

> The upstream `vllm-gaudi` baseline was recorded on the same hardware prior to the PyTorch 2.13 / `v0.34.0` upgrade (PyTorch 2.9, default prefix caching enabled); `vllm-gaudi2` runs with `--no-enable-prefix-caching` and `--kv-cache-dtype fp8_inc` as shown in Quick Start.

## Key Features

- **47 Custom Gaudi2 TPC-C Kernels ([`tpc/`](tpc/))**: 13 Qwen4 kernels (W4A8 256E MoE decode, pigeonhole tile binning + MME BF16 unpack, HyperConnection combine/gate-mix FP8, QSA paged indexer prep, and fused QKV norm + 3D M-RoPE), 22 Inkling2 decode/MoE kernels (MoE gate/grouping/FP8 GEMV, paged relative-bias attention, Block AttnRes, short-conv), and 12 GDN / fused FP8 norm-SwiGLU / LFM3 ShortConv kernels (`gdn_decode`, `gdn_verify`, `gdn_prep_decode`, `gdn_prep_verify`, `gdn_gated_rms_norm_f8`, `gaudi2_add_rms_norm_f8`, `gaudi2_sandwich_rms_norm_f8`, `gaudi2_silu_mul_f8`, `lfm3_short_conv_decode`), bundled with stock `libtpc_kernels.so` inside single-file `libgaudi2_tpc_proxy.so` (preserves Synapse recipe cache), PyTorch C++ ops (`tpc/torch/`), and simulator test suites (`tpc/tests/`).
- **Out-of-Tree Model Plugins (`vllm_gaudi/models/`)**: Full HPU backends for Qwen4-35B-A3B + native Async MTP (`qwen4_exp.py`, `qwen4_exp_mtp.py`, `1M` paged sparse QSA), Inkling 2 Mini (`inkling2/`), LiquidAI LFM3 / VL / Omni (`lfm3*.py`), and DFlash2 (`qwen3_dflash2.py`), registered through vLLM plugin entry points and guarded runtime hooks (`vllm_gaudi/patches.py`).
- **Decode, Sampling & Runtime Optimizations**: Multi-layer compiled decode groups (`layer_groups.py`, `loop.py`), single-graph compiled `HpuSampler` fast paths (64-group two-stage `_topk`, `[rows, cap]` Gumbel-max, finite max-centering), FlashQLA GDN prefill (`flashinfer_gaudi/`), zero-sync static-window `int32` chunked prefill, static-stack prefill & compact bucketing for Inkling2 (`4.0×` faster cold warmup, `17.6×` smaller recipe cache), native FP8→FP32 `lm_head` (`VLLM_HPU_FP8_LM_HEAD=1`), `int32` paged-attention indices, symbolic `fp8_gemm_v2` meta shapes, and zero-redundant-DMA decode (`13 → 4` H2D DMAs/step).
- **Offline Weight Converters ([`tools/convert_qwen4_gaudi2.py`](tools/convert_qwen4_gaudi2.py), [`tools/convert_inkling2_fp8.py`](tools/convert_inkling2_fp8.py))**: Pre-packs Qwen4-35B-A3B 256E MoE to TPC W4A8, fuses/quantizes large BF16 linears + `shared_expert` + `lm_head` to Gaudi2 per-channel FP8, and pre-halves PLE IEEE-E4M3 shards for Gaudi2 `fp8_143` safety (`64,361 → 1,623` keys, `56.0 → 38.95 GiB`, `3.28×` faster startup load with zero load-time HBM spike); streams Inkling 2 Mini NVFP4/MXFP8 routed experts to per-channel Gaudi2 FP8 (`max=240.0`).

## Installation

Install `vllm` at tag `v0.34.0` while pinning your installed Habana PyTorch packages, then install this plugin:

```bash
# 0. Pin existing Habana PyTorch packages so pip does not overwrite them
PINS=$(mktemp)
pip list --format=freeze | grep -iE '^(torch|habana|neural)' > "$PINS"

# 1. vLLM v0.34.0 (empty target)
git clone --branch v0.34.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
pip install -r <(sed '/^torch/d' requirements/build/cuda.txt) -c "$PINS"
VLLM_TARGET_DEVICE=empty pip install --no-build-isolation -e . -c "$PINS"
cd ..

# 2. This plugin
git clone https://github.com/lollipopkit/vllm-gaudi2.git
cd vllm-gaudi2
pip install --no-build-isolation -e . -c "$PINS"
rm -f "$PINS"

# 3. Optional: build custom Gaudi2 TPC-C kernels & PyTorch custom ops (requires habanatools)
cmake -S tpc -B tpc/build && make -C tpc/build -j
(cd tpc/torch && python setup.py build_ext --inplace)
```

## Quick Start

```bash
# Qwen4-35B-A3B (optional one-time offline W4A8/FP8 conversion: 56 -> 39 GiB, 3.28x faster load)
python tools/convert_qwen4_gaudi2.py /models/Qwen4-35B-A3B-FP8 /models/Qwen4-35B-A3B-Gaudi2-W4A8
VLLM_HPU_FORCE_CHANNEL_FP8=1 VLLM_HPU_TPC_MOE=1 VLLM_HPU_QWEN4_MOE_W4A8=pc \
VLLM_HPU_QWEN4_COMPILE_LAYER_GROUP_SIZE=6 VLLM_HPU_QWEN4_FP8_LINEAR=1 \
VLLM_HPU_QWEN4_TPC_HC=1 VLLM_HPU_QWEN4_SKIP_DECODE_GUARDS=1 \
VLLM_HPU_FLASHINFER_GDN=1 VLLM_HPU_GDN_TPC_DECODE=1 VLLM_HPU_FLASHINFER_GDN_PREFILL=1 \
VLLM_HPU_CGUID_DYNAMIC_QUANT=1 VLLM_HPU_FP8_LM_HEAD=1 \
GC_KERNEL_PATH=$PWD/tpc/build/libgaudi2_tpc_proxy.so \
vllm serve /models/Qwen4-35B-A3B-Gaudi2-W4A8 --trust-remote-code --kv-cache-dtype fp8 \
  --chat-template /models/Qwen4-35B-A3B-Gaudi2-W4A8/tokenizer-compat/chat_template.jinja \
  --max-model-len 1048576 --max-num-batched-tokens 8192 --no-enable-prefix-caching --port 8003

# Qwen3.8-27B-FP8 (compact GDN + direct-state TPC decode + FP8 KV)
VLLM_HPU_FLASHINFER_GDN=1 VLLM_HPU_FP8_LM_HEAD=1 \
VLLM_HPU_GDN_TPC_DECODE=1 VLLM_HPU_QWEN3_COMPILE_LAYER_GROUP_SIZE=4 \
GC_KERNEL_PATH=$PWD/tpc/build/libgaudi2_tpc_proxy.so \
vllm serve /models/Qwen3.8-27B-FP8 --kv-cache-dtype fp8_inc --no-enable-prefix-caching --port 8000

# LiquidAI LFM3-1.7B / VL-2B / Omni-2B
VLLM_HPU_LFM3_COMPILE_LAYER_GROUP_SIZE=12 \
GC_KERNEL_PATH=$PWD/tpc/build/libgaudi2_tpc_proxy.so \
vllm serve /models/LFM3-1.7B-FP8 --trust-remote-code --no-enable-prefix-caching --port 8001

# Thinking Machines Inkling 2 Mini (convert NVFP4/MXFP8 -> Gaudi2 FP8 once)
python tools/convert_inkling2_fp8.py /models/Inkling-2-Mini /models/Inkling-2-Mini-FP8
VLLM_HPU_FP8_LM_HEAD=1 INKLING2_FP8_ATTN=1 INKLING2_COMPILE_GROUP_SIZE=6 VLLM_FULL_WARMUP=1 \
GC_KERNEL_PATH=$PWD/tpc/build/libgaudi2_tpc_proxy.so \
vllm serve /models/Inkling-2-Mini-FP8 --no-enable-prefix-caching --port 8002
```

## Key Environment Variables

### Core TPC-C, FP8 & GDN

| Variable | Default | Purpose |
|---|---|---|
| `GC_KERNEL_PATH` | stock | Point to `tpc/build/libgaudi2_tpc_proxy.so` to enable custom TPC kernels with recipe caching |
| `VLLM_HPU_GAUDI2_FP8_TPC` | `1` | Enable fused FP8 norm/SwiGLU, GDN prep/gated-norm, and LFM3 ShortConv TPC kernels (when proxy & `gaudi2_fp8_tpc*.so` are present) |
| `VLLM_HPU_GAUDI2_FP8_TPC_MIN_ROWS` | `1` (with `CGUID_DYNAMIC_QUANT=1`) / `16` | Smallest flattened row count using 1-core-per-row FP8 norm/SwiGLU TPC kernels |
| `VLLM_HPU_GAUDI2_FP8_TPC_MAX_ROWS` | `64` | Largest flattened row count using fused FP8 norm/SwiGLU TPC kernels (`0` = unlimited; keeps `M>=128` prefill on SRAM N-sliced bundle) |
| `VLLM_HPU_FP8_LM_HEAD` | `0` | Quantize `lm_head` to per-channel FP8 post-load (supports direct FP8→FP32 logits) |
| `VLLM_HPU_FLASHINFER_GDN` | `0` | Enable FlashInfer-Gaudi GDN decode and FlashQLA prefill for Qwen3.8 / Qwen4 |
| `VLLM_HPU_GDN_TPC_DECODE` | `0` | Enable custom `gdn_decode` / `gdn_verify` TPC kernels for Qwen3.8 / Qwen4 |
| `VLLM_FULL_WARMUP` | `0` | Warm all buckets then disable Dynamo guard checks during decode |

### Model-Specific (Qwen4 / Qwen3.8 / LFM3 / Inkling 2)

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_HPU_QWEN4_MOE_W4A8` | `0` | Quantize Qwen4 256E MoE weights to 4-bit (`pc` per-channel or `g128` group-128) for TPC decode + MME prefill |
| `VLLM_HPU_QWEN4_COMPILE_LAYER_GROUP_SIZE` | `6` | Static decode layer group size for Qwen4 (`HpuQwen4ExpDecodeEntryGroup` + trailing groups) |
| `VLLM_HPU_QWEN3_COMPILE_LAYER_GROUP_SIZE` | `1` | Static decode layer group size for Qwen3.8 (recommended: `4`) |
| `VLLM_HPU_LFM3_COMPILE_LAYER_GROUP_SIZE` | `1` | Static decode layer group size for LFM3 (recommended: `12`) |
| `INKLING2_FP8_ATTN` | `1` | Quantize Inkling2 attention `qkvr` / `wo_ud` projections to FP8 at load time |
| `INKLING2_COMPILE_GROUP_SIZE` | `6` | Static decode layer group size for Inkling2 (8 groups across 48 visits) |
| `INKLING2_STATIC_PREFILL_STACK` | `1` | Fixed-capacity prefill Block AttnRes stack + explicit cache args (`42 → 11` Dynamo graphs/bucket) |
| `INKLING2_COMPACT_BUCKETS` | `1` | Compact non-contiguous PA prompt/decode bucketing (`72 → 12` prompt, `43 → 19` decode at `8k`) |
| `INKLING2_MOE_DENSE_CHUNK` | `512` | Token chunk size (`>=128`) for dense FP8 MoE prefill |
| `INKLING2_MOE_PACK_STATE` | `0` | Optional 8-input TPC `conv_state` packing epilogue (`0` keeps async DMA overlap default) |

See [`docs/configuration/env_variables.md`](docs/configuration/env_variables.md) for all upstream `vllm_gaudi` flags.

## Tests

```bash
# Python unit tests (set VLLM_USE_FAKE_HPU=1 to run CPU-only tests without a Gaudi2 card)
VLLM_USE_FAKE_HPU=1 pytest -q \
  tests/unit_tests/test_plugin_migrations.py \
  tests/unit_tests/vendored_v1/test_imports.py \
  tests/unit_tests/spec_decode/test_hpu_dflash.py \
  tests/unit_tests/sample/test_hpu_penalties.py \
  tests/unit_tests/test_gaudi2_fp8_tpc.py \
  tests/unit_tests/test_flashinfer_gaudi_gdn.py \
  tools/test_convert_qwen4_gaudi2.py \
  tools/test_convert_inkling2_fp8.py \
  tools/test_inkling2_hpu_ops.py

# HPU vision tower test (requires Gaudi2)
pytest -q tests/unit_tests/test_hpu_lfm3_vl_tower.py

# Gaudi2 TPC simulator suites (requires habanatools)
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/gdn_decode_test 6 2
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/gaudi2_fp8_ops_test
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/inkling2_attn_res_test
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/inkling2_ops_test
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/inkling2_moe_test
LD_LIBRARY_PATH=/usr/lib/habanatools tpc/build/qwen4_moe_w4a8_test
```

## License

Licensed under [Apache-2.0](LICENSE). See [`NOTICE`](NOTICE) for third-party attributions (`vllm-project/vllm-gaudi`, `1Cat-vLLM-Gaudi`, and Habana Labs BSD-2-Clause TPC test helpers).
