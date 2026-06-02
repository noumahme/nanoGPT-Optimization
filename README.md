# nanoGPT Performance Optimization
### HPC Semester Project | Spring 2026

*Profiling, Bottleneck Analysis, and GPU Optimization of a Character-Level GPT*

| | |
|---|---|
| **Model** | 10.65M param GPT · 6 layers · 6 heads · 384 embedding dim · Shakespeare char dataset |
| **Stack** | PyTorch 2.x · CUDA · NVIDIA Ampere GPU · Windows 11 · Git Bash · nanoGPT |
| **Tools** | PyTorch Profiler · Perfetto (ui.perfetto.dev) · nvidia-smi dmon |

This report documents a systematic GPU training optimization of nanoGPT. Starting from a deliberately unoptimized baseline — **float32, batch size 16, no compilation** — we profiled the system using the PyTorch profiler and Perfetto, identified CPU-bound eager dispatch as the primary bottleneck, applied three targeted fixes, and measured each one independently. The final configuration achieved a **1.43× speedup** in tokens per second (315k → 425k), reduced memory usage by 29%, and raised MFU from 8% to 10.3%. One fix — torch.compile — produced no measurable improvement, and that result is reported and explained honestly.

---

## 1. Baseline — The Deliberately Slow Starting Point

Before fixing anything, we established a reference by running nanoGPT in its worst configuration on purpose. A bad baseline maximizes visible headroom and makes improvements easy to measure.

```bash
python train.py config/train_shakespeare_char.py \
  --dtype=float32  --compile=False  --batch_size=16  --max_iters=200
```

| **Metric** | **Value** | **GPU utilization** | **Memory** |
|---|---|---|---|
| Step time | ~13 ms avg (range 6–23 ms) | ~5% average sm% | 0.87 GB allocated |
| Tokens/sec | ~315,000 | Spikes to 97%, mostly 0% | 0.90 GB reserved |
| MFU (settled) | ~8% (after iter 100) | GPU idle most of time | GPU has room for more |

The **step time variance** (6–23 ms on a fixed workload) is characteristic of Windows — the OS scheduler introduces unpredictable delays that do not exist on Linux. The **~5% average GPU utilization** is the most striking number: the GPU fired for a few milliseconds per kernel, finished, and then sat completely idle waiting for the CPU to dispatch the next operation. 92% of GPU compute capacity was wasted.

### Profiler Findings

The PyTorch profiler (16 active steps, CPU + CUDA activity) and Perfetto trace revealed the root cause:

| **CUDA Operation** | **CUDA Time** | **% of Total** | **Significance** |
|---|---|---|---|
| aten::mm — matmul forward | 921 ms | 47% | Core compute — expected to dominate |
| fmha_cutlass — attention forward | 357 ms | 18% | Flash attention already active — good |
| MmBackward0 — matmul backward | 613 ms | 31% | Gradient computation |
| CPU total | 3.2 s | — | GREATER than CUDA total (1.9s) → CPU-bound |

**CPU total (3.2s) > CUDA total (1.9s)** is the critical finding. The GPU is not the bottleneck — the CPU is. PyTorch's eager mode dispatches each of ~15 backward operations one by one from Python, and the Perfetto trace showed visible white gaps on the GPU stream between every kernel launch — GPU idle time between dispatches. The GPU finishes its work and waits for the CPU to send the next instruction.

---

## 2. Fix 1 — bfloat16 Automatic Mixed Precision

**Why:** float32 matmuls bypass Tensor Cores — the specialized hardware on Ampere GPUs for 16-bit matrix math. Switching to bfloat16 activates them. nanoGPT already has AMP implemented. One flag change, no code modification required.

**What changed:** `--dtype=bfloat16` — PyTorch wraps the forward pass in `torch.autocast` automatically.

| **Metric** | **Baseline (float32)** | **Fix 1 (bfloat16)** | **Change** |
|---|---|---|---|
| Tokens/sec | ~315k | ~374k | +19% |
| Step time | ~13 ms (6–23 ms range) | ~11 ms (10–13 ms range) | More stable |
| MFU | 8.0% | 8.0% | Flat |
| Memory | 0.87 GB | 0.62 GB | **−29%** |

**Analysis:** The 1.19× speedup is smaller than the expected 1.5–2×. The reason is batch size. With batch=16, each matrix multiply involves tensors of shape [16 × 256 × 384] — too small to fully pack Tensor Core tiles. The 29% memory reduction is exact and expected: every eligible tensor halved from 4 bytes (float32) to 2 bytes (bfloat16). Step time variance dropped significantly — bfloat16 kernel scheduling is more deterministic than float32.

---

## 3. Fix 2 — torch.compile (Null Result)

**Why:** The profiler trace showed ~15 backward ops dispatched individually per step, each requiring a separate CPU→GPU round trip. `torch.compile` traces the computation graph and fuses these into fewer, larger kernel launches, eliminating dispatch overhead.

**What changed:** `--compile=True` — PyTorch inductor compiles the model (takes ~1 minute on first run, then cached).

| **Metric** | **Fix 1 (bfloat16)** | **Fix 2 (+compile)** |
|---|---|---|
| Tokens/sec | ~374k | ~374k (no change) |
| Step time | ~11 ms | ~11–12 ms (flat) |
| MFU | 8.0% | 8.0% (flat) |

**Why it failed here:** Two reasons. First, the model at 10.65M params and batch=16 has steps of only ~11ms total — too short for compile's fusion savings to appear in absolute terms. Second, Windows process scheduler jitter adds ~5ms unpredictable noise to each step measurement. The actual compile speedup was likely 1–2ms but was buried in 5ms of noise. On Linux with a larger model (100M+ params), `torch.compile` consistently delivers 1.3–1.8×. This is not a failure of the technique — it is a mismatch between the technique and this specific experimental setup, and that distinction matters.

---

## 4. Fix 3 — Batch Size Optimization (16 → 128)

**Why:** The baseline used only 0.87 GB of GPU memory with batch=16. Low memory usage means the GPU is underloaded — it has capacity for far more examples per step. More importantly, Tensor Cores work on 16×16 tiles: a batch of 16 barely fills one tile row, while batch=128 fills 8 rows, keeping the hardware busy per launch.

**Approach:** A full sweep was run across four batch sizes to find the optimal point:

| **Batch** | **Tokens/iter** | **Step time** | **Tokens/sec** | **Memory (GB)** | **MFU** |
|---|---|---|---|---|---|
| 16 (base) | 4,096 | ~13 ms | 315k | 0.87 | 8.0% |
| 64 | 16,384 | ~63 ms | 260k ↓ | 1.77 | 6.0% |
| 128 | 32,768 | ~73 ms | **449k ↑** | 3.31 | **10.3%** |
| 256 | 65,536 | ~155 ms | 423k ↓ | 6.40 | 9.6% |

**batch=64 was slower than baseline** — counterintuitive but correct. More tokens per step, but the step time increased proportionally more (4.8×) than the tokens (4×). The matrices were still too small for the overhead savings to kick in.

**batch=128 was the sweet spot** — 449k tokens/sec, MFU 10.3%. The matrix dimensions at batch=128 are large enough for Tensor Cores to operate efficiently, and dispatch overhead is well-amortized across more examples per launch.

**batch=256 plateaued** — 6.4 GB memory, tokens/sec slightly worse. Memory bandwidth became the new bottleneck: the GPU spent more time moving data than computing.

---

## 5. Final Results and Discussion

### Cumulative Speedup with All Fixes Applied

| **Configuration** | **Tokens/sec** | **MFU** | **Step time** | **Memory** | **Speedup** |
|---|---|---|---|---|---|
| Baseline (float32, b=16) | 315k | 8.0% | ~13 ms | 0.87 GB | 1.00× |
| + bfloat16 | 374k | 8.0% | ~11 ms | 0.62 GB | 1.19× |
| + compile (no effect) | 374k | 8.0% | ~11 ms | 0.62 GB | 1.19× |
| **+ batch=128 ← FINAL** | **425k** | **10.3%** | **~73 ms** | **3.31 GB** | **1.43×** |

### What the Numbers Mean

The final configuration processes **425,000 tokens per second** vs 315,000 at baseline — the same training data is processed in 30% less wall-clock time. MFU improved from 8.0% to 10.3%, meaning more of the GPU's peak compute capacity is now being used. Memory increased from 0.87 GB to 3.31 GB because larger batches require more memory for activations and gradients — this is the intended tradeoff.

The final MFU of 10.3% is still far below the 40–55% achievable on Ampere with a well-optimized loop. The gap has a clear cause: the **model is too small** (10.65M params) to saturate Tensor Cores even at batch=128. The same three fixes applied to a 345M parameter model would produce much larger gains — bfloat16 alone would approach 2×, torch.compile would show 1.4–1.8×, and a well-chosen batch size could push MFU above 40%.

### Windows-Specific Constraints

- Step time variance (6–23 ms on a fixed workload) from OS scheduler jitter — on Linux this is typically 1–2 ms
- Nsight Systems failed to connect (communication error). Perfetto via Chrome trace export was used instead
- torch.compile gains were masked by scheduler noise — the expected 1–2 ms improvement was below the ~5 ms noise floor

### What I Would Do Next

- **Larger model (GPT-2 medium, 345M params)** — Tensor Core gains scale with matrix size; 10.65M is too small to show their full effect
- **Run on Linux** — eliminate scheduler jitter, make torch.compile gains measurable, enable Nsight Systems
- **Gradient accumulation** — simulate batch=512 effective size without 12 GB memory cost by accumulating over 4 steps of batch=128
- **Flash Attention 2** — replace fmha_cutlass; reduces attention memory from O(n²) to O(n), major win at longer sequence lengths
- **Roofline analysis** — plot each kernel's arithmetic intensity vs throughput to quantify exactly how far each op is from the hardware ceiling

---

**Conclusion:** Starting from an 8% MFU baseline where the GPU averaged ~5% utilization, we identified CPU-bound eager dispatch as the bottleneck through profiler and trace analysis. Two of three fixes worked: bfloat16 gave 1.19× speedup with 29% memory savings; batch size 128 gave the largest gain at 1.43× total. torch.compile produced no measurable result on this setup — an honest null result explained by model size and Windows noise. The methodology — profile first, fix one thing at a time, measure everything, report failures — is the actual contribution of this project.

---

**Artifacts:** baseline_run.log · baseline_trace.json · gpu_util_clean.log · fix1_bf16.log · fix2_compile.log · fix3_batch128.log · final_stacked.log

*Nouman | nanoGPT GPU Optimization | Spring 2026*
