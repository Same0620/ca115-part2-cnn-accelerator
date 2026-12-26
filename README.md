# CA 115-1 final project, Part 2: a CNN accelerator build

One complete Part 2 submission (`kernel.c`, `gemm.c`, `design.json`) for the MNIST CNN on gem5-SALAM, with the
`report.json` that the course grader wrote for it. For scale: the starter scores 20.47 and the top threshold is 0.45.

| Folder | Metric from the course grader | Metric with the handout's timing |
|---|---|---|
| [`handout-timing/`](handout-timing/) | **0.009924** | **0.009942** |

> **Before you use this:** the course requires individual work. These files are here to read and to learn from. Submitting
> them, or something derived from them, as your own is plagiarism under the course rules, and it is easy to detect: the
> timing of this design does not depend on the images, so a copy reproduces the times below to the last digit.

## Why there are two metric columns

The course README (`part2/README.md`, platform table, accelerator row) says "integer and logic operations 1 cycle".
The simulator configuration that the grader uses (`part2/grader/platform/config.yml`) gives `add`, `icmp` and `select`
`runtime_cycles: 0`. Subtract, multiply, shifts and and/or/xor take 1 cycle there, as the handout says.

A design can exploit that difference: loops that contain only add, compare and select take no simulated time. This build
does not. It was made to score the same either way, and it was measured both ways:

- **0.009924** with the course grader as it is.
- **0.009942** with `add`, `icmp` and `select` set to 1 cycle, as the handout says, and nothing else changed.

Two earlier builds in this repository scored lower (0.0055 and 0.0049) only because of that difference; with the
handout's timing the better documented of them scored about 0.47. They have been removed.

## The design

The accelerator computes the whole network in integer arithmetic, 16 images per call. The CPU only fills its buffers.

- **`cnn_prepare`** (`kernel.c`) turns the float weights of `cnn_data.h` into small integer codes at run time. The FC1
  weights become 2-bit codes (±1, ±3) or 1-bit codes (±2), for 128 of the 144 pooled positions and 52 of the 64 hidden
  units. The other weights and the biases become small integers in a 504-word header.
- **`cnn_forward`** (`kernel.c`) packs the pixels of 16 images as 4-bit codes (rows 2 to 26, columns 4 to 24), starts one
  accelerator call, and turns the 32 result words (a 6-bit code per logit) into the 160 logits.
- **`gemm.c`** is the accelerator: conv1, conv2, max-pool, FC1 and FC2 with no floating point. It was written by a
  generator script that is not in this repository, so it is long (2.0 MB) and not meant to be edited by hand.
- **`design.json`** is a small CPU (ROB 32, IQ 20), a 4 kB instruction cache, a 2 kB data cache, no L2, and a 6 × 6 × 622
  tile.

The accelerator:

- It has 732 8-bit multipliers and one 32-bit multiplier, 981 other integer operations and 44,446 register bits (the
  grader's count). conv1 and conv2 use 720 of the multipliers. FC1 needs none, because its weights are the codes ±1, ±2
  and ±3.
- It is a pipeline. A new loop turn starts every cycle, and every value that is kept from one turn to the next is
  updated by a single operation, so one turn per cycle also holds when an addition takes a cycle.
- Each pooled cell of each image takes 8 turns. A turn does conv1 for 2 positions × 8 channels and conv2 for 4 positions
  × 2 channels; then come the 2 × 2 max-pool and the additions into the 52 hidden-unit sums. A second loop finishes the
  hidden layer and computes the 10 outputs, one hidden unit per cycle.
- Two sets of holding registers (one byte per pooled value for 16 turns, and a second copy of the 128-byte conv1 patch)
  pass a value to its consumer only when it exists. They cost 0.007 mm² and 24 cycles. Without them the build is 0.3 %
  better with the course grader, but with the handout's timing an earlier version without them needed 2355 s of
  simulation, past the 1800 s limit.

The quantisation: many sets of quantisation constants are possible. The set used here was chosen by one measure only:
how closely the outputs of the quantised network match the outputs of the given float network (a KL divergence between
the two output distributions). The labels of the images are never used. The build loses 0.06 percentage points of
accuracy against the float network (0.9851 against 0.9857), and the metric formula turns that into a factor of
exp(0.06 / 0.5) = 1.13.

With the handout's timing (add, compare and select at 1 cycle) the full 16-image run is still 160/160 bit-exact, the
forward call takes 48.98 µs instead of 48.87 µs, and the simulation takes 946 s. That run's report is
[`handout-timing/report_handout_timing.json`](handout-timing/report_handout_timing.json).

Where the time goes for 16 images (about 60 µs including a tenth of the prepare time):

| Part | Time |
|---|---|
| Accelerator | 21.9 µs |
| DMA of the two input buffers and fixed platform gaps | 16.6 µs |
| Weight packing (T_prepare / 10) | 10.9 µs |
| Pixel packing and read-back on the CPU | 10.4 µs |

The area is 1.355 mm²: CPU and caches 0.41, scratchpads and DMA 0.17, accelerator logic 0.77 (multipliers and adders
0.57, registers 0.20, multiplexers 0.006).

## Numbers

From the course grader, unmodified, full run (16 simulated images, seed 1):

| | `handout-timing` |
|---|---|
| Metric | 0.009924 |
| Metric with add, compare and select at 1 cycle | 0.009942 (full run) |
| T_prepare (once per 160 images) | 109.28 µs |
| T_forward (16 images) | 48.87 µs |
| T_img | 3.737 µs |
| Area | 1.3548 mm² |
| Accuracy (float reference 0.9857) | 0.9851 |
| Accuracy loss | 0.06 pp |
| Logit RMSE (limit 0.30) | 0.1002 |
| gem5 against native | 160/160 bit-exact |
| Kernel code / initialised data | 9140 / 952 bytes |
| Simulation time on the host (limit 1800 s) | 431 s |

The build was also graded on seeds 2 to 7. Every run was valid and 160/160 bit-exact, with the same times. The metric
was 0.009924 on six of the seven seeds and 0.009727 on seed 6, where the accuracy loss is 0.05 points.

## How to run it

Copy the folder into the course repository and run the grader on it inside the course container, from the repository
root:

```
cp -r handout-timing <course-repo>/submission_ht
python3 part2/grader/grade.py submission_ht --check      # build, rules, area, accuracy
python3 part2/grader/grade.py submission_ht              # 16 images and the metric
python3 part2/grader/grade.py submission_ht --seed 2     # other images
```

`handout-timing/report.json` is the grader's output from the second command; the grader rewrites it.

To repeat the check with the handout's timing, copy the `part2` directory, set `runtime_cycles` to 1 for `add`, `icmp`
and `select` in the copy's `grader/platform/config.yml`, and run the copy's `grader/grade.py` in the same way. Nothing
else is changed.

## Points a grader could question

The grader accepts the build, but these choices rest on a reading of the rules, and a TA may read them differently:

- A new loop turn starts every cycle, but with the handout's timing a value needs ten cycles or more to pass through the
  operations of one turn. The area model, like the README's rule for registers, charges registers only for values that
  are kept across loop turns, not for values on their way through a turn. A real chip would need pipeline registers
  there, so its area would be larger than the model says.
- `kernel.c` holds tables of constants that describe the quantisation (a scale per hidden unit, shifts, offsets, and
  which FC1 positions and units are used). The rules allow "a few constants" of this kind; this is 952 bytes of them.
- `gemm.c` uses clang's `_ExtInt(8)` and `_ExtInt(16)` types, and `kernel.c` uses GCC attributes and builtins
  (`aligned`, `__builtin_prefetch`, `__builtin_assume_aligned`). None is on the forbidden list, but none is standard C.
- The function alignment in `kernel.c` was tuned for this exact binary, so any edit can change the times.

## How it was made

With heavy use of an AI coding assistant (Claude Code). The course requires AI use to be disclosed in the report.
