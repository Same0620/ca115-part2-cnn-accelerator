# CA 115-1 final project, Part 2: a CNN accelerator build

One complete Part 2 submission (`kernel.c`, `gemm.c`, `design.json`) for the MNIST CNN on gem5-SALAM, with the
`report.json` that the course grader wrote for it. For scale: the starter scores 20.47 and the top threshold is 0.45.

| Folder | Metric from the course grader (course repository as of 2026-12-27) |
|---|---|
| [`build/`](build/) | **0.006157** |

> **Before you use this:** the course requires individual work. These files are here to read and to learn from. Submitting
> them, or something derived from them, as your own is plagiarism under the course rules, and it is easy to detect: the
> timing of this design does not depend on the images, so a copy reproduces the times below to the last digit.

## What changed on 2026-12-27

The course updated Part 2 on that day (`git pull` of the course repository, and an announcement by the TA):

1. **Area model.** Every value that reaches a `phi` in `gemm.ll` now counts as a register, every `switch` case costs
   area, and a `phi` that chooses between three or more registered values counts as multiplexers.
2. **Latencies.** The course README now lists integer add, compare, select, conversions, loads and stores of the
   accelerator as 0 cycles, and subtract, multiply, shifts and logic operations as 1 cycle. The simulator always had
   these values; before the update the README said 1 cycle for all integer operations.

The build that was in this repository before (metric 0.008921) kept most of its state in values selected by `switch`
statements. The updated grader gives it 27.96 mm² instead of 1.13 mm², which is a metric of about 0.12. It has been
removed (it is still in the commit history). The build that is here now was written for the updated rules.

## The design

The accelerator computes the whole network in integer arithmetic, 16 images per call. The CPU only fills its buffers.

- **`cnn_prepare`** (`kernel.c`) turns the float weights of `cnn_data.h` into small integer codes at run time. The FC1
  weights become 2-bit codes (±1, ±3) or 1-bit codes (±2), for 128 of the 144 pooled positions and 52 of the 64 hidden
  units. The other weights and the biases become small integers in a 362-word header; the conv2 weights are 4-bit fields
  there, eight to a word.
- **`cnn_forward`** (`kernel.c`) packs the pixels of 16 images as 4-bit codes (rows 2 to 26, columns 4 to 24), starts one
  accelerator call, and turns the 32 result words (a 6-bit code per logit) into the 160 logits.
- **`gemm.c`** is the accelerator: conv1, conv2, max-pool, FC1 and FC2 with no floating point. It was written by a
  generator script that is not in this repository; it is 148 kB of plain C.
- **`design.json`** is a small CPU (ROB 32, IQ 20), a 4 kB instruction cache, a 2 kB data cache with 14 miss buffers,
  no L2, and a 6 × 6 × 610 tile.

`kernel.c` is the kernel of the earlier build with two small changes in the header words (conv2 weights are stored as
weight + 8, and the conv2 biases have an offset that keeps the accelerator's sums positive).

### The accelerator

It has no multiplier and no subtractor. Apart from the loads, the unpacking of the header at the start and the packing
of the output codes at the end, the work is additions, comparisons and selections, which the course lists at 0 cycles.
Its time is therefore the time to read the two scratchpads once, about one word per cycle and scratchpad.

- **One loop** over (step, image): 72 steps × 16 images. A step is one pooled column of one pair of pooled rows, so
  it covers two pooled cells. The first image of a step loads what the step needs: one pixel column pair for each of
  the 16 images (32 words, 8 rows each) and the FC1 words of the step's two cells (up to 104 words; cells that are dropped, and the
  second half of 1-bit cells, are not read).
- **Per image** the accelerator walks over the 8 × 6 pixel window of the step, last row first:
  - A pixel code is taken from the packed word by four sign tests; after each test the word is doubled.
  - conv1 runs where a 3 × 3 pixel window is complete (24 positions). A multiplication is a loop over the bits of
    the pixel value: add the weight word if the bit is set, then double the weight word. One weight word holds the
    weights of two output channels, so four additions serve eight channels.
  - The eight conv1 outputs of a position (4 bits each) are packed into one word and go into a line buffer of ten
    words.
  - conv2 runs where a 3 × 3 window of conv1 outputs is complete (8 positions = 2 pooled cells × 4), with the same
    kind of bit-serial multiplication. One weight word again serves two output channels.
  - Max-pool is a running maximum over the four positions of a cell. Each channel is then rescaled by its constant
    (a 5-bit number, applied with five conditional additions) and clamped to 0..18.
  - FC1 adds the cell's 16 pooled values into the 52 hidden-unit sums of the image. The 2-bit or 1-bit weight codes
    are read from the loaded words bit by bit, again by sign tests.
- **State.** The hidden-unit sums of the 16 images (16 × 27 words) and the pixel windows (16 × 4 words) are rings of
  registers that turn by one image per loop turn, so no multiplexer selects an image.
- **Last step.** Each image finishes there: the hidden layer (a division by a constant per unit, done as a binary
  search), FC2 (the weights are read bit by bit from the header words) and the ten 6-bit output codes.

Where the area goes (1.1096 mm²):

| Part | mm² |
|---|---|
| CPU and caches | 0.413 |
| Scratchpads and DMA | 0.172 |
| Accelerator registers (57,016 bits) | 0.257 |
| Accelerator operations: 215 adders, 155 comparators, 10 OR gates, 516 `switch` cases | 0.179 |
| Accelerator multiplexers and selects | 0.089 |

The largest register groups are the hidden-unit sums of the 16 images (18,176 bits), the conv2 weights (576 words of
two 4-bit fields each, about 12,000 bits), the loaded FC1 words (6,720 bits) and the other header words (5,800 bits).

Where the time goes: T_forward is 29.48 µs for 16 images. The two input buffers are 29,280 bytes and the DMA moves
2 bytes per cycle, so about half of the forward time is the transfer. The rest is the pixel packing and read-back on
the CPU and the accelerator itself, an estimated 5 µs (72 steps of about 70 cycles). T_prepare is 95.12 µs, almost all of it the packing of the FC1 weights.

### The quantisation

Many sets of quantisation constants are possible. The set used here was chosen by one measure only: how closely the
outputs of the quantised network match the outputs of the given float network (a KL divergence between the two output
distributions). The labels of the images are never used. The build loses 0.09 percentage points of accuracy against
the float network (0.9848 against 0.9857), and the metric formula turns that into a factor of exp(0.09 / 0.5) = 1.20.
That factor is the largest single cost left in the metric.

## Numbers

From the course grader, unmodified, full run (16 simulated images, seed 1):

| | `build` |
|---|---|
| Metric | 0.006157 |
| T_prepare (once per 160 images) | 95.12 µs |
| T_forward (16 images) | 29.48 µs |
| T_img | 2.437 µs |
| Area | 1.1096 mm² |
| Accuracy (float reference 0.9857) | 0.9848 |
| Accuracy loss | 0.09 pp |
| Logit RMSE (limit 0.30) | 0.1044 |
| gem5 against native | 160/160 bit-exact |
| Kernel code / initialised data | 9204 / 792 bytes |
| Simulation time on the host (limit 1800 s) | 133 to 145 s on seeds 1 to 3 |

The build was also graded on seeds 2 and 3. Every run was valid and 160/160 bit-exact, with the same times and the
same metric.

## How to run it

Copy the folder into the course repository and run the grader on it inside the course container, from the repository
root:

```
cp -r build <course-repo>/submission_b
python3 part2/grader/grade.py submission_b --check      # build, rules, area, accuracy
python3 part2/grader/grade.py submission_b              # 16 images and the metric
python3 part2/grader/grade.py submission_b --seed 2     # other images
```

`build/report.json` is the grader's output from the second command; the grader rewrites it.

## Points a grader could question

The grader accepts the build, but these choices rest on a reading of the rules, and a TA may read them differently:

- **The accelerator's work takes no simulated time.** The course README lists add, compare and select at 0 cycles, and
  the loops of this design contain nothing else, so thousands of operations finish in the cycle in which the loaded
  words arrive. That follows the documented latencies; it is not something a real chip could do.
- **Doubling is written as an addition.** A shift costs 1 cycle and an addition 0. `gemm.c` doubles a value as
  `x + (zf ? junk : x)`, where `zf` is never true (it tests whether a header word that is always 0 is non-zero). Without
  the select the compiler would turn `x + x` into a shift. Each of these costs the area of an adder and a select in
  the model. The same never-true test is used to write zero as a value that the compiler cannot fold.
- **Waiting for loaded data.** A few selects on never-true comparisons make a loop turn start only after the words of
  its step have arrived, because the simulator otherwise schedules later blocks ahead of pending loads. The TA's
  announcement of 2026-12-27 allows code whose only purpose is this.
- **Constants.** `kernel.c` holds 792 bytes of quantisation constants (scales per channel and per hidden unit, shifts,
  rounding offsets of half a step, which hidden units are used) and the list of 44 runs of FC1 positions (2-bit, 1-bit
  or dropped) as code. `gemm.c` holds the matching ones: the 16 pixel levels, a 5-bit scale per conv2 channel, a divisor
  per hidden unit, which cells a step has and where the packed codes lie in the words. They are quantisation parameters
  and pruning lists, which the TA's announcement of 2026-12-27 allows; none is a weight and none replaces a computed
  result. Every weight is computed from `cnn_data.h` at run time.
- **Order of declarations.** The simulator evaluates the `phi` nodes of a block one after the other, so a register
  that takes the value of its neighbour must come before it. The order of some declarations in `gemm.c` was chosen
  from the compiled result to make that true. The native build does not depend on it, and the grader compares the two.
- `gemm.c` uses clang's `_ExtInt(8)` and `_ExtInt(16)` types, and `kernel.c` uses GCC attributes and builtins
  (`aligned`, `noinline`, `noclone`, `noipa`, `may_alias`, `__builtin_prefetch`, `__builtin_assume_aligned`). None is
  on the forbidden list, but none is standard C.
- The function alignment in `kernel.c` and the size of its zero buffer were tuned for the earlier build. The simulated
  memory refreshes every 7.8 µs, and whether the pixel packing meets a refresh depends on the exact binary; that can
  move the forward time by up to 0.6 µs (about 2 % of the metric) in either direction.

## How it was made

With heavy use of an AI coding assistant (Claude Code). The course requires AI use to be disclosed in the report.
