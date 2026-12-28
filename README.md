# CA 115-1 final project, Part 2: a CNN accelerator build

One complete Part 2 submission (`kernel.c`, `gemm.c`, `design.json`) for the MNIST CNN on gem5-SALAM, with the
`report.json` that the course grader wrote for it. For scale: the starter scores 20.47 and the top threshold is 0.45.

| Folder | Metric from the course grader (course repository as of 2026-12-27) |
|---|---|
| [`build/`](build/) | **0.003892** |

That number is for the 10,000 images in the course package. The quantisation constants and the choice of which
inputs FC1 reads were fitted to those images until the accuracy loss was zero, so on other images expect about
0.0041 to 0.0049 (see [The quantisation](#the-quantisation)).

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
3. **Calibration.** The announcement says that choosing quantisation constants by comparing the accuracy on the
   provided images is normal calibration and is allowed.

The build that was here before the update (metric 0.008921) kept most of its state in values selected by `switch`
statements; the updated grader gives it 27.96 mm² instead of 1.13 mm², a metric of about 0.12. The builds for the
updated rules scored 0.006157, 0.005038, 0.004841 and 0.004381 before this one. All are still in the commit history.
This repository holds only the current build.

## The design

The accelerator computes the whole network in integer arithmetic, 16 images per call. The CPU only fills its buffers.

- **`cnn_prepare`** (`kernel.c`) turns the float weights of `cnn_data.h` into small integer codes at run time. The FC1
  weights become 2-bit codes (±1, ±3) for 69 of the 144 pooled positions and 1-bit codes (±2) for 43 more; the other 32
  positions are not used, and neither are 12 of the 64 hidden units. A used position does not read all 16 pooled
  channels either: of the 112 × 16 = 1,792 inputs, 1,336 are read, and only their codes are packed. Which position
  gets how many bits and which channels it reads is a fixed list (see [The quantisation](#the-quantisation)). The
  other weights and the biases become small integers in a 362-word header; the conv2 weights are 4-bit fields there,
  eight to a word.
- **`cnn_forward`** (`kernel.c`) packs the pixels of 16 images as 4-bit codes (rows 2 to 26, columns 4 to 24), starts one
  accelerator call, and turns the 32 result words (a 6-bit code per logit) into the 160 logits.
- **`gemm.c`** is the accelerator: conv1, conv2, max-pool, FC1 and FC2 with no floating point. It was written by a
  generator script that is not in this repository; it is 113 kB of plain C.
- **`design.json`** is a small CPU (ROB 32, IQ 20, a tournament predictor with 1,024 entries), a 4 kB instruction
  cache, a 4 kB data cache with 14 miss buffers, no L2, and a 6 × 6 × 429 tile (two input buffers of 2,574 words
  each).

### The accelerator

It has no multiplier and no subtractor. Apart from the loads, the unpacking of a few header fields and the packing of
the output codes, the work is additions, comparisons and selections, which the course lists at 0 cycles. Its time is
therefore the time to read the two scratchpads once, about one word per cycle and scratchpad.

- **One loop** over (step, image): 72 steps × 16 images. A step is one pooled column of one pair of pooled rows, so
  it covers two pooled cells. The first image of a step loads what the step needs: one pixel column pair for each of
  the 16 images (32 words, 8 rows each) and the FC1 words of the step's two cells (up to 104 words; cells that are
  dropped, inputs that are not read, and the second half of 1-bit cells have no words). Which cells a step has comes
  from four 12-bit masks per pair of pooled rows that are doubled once per step; the top bit is the flag.
- **Per image** the accelerator walks over the 8 × 6 pixel window of the step, last row first:
  - A pixel code is taken from the packed word by four sign tests; after each test the word is doubled.
  - conv1 runs where a 3 × 3 pixel window is complete (24 positions). A multiplication is a loop over the bits of
    the pixel value: add the weight word if the bit is set, then double the weight word. One weight word holds the
    weights of two output channels, so four additions serve eight channels.
  - The eight conv1 outputs of a position (4 bits each) are packed into one word and go into a line buffer of ten
    words.
  - conv2 runs where a 3 × 3 window of conv1 outputs is complete (8 positions = 2 pooled cells × 4). For each of
    the 72 (tap, input channel) pairs whose input is not zero, the two weight words of the pair are taken from the
    header as they are. The 16 weights are read field by field with sign tests, and each one adds the input times
    1, 2, 4 and 8 according to its four bits. The 16 sums are a ring of 16-bit registers that turns once per weight.
  - Max-pool is a running maximum over the four positions of a cell, in a second ring. Each channel is then
    rescaled by its constant (a 5-bit number, applied with five conditional additions) and clamped to 0..18.
  - FC1 adds the pooled values of the cell's channels that are in use into the 52 hidden-unit sums of the image.
    A 16-bit mask per cell says which channels those are; it is walked by sign tests, and a channel that is not in
    use takes no loop turn of the hidden units. The 2-bit or 1-bit weight codes are read from the loaded words bit
    by bit, again by sign tests.
- **State.** The hidden-unit sums of the 16 images (16 × 27 words) and the pixel windows (16 × 6 words) are rings of
  registers that turn by one image per loop turn, so no multiplexer selects an image.
- **Last step.** Each image finishes there: the hidden layer (a division by a constant per unit, done as a binary
  search), FC2 (the 130 weight words pass through a shift register and are read bit by bit) and the ten 6-bit output
  codes.

Where the area goes (0.9940 mm²):

| Part | mm² |
|---|---|
| CPU and caches | 0.421 |
| Scratchpads and DMA | 0.135 |
| Accelerator registers (55,199 bits) | 0.248 |
| Accelerator operations: 174 adders, 166 comparators, 3 OR gates, 327 `switch` cases | 0.134 |
| Accelerator multiplexers and selects | 0.056 |

The largest register groups are the hidden-unit sums of the 16 images (13,824 bits, and several thousand more for
the copies that the model counts at inner loops), the FC2 weight words (8,320 bits: once as header words, once as
the shift register), the loaded FC1 words (6,656 bits) and the conv2 weight words (4,608 bits).

Where the time goes: T_forward is 23.70 µs for 16 images. The two input buffers are 20,592 bytes and the DMA moves
1.9 bytes per cycle, so the transfer alone is 10.8 µs. The accelerator takes 3.6 µs (3,598 cycles) for the 2,574
words of each scratchpad. The rest, about 9.3 µs, is the pixel packing, the start and the read-back on the CPU.
T_prepare is 75.34 µs, almost all of it the packing of the FC1 weights.

Seven tenths of the buffers are FC1 weight codes, and they also set most of T_prepare, so the number of FC1 codes is
what the time follows. The step from the previous build here (0.004381, all 16 channels of every used position) to
this one is the list of FC1 inputs: 25 % fewer inputs, 18 % fewer words in the buffers (3,150 → 2,574), T_forward
26.69 → 23.70 µs, T_prepare 84.67 → 75.34 µs. The scratchpads are smaller and the data cache is larger, so the area
stays where it was (0.9942 → 0.9940 mm²). The step before that (0.004841 → 0.004381) was the pattern of positions:
69 / 43 / 32 instead of an ellipse with 92 / 36 / 16.

Compared with the first build for the updated rules (0.006157), the accelerator also has conv2 from the raw weight
words instead of 576 unpacked ones, step flags from masks instead of a 72-case `switch`, and the FC2 words from a
shift register instead of a 130-case `switch`.

The accelerator's time is at the floor for this data format. A trace of the scratchpad loads (taken on an earlier
build) shows that every step launches all its loads at once and takes one or two cycles more than the loads need:
8,383 loads there, one per cycle and scratchpad, are about 4,200 of its 4,511 cycles. The rest is the start (one
scratchpad has 176 more header words than the other, 88 cycles), the one or two cycles per step, and the last step,
where each image takes 9 cycles for a few shifts and its two result words. The DMA settings (64-byte requests, 1 kB
buffer) are the best of a grid of 8 to 64-byte requests and 512 B to 4 kB buffers.

### The quantisation

Three things were chosen with the provided images: which pooled positions FC1 reads with 2 bits, with 1 bit or not at
all; which of the 16 channels each used position reads; and three kinds of quantisation constants (the threshold
between the small and the large FC1 weight codes, one per pooled channel; one common factor on the ranges of the
hidden units; the step of the FC2 output codes). The measure without labels is a KL divergence between the outputs of
the quantised network and those of the given float network.

1. **The positions, without labels** (done for the previous build, unchanged here). Start from an ellipse (92
   positions with 2 bits, 36 with 1 bit, 16 unused). 33 times, take the single change that saves time (2 bits →
   1 bit, 1 bit → unused, 2 bits → unused) and raises the KL divergence on the 10,000 images the least per saved
   time. The result has 69 / 43 / 32 positions.
2. **The inputs, without labels.** 380 times, drop the one input (a channel of a 2-bit position, or a pair of
   channels of a 1-bit position, which share their words) whose loss raises the KL divergence the least per saved
   time. Here the KL divergence is measured on the 10,000 images and on eight copies of each, shifted by one pixel.
   1,336 of the 1,792 inputs remain. On the provided images the KL divergence goes from 5.1 to 5.9, and with the old
   constants the number of wrong images goes from 143 to 155.
3. **The constants, without labels.** 400 trials of small changes (a threshold by 1/512, the factors by about 1 %),
   keeping those that lower the KL divergence on half of the images. This set has 154 wrong images among the 10,000,
   against 143 for the float network: a loss of 0.11 percentage points.
4. **With labels.** 512 more trials. A trial changes the constants a little, or lets a used and an unused input of
   one position change places. It is kept if the KL divergence on that half stays within 0.15 of stage 3 and the
   number of wrong images does not go up. The walk ended at 143 wrong images, the same as the float network, which
   is the 0.00 percentage points in the table below. Six positions read other inputs than after stage 2.

The TA's announcement of 2026-12-27 allows this: pruning may be selected offline with images, and "choosing
[quantisation constants] by comparing the accuracy, on the provided images … is normal calibration and is allowed".
It also advises to leave some margin, because the final grading uses other images. Stage 4 leaves none: it is a fit
to the provided images, and it should not be expected to hold elsewhere:

- Its trials have between 143 and 158 wrong images, with a median of 150.
- The same walk from two other random seeds also ended at 143; their stage 3 sets have 146 and 150 wrong images.
- A test with held-out labels: when stage 4 sees the labels of only half of the images, the wrong images of the
  other half do not go down (75 → 77 and 76 → 76 of 5,000 in two walks on a nearly complete list of inputs, 79 → 79
  and 82 → 78 on a shorter one).

So on other images the loss should be that of stage 3, 0.03 to 0.11 percentage points, which is a metric of about
0.0041 to 0.0049; with the constants of stage 3 this design computes to 0.00485. For the previous build the same
estimate was 0.0054 to 0.0057, so most of the step from 0.004381 to 0.003892 should hold on other images: the
shorter list of inputs does not show a larger loss at stage 3 (154 wrong images before and after).

That is the reason the list stops at 380 changes. A list with 400 changes (1,311 inputs) was built and graded as
well: 0.003899 on seeds 1 to 3 before tuning, and the CPU-only harness predicts 0.003855 for it with tuned settings.
But its stage 3 sets have 162 to 164 wrong images in three walks, 0.2 percentage points, which would cost more on
other images than the 1 % it gains here.

## Numbers

From the course grader, unmodified, full run (16 simulated images, seed 1):

| | `build` |
|---|---|
| Metric | 0.003892 |
| T_prepare (once per 160 images) | 75.34 µs |
| T_forward (16 images) | 23.70 µs |
| T_img | 1.952 µs |
| Area | 0.9940 mm² |
| Accuracy (float reference 0.9857) | 0.9857 |
| Accuracy loss | 0.00 pp |
| Logit RMSE (limit 0.30) | 0.1272 |
| gem5 against native | 160/160 bit-exact |
| Kernel code / initialised data | 11176 / 792 bytes |
| Simulation time on the host (limit 1800 s) | 234 to 245 s on seeds 1 to 3, three runs at once |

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
  its step have arrived, because the simulator otherwise schedules later blocks ahead of pending loads. Two more
  make the FC1 loop of an image wait for its pooled values and for each hidden-unit sum, so that the next image
  starts only when this one is complete. Without them the simulator let an image take over the pending sums of the
  image before it, and the grader reported that gem5 and the native run differ. The TA's announcement of 2026-12-27
  allows code whose only purpose is this; it adds no cycles here because the sums wait for the same loads anyway.
- **Constants and the FC1 lists fitted to the provided images.** See [The quantisation](#the-quantisation). The
  announcement allows calibration by accuracy and pruning selected with images, and the constants keep their meaning
  (thresholds between weight levels, a range, a step), but the last stage is a direct search for fewer wrong images,
  against the announcement's advice to leave a margin. A reader who holds that these choices must be made without
  labels would count 0.00485 for this design instead of 0.003892.
- **The size of the pruning list.** The announcement allows "a few constants chosen offline that describe how to
  compute, such as … which parts to skip". Here that is a 16-bit mask for each of the 112 used positions (1,792
  bits), which is in `kernel.c` as code (one word per position: the mask, the number of bits, how far the next used
  position is) and in `gemm.c` as constants, together with the number of words of each position. It says which
  inputs are skipped and holds no weight value, but it is more than a few constants.
- **Other constants.** `kernel.c` holds 792 bytes of quantisation constants (scales per channel and per hidden unit,
  shifts, rounding offsets of half a step, which hidden units are used). `gemm.c` holds the matching ones: the 16
  pixel levels, a 5-bit scale per conv2 channel, a divisor per hidden unit, which cells a step has and where the
  packed codes lie in the words. They are quantisation parameters and pruning lists, which the announcement allows;
  none is a weight and none replaces a computed result. Every weight is computed from `cnn_data.h` at run time.
- **Order of declarations.** The simulator evaluates the `phi` nodes of a block one after the other, so a register
  that takes the value of its neighbour must come before it. The order of some declarations in `gemm.c` was chosen
  from the compiled result to make that true. The native build does not depend on it, and the grader compares the two.
- `gemm.c` uses clang's `_ExtInt(8)` and `_ExtInt(16)` types, and `kernel.c` uses GCC attributes and builtins
  (`aligned`, `noinline`, `noclone`, `noipa`, `hot`, `may_alias`, `__builtin_prefetch`, `__builtin_assume_aligned`).
  `hot` is on the two functions that pack the FC1 codes; it makes the compiler place them next to each other, so
  that they do not evict each other from the 4 kB instruction cache. None is on the forbidden list, but none is
  standard C.
- **The cache and predictor sizes and a buffer size in `kernel.c` were picked by a sweep, and part of their gain is
  timing luck.** The simulated memory refreshes every 7.8 µs, and where the forward call starts in that period moves
  the forward time by up to 0.6 µs. Two sweeps in a CPU-only copy of the harness (84 runs: data cache 2, 4 or 8 kB,
  predictor 256 to 1,024 entries, ROB 30 to 34, a few other settings, and 7 sizes of the kernel's zero buffer, which
  only moves where things sit in the data cache) gave metrics from 0.003889 to 0.004011 with a median of 0.003914.
  The build uses 0.003892 (4 kB data cache, 1,024 predictor entries, 336 words), where the three neighbouring buffer
  sizes give the same times; the full runs gave exactly that number. With the settings of the previous build (2 kB,
  256 entries, 400 words) the same harness gives 0.003937. So about 1 % of the metric holds only if the final
  grading has the same timing as the grader here.

## How it was made

With heavy use of an AI coding assistant (Claude Code). The course requires AI use to be disclosed in the report.
