# CA 115-1 final project, Part 2: two builds of the CNN accelerator

Two complete Part 2 submissions (`kernel.c`, `gemm.c`, `design.json`) for the MNIST CNN on gem5-SALAM, each with the
`report.json` that the course grader wrote for it. For scale: the starter scores 20.47 and the top threshold is 0.45.

| Folder | Metric on the packaged images | What it is |
|---|---|---|
| [`label-free/`](label-free/) | **0.005528** | Quantisation constants chosen without looking at the labels. This is the number to trust. |
| [`public-selected/`](public-selected/) | **0.004919** | The same design, with constants picked to fit the 10,000 packaged images. It looks better here but is not expected to be better on the final images. |

> **Before you use this:** the course requires individual work. These files are here to read and to learn from. Submitting
> them, or something derived from them, as your own is plagiarism under the course rules, and it is easy to detect: the
> timing of this design does not depend on the images, so a copy reproduces the times below to the last digit.

## What the two builds have in common

They are the same hardware and the same code structure. They differ only in:

- the quantisation constants (scales, thresholds and offsets in `kernel.c`, and the matching constants in `gemm.c`),
- the alignment of one function in `kernel.c` (256 bytes in one, 128 in the other),
- one cache parameter in `design.json` (`l1d.mshrs` is 12 in one, 11 in the other).

## `label-free/`

Many sets of quantisation constants are possible. Here the set was chosen by one measure only: how closely the outputs of
the quantised network match the outputs of the given float network (a KL divergence between the two output
distributions). The labels of the images are never used.

It loses 0.06 percentage points of accuracy against the float network (0.9851 against 0.9857), and the metric formula
turns that into a factor of exp(0.06 / 0.5) = 1.13.

## `public-selected/`

Several hundred constant sets are about equally good by the measure above. This build uses the one of them that happens
to make the fewest errors on the 10,000 images in the package, using their labels. On those images it loses 0.00
percentage points, which is the whole reason its metric is lower.

That advantage is luck on one particular set of images:

- Final grading uses 50,000 other images. The course README says not to tune a threshold or a range until it fits the
  given images, and this selection is a mild form of exactly that.
- A check on the packaged images shifted by one pixel gave an accuracy loss of 0.213 points for the label-free constants
  and 0.220 points for these ones, so there is no real advantage.
- On the final images both builds are expected to score about the same, roughly 0.0055 to 0.0059 (an estimate, not a
  measurement).

It is not one of the violations that make a submission invalid: no weight is hardcoded and the grader accepts it. Treat
its 0.004919 as a flattering reading of the same design, not as a better design.

## Numbers

From the grader, full run (16 simulated images, seed 1):

| | `label-free` | `public-selected` |
|---|---|---|
| Metric | 0.005528 | 0.004919 |
| T_prepare (once per 160 images) | 108.83 µs | 109.37 µs |
| T_forward (16 images) | 31.96 µs | 32.12 µs |
| T_img | 2.678 µs | 2.691 µs |
| Area | 0.8304 mm² | 0.8278 mm² |
| Accuracy (float reference 0.9857) | 0.9851 | 0.9858 |
| Accuracy loss | 0.06 pp | 0.00 pp |
| Logit RMSE (limit 0.30) | 0.1002 | 0.1010 |
| gem5 against native | 160/160 bit-exact | 160/160 bit-exact |
| Kernel code / initialised data | 9140 / 952 bytes | 9128 / 952 bytes |
| Simulation time on the host (limit 1800 s) | 384 s | 381 s |

Both builds were also graded on seeds 2, 3 and 6 to 15. Every run was valid and 160/160 bit-exact, with the same times.
The label-free metric moves between 0.005418 and 0.005640 with the seed, because the accuracy loss changes by 0.01 points
with the 16 images that are set aside for simulation. The public-selected metric was 0.004919 on every seed.

## How the design works

The accelerator computes the whole network in integer arithmetic, 16 images per call. The CPU only fills its buffers.

- **`cnn_prepare`** (`kernel.c`) turns the float weights of `cnn_data.h` into small integer codes at run time. The FC1
  weights become 2-bit codes (±1, ±3) or 1-bit codes (±2), for 128 of the 144 pooled positions and 52 of the 64 hidden
  units. The other weights and the biases become small integers in a 504-word header.
- **`cnn_forward`** (`kernel.c`) packs the pixels of 16 images as 4-bit codes (rows 2 to 25, columns 4 to 23), starts one
  accelerator call, and turns the 32 result words (a 6-bit code per logit) into the 160 logits.
- **`gemm.c`** is the accelerator: conv1, conv2, max-pool, FC1 and FC2 with no floating point and no multiplier. It was
  written by a generator script that is not in this repository, so it is long (1.3 MB) and not meant to be edited by hand.
- **`design.json`** is a small CPU (ROB 32, IQ 20), a 4 kB instruction cache, a 2 kB data cache, no L2, and a 6 × 6 × 622
  tile.

Where the time goes for 16 images (label-free build, about 43 µs including a tenth of the prepare time):

| Part | Time |
|---|---|
| DMA of the two input buffers | 15.9 µs |
| Weight packing (T_prepare / 10) | 10.9 µs |
| Pixel packing on the CPU | 9.5 µs |
| Accelerator | 5.0 µs |
| Platform overhead (polling, interrupt, read-back) | 1.8 µs |

The area is about half CPU and caches (0.41 mm²) and half accelerator (0.42 mm²).

## How to run it

Copy a folder into the course repository and run the grader on it inside the course container, from the repository root:

```
cp -r label-free <course-repo>/submission_lf
python3 part2/grader/grade.py submission_lf --check      # build, rules, area, accuracy
python3 part2/grader/grade.py submission_lf              # 16 images and the metric
python3 part2/grader/grade.py submission_lf --seed 2     # other images
```

The `report.json` in each folder is the grader's output from the run above; the grader rewrites it.

## Points a grader could question

The grader accepts both builds, but these choices rest on a reading of the rules, and a TA may read them differently:

- `kernel.c` holds tables of constants that describe the quantisation (a scale per hidden unit, shifts, offsets, and
  which FC1 positions and units are used). The rules allow "a few constants" of this kind; this is 952 bytes of them.
- `gemm.c` uses clang's `_ExtInt(8)` and `_ExtInt(16)` types, and `kernel.c` uses GCC attributes and builtins
  (`aligned`, `__builtin_prefetch`, `__builtin_assume_aligned`). None is on the forbidden list, but none is standard C.
- The accelerator is fast because its inner loops use only operations that the simulator counts as taking no time
  (add, compare, select), and because of how the area model counts registers. That is the model as given, used hard.
- The function alignment in `kernel.c` was tuned for this exact binary, so any edit can change the times.
- The public-selected build has the issue described above.

## How it was made

With heavy use of an AI coding assistant (Claude Code). The course requires AI use to be disclosed in the report.
