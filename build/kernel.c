/* kernel.c -- CPU side of the CNN. The accelerator does the whole network; the CPU only fills its buffers:
     cnn_prepare: FC1 weights as 2-bit or 1-bit codes, the other weights and biases as small integers (the "header")
     cnn_forward: pixels as 4-bit codes, one accelerator call for 16 images, 32 result words -> 160 logits
   Every weight is computed here from the arrays of cnn_data.h; the constants below only describe the quantisation
   (scales, shifts and offsets per channel / per unit, which cells and units are used) and the layout of the buffers. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "cnn_data.h"
#include "acc_api.h"

/* ---- accelerator buffers: uint32 words in the DMA region ----
     A = [ header words 0..92 | PA: 704 pixel words (bands 0, 2, 4, 6) | FA: 1771 FC1 words | 6 x 0 ]
     B = [ header words 93..361 | PB: 528 pixel words (bands 1, 3, 5) | FB: 1771 FC1 words | 6 x 0 ]
     C = 32 result words (2 per image) */
#define NW 2574
#define BUF_A ((uint32_t *)DMA_REGION_BASE)
#define BUF_B (BUF_A + 2576)                /* 64-byte aligned: the DMA reads whole 64-byte requests */
#define BUF_C (BUF_A + 2 * 2576)
#define NHA 93                         /* header words in A; the rest of the header is at the start of B */
#define PXA (BUF_A + 93)
#define PXB (BUF_B + 269)
#define F1A (BUF_A + 797)
#define F1B (BUF_B + 797)

static inline uint32_t fb(const float *p) { uint32_t u; memcpy(&u, __builtin_assume_aligned(p, 4), 4); return u; }
static inline uint32_t relu(int32_t x) { return (uint32_t)(x & ~(x >> 31)); }
static inline void stw(float *p, uint32_t v) { memcpy(__builtin_assume_aligned(p, 4), &v, 4); }
static inline uint32_t ldw(const float *p) { uint32_t v; memcpy(&v, __builtin_assume_aligned(p, 4), 4); return v; }
typedef uint64_t __attribute__((may_alias)) u64a;
/* LD2(p): the two words at p (8-byte aligned) with one 8-byte load; low half = p[0], high half = p[1] (little endian).
   The volatile makes the compiler keep it one access. */
#define LD2(p) (*(const volatile u64a *)(p))

/* ---- quantisation constants ---- */
#define PX_K 493                        /* pixel code = max(0, (bits >> 21) - PX_K): 15 thresholds 0.09375 .. 1.0 */
#define F1_T 0x3D280000u                 /* FC1, 2-bit cells: |w| >= T is a big weight (bit patterns of the floats). The threshold
                                           of pooled channel c (row c of a cell) is F1_T + (d[c] << 19): */
#define F1_DA 0x01036182u                /* d[0..7], 4 bits each (channel 0 in the low bits) */
#define F1_DB 0xDAB16D3Bu                /* d[8..15] */
static const float R1[8] = {            /* conv1: weight scale per output channel */
    32.0871353f, 39.3050537f, 24.1267052f, 30.2408791f,
    23.4502163f, 15.0798397f, 30.2300301f, 36.9266891f};
static const float RB1[8] = {           /* conv1: bias scale per output channel */
    2021.4895f, 2476.21826f, 1519.98242f, 1905.17542f,
    1477.36365f, 950.029907f, 1904.49194f, 2326.38159f};
static const uint8_t K1[8] = {8, 8, 7, 8, 7, 7, 8, 8};             /* conv1: output shift per channel */
#define KU1 8                           /* largest of them: all conv1 values are sent with this shift */
#define W1LO (-32)                        /* conv1 weight range */
#define W1HI 31
static const float RA[8] = {            /* conv2: weight scale per input channel */
    0.126639292f, 0.103383452f, 0.0842114985f, 0.134370834f,
    0.0866408199f, 0.134732604f, 0.134419054f, 0.11004214f};
static const float RO[16] = {           /* conv2: scale per output channel (weights and biases) */
    103.826637f, 138.435516f, 124.591965f, 138.435516f,
    155.739944f, 113.265419f, 166.12262f, 138.435516f,
    138.435516f, 95.8399734f, 191.679947f, 113.265419f,
    124.591965f, 124.591965f, 113.265419f, 138.435516f};
#define W2LO (-8)                        /* conv2 weight range */
#define W2HI 7
static const int16_t OFF2[16] = {5, 7, 6, 7, 8, 6, 9, 7, 7, 5, 10, 6, 6, 6, 6, 7};     /* conv2: rounding offset of the shift + bias trim */
static const float RB3P[52] = {       /* FC1: bias scale per unit, in the order of HB3 */
    281.413971f, 285.517944f, 351.998444f, 340.944977f,
    316.482697f, 311.609894f, 307.643219f, 284.120636f,
    325.697815f, 319.087006f, 378.750366f, 343.331116f,
    283.210754f, 288.488007f, 349.252625f, 263.372284f,
    286.554443f, 318.521362f, 332.225677f, 271.263763f,
    363.322662f, 269.762604f, 277.186249f, 283.475983f,
    319.31308f, 270.984009f, 326.691254f, 285.412506f,
    346.299957f, 302.49234f, 301.102692f, 293.279846f,
    361.658264f, 306.132172f, 309.745056f, 271.78653f,
    362.235199f, 327.260254f, 269.032654f, 299.246796f,
    325.490753f, 301.588837f, 306.40451f, 255.155273f,
    267.062714f, 337.981689f, 307.373535f, 288.747192f,
    279.91983f, 342.475006f, 297.462311f, 321.102905f};
static const int16_t OB3P[52] = {      /* FC1: rounding offset of the unit's divisor, in the order of HB3 */
    22, 22, 19, 25, 25, 28, 22, 24, 23, 22, 25, 19, 24,
    20, 17, 29, 20, 21, 17, 12, 24, 17, 20, 19, 16, 20,
    31, 22, 20, 36, 24, 15, 25, 15, 34, 19, 12, 27, 17,
    17, 32, 21, 23, 19, 24, 19, 20, 30, 21, 28, 27, 17};
static const uint8_t LIVE[52] = {       /* hidden units that are computed (the others are dropped) */
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 53, 54, 56, 57, 59, 61, 62};
static const uint8_t HB3[52] = {        /* the same units in the order of the FC1 bias words (high half, low half) */
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 15, 6, 17, 7, 18, 19, 29, 20, 30, 21, 31, 22, 32, 23, 33,
    24, 34, 25, 35, 28, 36, 37, 46, 39, 47, 40, 49, 41, 50, 42, 51, 43, 53, 44, 54, 45, 56, 57, 61, 59, 62};
static const float R4U[52] = {        /* FC2: weight scale per unit, in the order of LIVE */
    186.337494f, 128.657776f, 192.049606f, 170.450592f,
    171.979309f, 160.476089f, 201.98761f, 116.01989f,
    183.659103f, 178.27034f, 214.175598f, 201.340744f,
    164.337524f, 135.376923f, 165.243896f, 262.452759f,
    170.517868f, 121.966042f, 157.449753f, 176.28096f,
    123.165878f, 226.176437f, 137.657776f, 189.985214f,
    157.14621f, 109.835167f, 154.624924f, 159.757233f,
    175.917694f, 183.726959f, 283.66864f, 125.971603f,
    168.060242f, 261.636139f, 82.2512665f, 155.044464f,
    237.995056f, 178.918762f, 214.200851f, 155.091049f,
    116.789948f, 166.628342f, 196.649887f, 139.390045f,
    169.920746f, 182.160095f, 137.519608f, 247.643356f,
    183.074539f, 220.35553f, 194.873306f, 126.190857f};
#define OUT 0.000839086599f          /* one step of the integer logit */
#define RC2 1191.77209f               /* 1 / OUT */

/* ---- FC1 ---- */
/* FC1 words (buffer layout 4). FC1 reads only part of the inputs: per pooled cell a mask says which of its 16 channels
   (F1 rows) are in use; the others count as 0 and are neither read nor sent. Channels 0-7 of a cell go to FA, 8-15 to FB,
   each as one stream in the order of F1.
   The list of the cells is not a table in memory but code (f1_cell): a tree of comparisons on the number of the cell
   gives its word: bit 31: 0, bits 30-23: channels 0-7, bits 22-15: channels 8-15 (first channel at the top), bit 14:
   1 (the mark), bit 13: 1-bit cell, bits 12-9: unused cells before it, bits 8-1: the number of the next cell, bit 0: 1.
   The masks are built from single bytes, and the loops below keep everything in registers: every other access to
   memory - a table, the stack, the literal pool - would push a line of F1 that is still needed out of the small
   data cache.
   m: bit 31: 0, bits 30-23 = the inputs of the half that are left, then a mark bit, the other half (first half
   only) and the low 14 bits of the word of the cell. c = clz(m) is 1 + the number of unused inputs before the next
   used one: the row pointer goes on by c rows (it is one row before the first input that is left), and the bit that
   was found is shifted out. When that bit was the mark, the half is complete: only then the low 9 bits are all 0.
   The same walk runs a second time, 2 used rows ahead (pf, pm = the word of the cell as it is: all 16 inputs and
   the mark; the low 17 bits are all 0 when the mark was found): it only prefetches the 4 lines of its row, so that
   exactly the rows that are read are fetched, each once and one per row that is packed. After the last cell it goes
   on over rows that are not read. In 1-bit cells, whose rows take less time, it is one row more ahead.
   2-bit cells: one F1 row (64 floats = the weights of one input, 256 bytes) per iteration, 16 units -> one word,
   first unit in the top bits. X = 0xC0000000 - T: the top two bits of bits + X are (weight > 0, |w| >= T), the code
   that the accelerator reads. T depends on the channel c: X = 0xC0000000 - F1_T - (d[c] << 19); ka holds 14 - d of the
   8 channels of the half (4 bits each), rotated so that the value of the row is at the bits 22-19.
   Two codes a, b that follow each other in a word are joined first: P2 = b in the top two bits, a in the low two.
   The word is collected in v by rotation: v = rol(v, 4) | P2. After 8 pairs v holds the 16 codes rotated right by
   two bits (the last code at the top); a rotation by two puts them in place.
   The last 4 units of 4 inputs share one word (the "ring"), which comes BEFORE the words of its four inputs: unit e
   of the high half of input q is code number 2 q + e from the top, of the low half 8 + 2 q + e. z holds the ring
   rotated: its two pairs of a row enter after rotations by 20 and by 16 bits. The low two bits of xb (the pointer of
   the other stream, which is not used meanwhile) count the inputs of the group.
   1-bit cells (1 = negative weight): the slots of a half are numbered input * 26 + a (a = pair of units); 16 slots
   make a word: bit 31-k = high unit of the pair, bit 15-k = low unit (k = slot % 16). hs and ls collect the sign
   bits of the high and of the low units as two streams (newest bit at bit 0); n = slots that wait for the next
   word. ls holds only the bits that wait. The last word of a half is filled with zeros.
   The sign bits of a group of slots are gathered without a shift of the stream: SB is the top byte of a weight,
   sign-extended, so SB >> (31 - p) has the bits p .. 0 set for a negative weight and is 0 otherwise. The XOR of
   these values over the group holds at bit i the parity of the signs at the positions >= i, and g ^ (g >> 1) is the
   sign of every position. */
#define P2(a, b) (((((uint32_t)(b)) + X) & 0xC0000000u) | ((((uint32_t)(a)) + X) >> 30))
#define SB(k) ((uint32_t)(int32_t)b[4 * (k) + 3])

/* The cells that FC1 uses, in the order in which F1 is read (a cell is the F1 rows cell*16 .. cell*16+15). oz is 0.
   "hot": this function and the next one are placed side by side, so that they do not share lines of the
   instruction cache (together they are about as large as that cache). The function is not inlined (it has three
   callers) and uses few registers, so that its callers keep their values in registers across the call. */
static __attribute__((noinline, noclone, hot, aligned(64))) uint32_t f1_cell(const uint32_t j, const uint32_t oz) {
    uint32_t w;
    if (j < 56) {
        if (j < 29) {
            if (j < 15) {
                if (j < 7) {
                    if (j < 4) {
                        if (j < 2) {
                            if (j < 1) {
                                w = (((oz + 0xF0000000u) ^ 0x009C0000u) | 0x00004000u);       /* cell 3, 1 bit */
                            } else {
                                w = ((oz + 0xA0000000u) ^ 0x004C0000u);       /* cell 4, 2 bit */
                            }
                        } else {
                            if (j < 3) {
                                w = (((oz + 0xFC000000u) ^ 0x00CF0000u) | 0x00004000u);       /* cell 5, 1 bit */
                            } else {
                                w = (((oz + 0xE4000000u) ^ 0x000D0000u) | 0x00000400u);       /* cell 7, 2 bit, 1 unused cell before it */
                            }
                        }
                    } else {
                        if (j < 6) {
                            if (j < 5) {
                                w = ((oz + 0x00CC0000u) ^ 0x00004400u);       /* cell 9, 1 bit, 1 unused cell before it */
                            } else {
                                w = (((oz + 0xCC000000u) ^ 0x00C30000u) | 0x00005000u);       /* cell 14, 1 bit, 4 unused cells before it */
                            }
                        } else {
                            w = (((oz + 0xFC000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 15, 1 bit */
                        }
                    }
                } else {
                    if (j < 12) {
                        if (j < 10) {
                            if (j < 9) {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cells 16..17, 1 bit */
                            } else {
                                w = ((oz + 0xF6000000u) ^ 0x00DF0000u);       /* cell 18, 2 bit */
                            }
                        } else {
                            if (j < 11) {
                                w = ((oz + 0xF6000000u) ^ 0x00560000u);       /* cell 19, 2 bit */
                            } else {
                                w = ((oz + 0xA4000000u) ^ 0x00420000u);       /* cell 20, 2 bit */
                            }
                        }
                    } else {
                        if (j < 14) {
                            if (j < 13) {
                                w = (((oz + 0xFF000000u) ^ 0x00F30000u) | 0x00004000u);       /* cell 21, 1 bit */
                            } else {
                                w = ((oz + 0xC4000000u) ^ 0x00080000u);       /* cell 22, 2 bit */
                            }
                        } else {
                            w = (((oz + 0xCC000000u) ^ 0x00CC0000u) | 0x00004800u);       /* cell 25, 1 bit, 2 unused cells before it */
                        }
                    }
                }
            } else {
                if (j < 22) {
                    if (j < 19) {
                        if (j < 17) {
                            if (j < 16) {
                                w = ((oz + 0x85000000u) ^ 0x00550000u);       /* cell 26, 2 bit */
                            } else {
                                w = ((oz + 0xAC000000u) ^ 0x005F0000u);       /* cell 27, 2 bit */
                            }
                        } else {
                            if (j < 18) {
                                w = ((oz + 0xA6000000u) ^ 0x00DF0000u);       /* cell 28, 2 bit */
                            } else {
                                w = ((oz + 0xFD000000u) ^ 0x00DF0000u);       /* cell 29, 2 bit */
                            }
                        }
                    } else {
                        if (j < 21) {
                            if (j < 20) {
                                w = ((oz + 0xF6000000u) ^ 0x00FF0000u);       /* cell 30, 2 bit */
                            } else {
                                w = ((oz + 0xF7000000u) ^ 0x007F0000u);       /* cell 31, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xF5000000u) ^ 0x007F0000u);       /* cell 32, 2 bit */
                        }
                    }
                } else {
                    if (j < 26) {
                        if (j < 24) {
                            if (j < 23) {
                                w = ((oz + 0xE5000000u) ^ 0x00CC0000u);       /* cell 33, 2 bit */
                            } else {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 34, 1 bit */
                            }
                        } else {
                            if (j < 25) {
                                w = ((oz + 0x00C00000u) ^ 0x00004400u);       /* cell 36, 1 bit, 1 unused cell before it */
                            } else {
                                w = (((oz + 0xFC000000u) ^ 0x00CF0000u) | 0x00004000u);       /* cell 37, 1 bit */
                            }
                        }
                    } else {
                        if (j < 28) {
                            if (j < 27) {
                                w = ((oz + 0xA7000000u) ^ 0x00D30000u);       /* cell 38, 2 bit */
                            } else {
                                w = ((oz + 0xF7000000u) ^ 0x00D70000u);       /* cell 39, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xF7000000u) ^ 0x00CF0000u);       /* cell 40, 2 bit */
                        }
                    }
                }
            }
        } else {
            if (j < 43) {
                if (j < 36) {
                    if (j < 33) {
                        if (j < 31) {
                            if (j < 30) {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 41, 1 bit */
                            } else {
                                w = ((oz + 0xFF000000u) ^ 0x00DF0000u);       /* cell 42, 2 bit */
                            }
                        } else {
                            if (j < 32) {
                                w = ((oz + 0xEF000000u) ^ 0x007F0000u);       /* cell 43, 2 bit */
                            } else {
                                w = ((oz + 0xF7000000u) ^ 0x007D0000u);       /* cell 44, 2 bit */
                            }
                        }
                    } else {
                        if (j < 35) {
                            if (j < 34) {
                                w = ((oz + 0xF5000000u) ^ 0x004D0000u);       /* cell 45, 2 bit */
                            } else {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 46, 1 bit */
                            }
                        } else {
                            w = (((oz + 0xCF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 47, 1 bit */
                        }
                    }
                } else {
                    if (j < 40) {
                        if (j < 38) {
                            if (j < 37) {
                                w = (((oz + 0xFC000000u) ^ 0x00FF0000u) | 0x00004400u);       /* cell 49, 1 bit, 1 unused cell before it */
                            } else {
                                w = ((oz + 0xB6000000u) ^ 0x005F0000u);       /* cell 50, 2 bit */
                            }
                        } else {
                            if (j < 39) {
                                w = ((oz + 0xFF000000u) ^ 0x00DF0000u);       /* cell 51, 2 bit */
                            } else {
                                w = ((oz + 0xFF000000u) ^ 0x00FF0000u);       /* cell 52, 2 bit */
                            }
                        }
                    } else {
                        if (j < 42) {
                            if (j < 41) {
                                w = ((oz + 0xEF000000u) ^ 0x00FD0000u);       /* cell 53, 2 bit */
                            } else {
                                w = ((oz + 0xFF000000u) ^ 0x00DE0000u);       /* cell 54, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xF7000000u) ^ 0x00FF0000u);       /* cell 55, 2 bit */
                        }
                    }
                }
            } else {
                if (j < 50) {
                    if (j < 47) {
                        if (j < 45) {
                            if (j < 44) {
                                w = ((oz + 0xF7000000u) ^ 0x00DF0000u);       /* cell 56, 2 bit */
                            } else {
                                w = ((oz + 0xE7000000u) ^ 0x00DF0000u);       /* cell 57, 2 bit */
                            }
                        } else {
                            if (j < 46) {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 58, 1 bit */
                            } else {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004C00u);       /* cell 62, 1 bit, 3 unused cells before it */
                            }
                        }
                    } else {
                        if (j < 49) {
                            if (j < 48) {
                                w = ((oz + 0x9F000000u) ^ 0x00DF0000u);       /* cell 63, 2 bit */
                            } else {
                                w = ((oz + 0xF7000000u) ^ 0x00FF0000u);       /* cell 64, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xF7000000u) ^ 0x00DE0000u);       /* cell 65, 2 bit */
                        }
                    }
                } else {
                    if (j < 53) {
                        if (j < 52) {
                            if (j < 51) {
                                w = ((oz + 0xEF000000u) ^ 0x00FF0000u);       /* cell 66, 2 bit */
                            } else {
                                w = ((oz + 0xF7000000u) ^ 0x00DF0000u);       /* cell 67, 2 bit */
                            }
                        } else {
                            w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 68, 1 bit */
                        }
                    } else {
                        if (j < 55) {
                            if (j < 54) {
                                w = ((oz + 0xF7000000u) ^ 0x00CA0000u);       /* cell 69, 2 bit */
                            } else {
                                w = ((oz + 0x65000000u) ^ 0x00450000u);       /* cell 70, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xD5000000u) ^ 0x004F0000u);       /* cell 71, 2 bit */
                        }
                    }
                }
            }
        }
    } else {
        if (j < 85) {
            if (j < 71) {
                if (j < 64) {
                    if (j < 61) {
                        if (j < 58) {
                            if (j < 57) {
                                w = (((oz + 0xFB000000u) ^ 0x00840000u) | 0x00000400u);       /* cell 73, 2 bit, 1 unused cell before it */
                            } else {
                                w = ((oz + 0xF3000000u) ^ 0x008F0000u);       /* cell 74, 2 bit */
                            }
                        } else {
                            if (j < 60) {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cells 75..76, 1 bit */
                            } else {
                                w = ((oz + 0xFE000000u) ^ 0x00DF0000u);       /* cell 77, 2 bit */
                            }
                        }
                    } else {
                        if (j < 63) {
                            if (j < 62) {
                                w = ((oz + 0xF6000000u) ^ 0x00EF0000u);       /* cell 78, 2 bit */
                            } else {
                                w = ((oz + 0xEF000000u) ^ 0x00FF0000u);       /* cell 79, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xE7000000u) ^ 0x00DF0000u);       /* cell 80, 2 bit */
                        }
                    }
                } else {
                    if (j < 68) {
                        if (j < 66) {
                            if (j < 65) {
                                w = ((oz + 0xF6000000u) ^ 0x005A0000u);       /* cell 81, 2 bit */
                            } else {
                                w = ((oz + 0xC6000000u) ^ 0x00420000u);       /* cell 82, 2 bit */
                            }
                        } else {
                            if (j < 67) {
                                w = (((oz + 0x3C000000u) ^ 0x005F0000u) | 0x00004400u);       /* cell 84, 1 bit, 1 unused cell before it */
                            } else {
                                w = (((oz + 0xF3000000u) ^ 0x003F0000u) | 0x00004000u);       /* cell 85, 1 bit */
                            }
                        }
                    } else {
                        if (j < 70) {
                            if (j < 69) {
                                w = ((oz + 0xE4000000u) ^ 0x00530000u);       /* cell 86, 2 bit */
                            } else {
                                w = ((oz + 0xDF000000u) ^ 0x00D70000u);       /* cell 87, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xFF000000u) ^ 0x00FF0000u);       /* cell 88, 2 bit */
                        }
                    }
                }
            } else {
                if (j < 78) {
                    if (j < 75) {
                        if (j < 73) {
                            if (j < 72) {
                                w = ((oz + 0xFE000000u) ^ 0x00DF0000u);       /* cell 89, 2 bit */
                            } else {
                                w = ((oz + 0xE7000000u) ^ 0x00DE0000u);       /* cell 90, 2 bit */
                            }
                        } else {
                            if (j < 74) {
                                w = ((oz + 0xCF000000u) ^ 0x00DC0000u);       /* cell 91, 2 bit */
                            } else {
                                w = ((oz + 0xE7000000u) ^ 0x005B0000u);       /* cell 92, 2 bit */
                            }
                        }
                    } else {
                        if (j < 77) {
                            if (j < 76) {
                                w = ((oz + 0xA4000000u) ^ 0x004D0000u);       /* cell 93, 2 bit */
                            } else {
                                w = (((oz + 0x0F000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 94, 1 bit */
                            }
                        } else {
                            w = (((oz + 0xCC000000u) ^ 0x003F0000u) | 0x00004000u);       /* cell 95, 1 bit */
                        }
                    }
                } else {
                    if (j < 82) {
                        if (j < 80) {
                            if (j < 79) {
                                w = (((oz + 0xFF000000u) ^ 0x00FF0000u) | 0x00004400u);       /* cell 97, 1 bit, 1 unused cell before it */
                            } else {
                                w = (((oz + 0xCF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 98, 1 bit */
                            }
                        } else {
                            if (j < 81) {
                                w = ((oz + 0xE7000000u) ^ 0x00D70000u);       /* cell 99, 2 bit */
                            } else {
                                w = ((oz + 0xB7000000u) ^ 0x00DF0000u);       /* cell 100, 2 bit */
                            }
                        }
                    } else {
                        if (j < 84) {
                            if (j < 83) {
                                w = ((oz + 0xFF000000u) ^ 0x00CF0000u);       /* cell 101, 2 bit */
                            } else {
                                w = ((oz + 0xE7000000u) ^ 0x00D70000u);       /* cell 102, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xD7000000u) ^ 0x007F0000u);       /* cell 103, 2 bit */
                        }
                    }
                }
            }
        } else {
            if (j < 99) {
                if (j < 92) {
                    if (j < 89) {
                        if (j < 87) {
                            if (j < 86) {
                                w = ((oz + 0xC7000000u) ^ 0x00DF0000u);       /* cell 104, 2 bit */
                            } else {
                                w = (((oz + 0xFF000000u) ^ 0x00CF0000u) | 0x00004000u);       /* cell 105, 1 bit */
                            }
                        } else {
                            if (j < 88) {
                                w = (((oz + 0xCF000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 106, 1 bit */
                            } else {
                                w = (((oz + 0xF0000000u) ^ 0x00CF0000u) | 0x00004800u);       /* cell 109, 1 bit, 2 unused cells before it */
                            }
                        }
                    } else {
                        if (j < 91) {
                            if (j < 90) {
                                w = (((oz + 0xCC000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 110, 1 bit */
                            } else {
                                w = ((oz + 0xF5000000u) ^ 0x007D0000u);       /* cell 111, 2 bit */
                            }
                        } else {
                            w = ((oz + 0xCF000000u) ^ 0x00D60000u);       /* cell 112, 2 bit */
                        }
                    }
                } else {
                    if (j < 96) {
                        if (j < 94) {
                            if (j < 93) {
                                w = ((oz + 0x67000000u) ^ 0x007F0000u);       /* cell 113, 2 bit */
                            } else {
                                w = ((oz + 0xEF000000u) ^ 0x009F0000u);       /* cell 114, 2 bit */
                            }
                        } else {
                            if (j < 95) {
                                w = ((oz + 0xC7000000u) ^ 0x00550000u);       /* cell 115, 2 bit */
                            } else {
                                w = ((oz + 0xD6000000u) ^ 0x00490000u);       /* cell 116, 2 bit */
                            }
                        }
                    } else {
                        if (j < 98) {
                            if (j < 97) {
                                w = (((oz + 0xFC000000u) ^ 0x006F0000u) | 0x00004000u);       /* cell 117, 1 bit */
                            } else {
                                w = (((oz + 0xCC000000u) ^ 0x003F0000u) | 0x00004000u);       /* cell 118, 1 bit */
                            }
                        } else {
                            w = (((oz + 0xFC000000u) ^ 0x00CF0000u) | 0x00004C00u);       /* cell 122, 1 bit, 3 unused cells before it */
                        }
                    }
                }
            } else {
                if (j < 106) {
                    if (j < 103) {
                        if (j < 101) {
                            if (j < 100) {
                                w = ((oz + 0xED000000u) ^ 0x001E0000u);       /* cell 123, 2 bit */
                            } else {
                                w = (((oz + 0xFC000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 124, 1 bit */
                            }
                        } else {
                            if (j < 102) {
                                w = ((oz + 0xF5000000u) ^ 0x005F0000u);       /* cell 125, 2 bit */
                            } else {
                                w = ((oz + 0xF6000000u) ^ 0x005D0000u);       /* cell 126, 2 bit */
                            }
                        }
                    } else {
                        if (j < 105) {
                            if (j < 104) {
                                w = (((oz + 0xFF000000u) ^ 0x00FC0000u) | 0x00004000u);       /* cell 127, 1 bit */
                            } else {
                                w = (((oz + 0xFC000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cell 128, 1 bit */
                            }
                        } else {
                            w = (((oz + 0xCC000000u) ^ 0x00CC0000u) | 0x00004000u);       /* cell 129, 1 bit */
                        }
                    }
                } else {
                    if (j < 110) {
                        if (j < 108) {
                            if (j < 107) {
                                w = (((oz + 0xCC000000u) ^ 0x000F0000u) | 0x00004000u);       /* cell 130, 1 bit */
                            } else {
                                w = (((oz + 0x3F000000u) ^ 0x000F0000u) | 0x00004C00u);       /* cell 134, 1 bit, 3 unused cells before it */
                            }
                        } else {
                            w = (((oz + 0xFC000000u) ^ 0x00FF0000u) | 0x00004000u);       /* cells 135..136, 1 bit */
                        }
                    } else {
                        if (j < 112) {
                            if (j < 111) {
                                w = ((oz + 0x25000000u) ^ 0x005F0000u);       /* cell 137, 2 bit */
                            } else {
                                w = (((oz + 0x3C000000u) ^ 0x00FF0000u) | 0x00004800u);       /* cell 140, 1 bit, 2 unused cells before it */
                            }
                        } else {
                            w = ((oz + 0xFF000000u) ^ 0x00FF0000u);       /* past the last cell: only the prefetch comes here */
                        }
                    }
                }
            }
        }
    }
    return (w >> 1) + 2 * j + 0x4003u;                            /* the mark, the number of the next cell, the 1 at the bottom */
}

#define F1_OZ (0u - ((uint32_t)(uintptr_t)s & 3u))               /* 0 (a float is at a multiple of 4), not known to the compiler */
/* the prefetch goes on to its next row */
#define F1_PF \
    for (;;) { \
        const uint32_t c = (uint32_t)__builtin_clz(pm); \
        pf += c << 8; pm = (pm << c) & 0x7FFFFFFFu; \
        if ((pm << 15) != 0) break;                               /* an input */ \
        pm = f1_cell((pm >> 18) & 255u, F1_OZ);                   /* the mark: on to the next cell */ \
        pf += (pm & 0x1E00u) << 3; pf -= 256;                     /* one row before it */ \
    }
static __attribute__((noipa, noinline, noclone, hot)) void f1_w(const float *s, uint32_t *xa, uint32_t *xb) {
    const char *pf = (const char *)s - 256;
    uint32_t pm = 0x40000000u, m, j = 0;                          /* as if it came to the mark of a cell before the first one */
    uint32_t k = 2;                                                /* rows that the prefetch goes ahead now */
    do {
        m = f1_cell(j, F1_OZ);
        s += (m & 0x1E00u) << 1; s -= 64;                         /* one row before the cell */
        m = m + 0x003FC000u - ((m >> 1) & 0x003FC000u);           /* m of the first half: the inputs 8..15 one bit lower, the mark above them */
        if ((m & 0x2000u) != 0 && ((uintptr_t)pf & 1) == 0) {     /* a 1-bit cell: its rows take less time, the prefetch goes one row more ahead */
            k += 1; pf += 1;                                      /* bit 0 of pf: it is one row more ahead */
        }
        for (; k != 0; k--) {
            F1_PF
            __builtin_prefetch(pf); __builtin_prefetch(pf + 64); __builtin_prefetch(pf + 128); __builtin_prefetch(pf + 192);
        }
        if ((m & 0x2000u) == 0) {                                 /* a 2-bit cell */
            uint32_t z, ka;
            if (((uintptr_t)pf & 1) != 0) {                       /* the prefetch is one row more ahead than here: it stays for one row */
                pf -= 257; pm = (pm >> 1) | 0x40000000u;          /* (its next step finds the same row again) */
            }
            { const uint32_t oz = F1_OZ; ka = ((((oz + 0xB6000000u) ^ 0x00760000u) | 0x0000F500u) + 0x000000C6u); }       /* 14 - d of the channels 0..7 (F1_DA) */
            for (;;) {
                z = 0;
                xa++;                                             /* the ring word of the first four inputs */
                for (;;) {
                    const uint32_t c = (uint32_t)__builtin_clz(m);    /* 1 + the inputs that FC1 does not use, before the next one that it uses */
                    const uint32_t r = (4 * c) & 31;
                    s += c << 6;
                    ka = (ka >> r) | (ka << ((0u - r) & 31));
                    m = (m << c) & 0x7FFFFFFFu;
                    if ((m << 23) == 0) break;                    /* that was the mark behind the 8 inputs: the half is complete */
                    F1_PF
                    const uint32_t X = (ka & 0x00780000u) + 0x82680000u;      /* 0xC0000000 - F1_T - (d << 19), with 14 - d in ka */
                    uint32_t v, p, u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u15, u17, u18, u19, u20, u21, u22, u23, u24, u25, u28, u29, u30, u31, u32, u33, u34, u35, u36, u37, u39, u40, u41, u42, u43, u44, u45, u46, u47, u49, u50, u51, u53, u54, u56, u57, u59, u61, u62;
                    __builtin_prefetch(pf + 0);
                    u0 = fb(s + 0);
                    u1 = fb(s + 1);
                    v = P2(u0, u1);
                    u2 = fb(s + 2);
                    u3 = fb(s + 3);
                    p = P2(u2, u3); v = p | ((v << 4) | (v >> 28));
                    u4 = fb(s + 4);
                    u5 = fb(s + 5);
                    p = P2(u4, u5); v = p | ((v << 4) | (v >> 28));
                    u6 = fb(s + 6);
                    u7 = fb(s + 7);
                    p = P2(u6, u7); v = p | ((v << 4) | (v >> 28));
                    u8 = fb(s + 8);
                    u9 = fb(s + 9);
                    p = P2(u8, u9); v = p | ((v << 4) | (v >> 28));
                    u10 = fb(s + 10);
                    u11 = fb(s + 11);
                    p = P2(u10, u11); v = p | ((v << 4) | (v >> 28));
                    __builtin_prefetch(pf + 64);
                    u12 = fb(s + 12);
                    u15 = fb(s + 15);
                    p = P2(u12, u15); v = p | ((v << 4) | (v >> 28));
                    u17 = fb(s + 17);
                    u18 = fb(s + 18);
                    p = P2(u17, u18); v = p | ((v << 4) | (v >> 28));
                    xa[0] = (v << 2) | (v >> 30);
                    u19 = fb(s + 19);
                    u20 = fb(s + 20);
                    v = P2(u19, u20);
                    u21 = fb(s + 21);
                    u22 = fb(s + 22);
                    p = P2(u21, u22); v = p | ((v << 4) | (v >> 28));
                    u23 = fb(s + 23);
                    u24 = fb(s + 24);
                    p = P2(u23, u24); v = p | ((v << 4) | (v >> 28));
                    u25 = fb(s + 25);
                    u28 = fb(s + 28);
                    p = P2(u25, u28); v = p | ((v << 4) | (v >> 28));
                    u29 = fb(s + 29);
                    u30 = fb(s + 30);
                    p = P2(u29, u30); v = p | ((v << 4) | (v >> 28));
                    __builtin_prefetch(pf + 128);
                    u31 = fb(s + 31);
                    u32 = fb(s + 32);
                    p = P2(u31, u32); v = p | ((v << 4) | (v >> 28));
                    u33 = fb(s + 33);
                    u34 = fb(s + 34);
                    p = P2(u33, u34); v = p | ((v << 4) | (v >> 28));
                    u35 = fb(s + 35);
                    u36 = fb(s + 36);
                    p = P2(u35, u36); v = p | ((v << 4) | (v >> 28));
                    xa[1] = (v << 2) | (v >> 30);
                    u37 = fb(s + 37);
                    u39 = fb(s + 39);
                    v = P2(u37, u39);
                    u40 = fb(s + 40);
                    u41 = fb(s + 41);
                    p = P2(u40, u41); v = p | ((v << 4) | (v >> 28));
                    u42 = fb(s + 42);
                    u43 = fb(s + 43);
                    p = P2(u42, u43); v = p | ((v << 4) | (v >> 28));
                    u44 = fb(s + 44);
                    u45 = fb(s + 45);
                    p = P2(u44, u45); v = p | ((v << 4) | (v >> 28));
                    __builtin_prefetch(pf + 192);
                    u46 = fb(s + 46);
                    u47 = fb(s + 47);
                    p = P2(u46, u47); v = p | ((v << 4) | (v >> 28));
                    u49 = fb(s + 49);
                    u50 = fb(s + 50);
                    p = P2(u49, u50); v = p | ((v << 4) | (v >> 28));
                    u51 = fb(s + 51);
                    u53 = fb(s + 53);
                    p = P2(u51, u53); v = p | ((v << 4) | (v >> 28));
                    u54 = fb(s + 54);
                    u56 = fb(s + 56);
                    p = P2(u54, u56); v = p | ((v << 4) | (v >> 28));
                    xa[2] = (v << 2) | (v >> 30);
                    u57 = fb(s + 57);
                    u59 = fb(s + 59);
                    p = P2(u57, u59); z = p | ((z << 20) | (z >> 12));
                    u61 = fb(s + 61);
                    u62 = fb(s + 62);
                    p = P2(u61, u62); z = p | ((z << 16) | (z >> 16));
                    xa += 3;
                    xb = (uint32_t *)((uintptr_t)xb + 1);
                    if (((uintptr_t)xb & 3) == 0) {               /* 4 inputs: their ring word is complete */
                        xa[-13] = (z << 2) | (z >> 30); z = 0;
                        xa++;                                     /* the ring word of the next four */
                        xb--;
                    }
                }
                {
                    const uint32_t g = (uint32_t)(uintptr_t)xb & 3u;      /* inputs of the last group */
                    if (g != 0) {
                        const uint32_t r = 14 + 4 * g;
                        xa[-1 - 3 * (int32_t)g] = (z >> r) | (z << (32 - r));
                        xb = (uint32_t *)((uintptr_t)xb - g);
                    } else {
                        xa--;                                     /* no group was begun */
                    }
                }
                { uint32_t *o = xa; xa = xb; xb = o; }             /* the other half of the cell goes to the other scratchpad */
                if (xa < xb) break;                               /* back at FA: the cell is complete */
                s -= 64;                                          /* one row before the input 8 */
                m = ((m >> 23) << 23) | 0x00400000u | ((m << 9) >> 18);   /* the inputs 8..15, the mark, the low bits of the word */
                { const uint32_t oz = F1_OZ; ka = ((((oz + 0xD9000000u) ^ 0x008A0000u) | 0x00001E00u) + 0x000000C0u); }   /* 14 - d of the channels 8..15 (F1_DB) */
            }
        } else {                                                  /* a 1-bit cell */
            for (;;) {
                uint32_t hs = 0, ls = 0;
                for (;;) {
                    const uint32_t c = (uint32_t)__builtin_clz(m);
                    s += c << 6;
                    m = (m << c) & 0x7FFFFFFFu;
                    if ((m << 23) == 0) break;
                    F1_PF
                    const signed char *b = (const signed char *)s;
                    uint32_t g, h, t, u;
                    uint32_t n = ((uint32_t)(uintptr_t)pf >> 2) & 15u;        /* the slots that wait: kept in the bits 5-2 of pf */
                    __builtin_prefetch(pf + 0);
                    g = SB(0) >> 16;
                    g ^= SB(1) >> 17;
                    g ^= SB(2) >> 18;
                    g ^= SB(3) >> 19;
                    g ^= SB(4) >> 20;
                    g ^= SB(5) >> 21;
                    g ^= SB(6) >> 22;
                    g ^= SB(7) >> 23;
                    h = SB(8) >> 16;
                    h ^= SB(9) >> 17;
                    h ^= SB(10) >> 18;
                    h ^= SB(11) >> 19;
                    h ^= SB(12) >> 20;
                    h ^= SB(15) >> 21;
                    h ^= SB(17) >> 22;
                    h ^= SB(18) >> 23;
                    __builtin_prefetch(pf + 64);
                    g ^= SB(19) >> 24;
                    g ^= SB(20) >> 25;
                    g ^= SB(21) >> 26;
                    g ^= SB(22) >> 27;
                    g ^= SB(23) >> 28;
                    g ^= SB(24) >> 29;
                    g ^= SB(25) >> 30;
                    g ^= SB(28) >> 31;
                    h ^= SB(29) >> 24;
                    h ^= SB(30) >> 25;
                    h ^= SB(31) >> 26;
                    h ^= SB(32) >> 27;
                    h ^= SB(33) >> 28;
                    h ^= SB(34) >> 29;
                    h ^= SB(35) >> 30;
                    h ^= SB(36) >> 31;
                    hs = (hs << 16) | (g ^ (g >> 1)); ls = (ls << 16) | (h ^ (h >> 1));
                    t = hs >> n; u = ls >> n; *xa++ = (t << 16) | u; ls ^= u << n;                   /* 16 slots since the start of the row: one word is complete */
                    __builtin_prefetch(pf + 128);
                    g = SB(37) >> 22;
                    g ^= SB(39) >> 23;
                    g ^= SB(40) >> 24;
                    g ^= SB(41) >> 25;
                    g ^= SB(42) >> 26;
                    g ^= SB(43) >> 27;
                    g ^= SB(44) >> 28;
                    g ^= SB(45) >> 29;
                    h = SB(46) >> 22;
                    h ^= SB(47) >> 23;
                    h ^= SB(49) >> 24;
                    h ^= SB(50) >> 25;
                    h ^= SB(51) >> 26;
                    __builtin_prefetch(pf + 192);
                    h ^= SB(53) >> 27;
                    h ^= SB(54) >> 28;
                    h ^= SB(56) >> 29;
                    h ^= SB(61) >> 30;
                    h ^= SB(62) >> 31;
                    g ^= SB(57) >> 30;
                    g ^= SB(59) >> 31;
                    hs = (hs << 10) | (g ^ (g >> 1)); ls = (ls << 10) | (h ^ (h >> 1));
                    n += 10; pf += 40;                                            /* 10 more slots */
                    if (n >= 16) { n -= 16; pf -= 64; t = hs >> n; u = ls >> n; *xa++ = (t << 16) | u; ls ^= u << n; }
                }
                {
                    const uint32_t n = ((uint32_t)(uintptr_t)pf >> 2) & 15u;
                    if (n != 0) { *xa++ = (hs << (32 - n)) | (ls << (16 - n)); pf -= n << 2; }      /* the slots that wait: the last word of the half */
                }
                { uint32_t *o = xa; xa = xb; xb = o; }
                if (xa < xb) break;
                s -= 64;
                m = ((m >> 23) << 23) | 0x00400000u | ((m << 9) >> 18);
            }
        }
        j = (m >> 10) & 255u;                                     /* the number of the next cell */
    } while (j < 112);
}

static void f1(void) {
    f1_w(F1 + 1024 * 3, F1A, F1B);
    for (int i = 1763; i < 1777; i++) F1A[i] = 0;                /* padding up to NW */
    for (int i = 1771; i < 1777; i++) F1B[i] = 0;
}

/* rnd(x) = floor(x + 0.5f), the sum rounded to float first. (double)t + 2^20 is exact, so the cast is an exact floor. */
static inline int32_t rnd(float x) { const float t = x + 0.5f; return (int32_t)((double)t + 1048576.0) - 1048576; }
static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline float ff(const float *p) { float v; memcpy(&v, p, 4); return v; }   /* a load that the compiler keeps in
                                                                                       order with the stores around it */
static inline uint32_t q1(float x) { return (uint32_t)clampi(rnd(x), W1LO, W1HI); }       /* a conv1 weight */
static inline uint32_t q2(float x) { return (uint32_t)clampi(rnd(x), W2LO, W2HI); }       /* a conv2 weight */

/* ---- header words 215..358: conv2 weights as 4-bit fields. Row r = tap * 8 + input channel (one cache line of W2), 2 words
        per row; word m holds the outputs 8m .. 8m+7 (output 8m in the low bits), each weight in two's complement (the accelerator sign-extends the field).
        The scale of W2[r][o] is RA[c] * RO[o] (one float multiply); RO[] has 8 different values, so there are 8 products
        per row (p0 ..). The loop body is straight-line code without table accesses. ---- */
/* qz(x, c, R) = clamp(floor(x + 0.5) - lo, 0, R) with c = 0.5 - lo: the sum is exact in double; the conversion
   truncates, which is the floor for sums >= 0, and a negative sum gives a value <= 0 that the clamp turns into 0.
   (floor(x + 0.5) here is the exact sum; it differs from rnd(), which rounds the sum to float first, only for the
   single float just below 0.5.) */
/* qf: the same with the sum rounded to float (it gives the same integer unless x + c lies within one float step
   below an integer) */
static inline uint32_t qf(float x, float c, int32_t R) { int32_t v = (int32_t)(x + c); if (v < 0) v = 0; return (uint32_t)(v > R ? R : v); }
static inline uint32_t qz(float x, double c, int32_t R) { int32_t v = (int32_t)((double)x + c); if (v < 0) v = 0; return (uint32_t)(v > R ? R : v); }
#define W2B(o, p) qf(ff(w + (o)) * (p), 0.5f - W2LO, W2HI - W2LO)             /* weight - W2LO = weight + 8: 0..15 */
static __attribute__((noinline)) void hdr_w2(void) {
    const float *w = W2, *ra = RA;
    uint32_t *d = BUF_B + 122;
    do {                                                    /* input channel c: rows c, c + 8, .., c + 64 */
        const float a = *ra++;
        const float p0 = a * 103.826637f, p1 = a * 138.435516f, p2 = a * 124.591965f, p3 = a * 155.739944f, p4 = a * 113.265419f, p5 = a * 166.12262f, p6 = a * 95.8399734f, p7 = a * 191.679947f;
        int t = 9;
        do {
            __builtin_prefetch(t > 3 ? w + 384 : w - 752);         /* the row that is 3 rows ahead: same channel,
                                                                           or the first rows of the next channel */
            d[0] = ((W2B(0, p0)) | (W2B(1, p1) << 4) | (W2B(2, p2) << 8) | (W2B(3, p1) << 12) | (W2B(4, p3) << 16) | (W2B(5, p4) << 20) | (W2B(6, p5) << 24) | (W2B(7, p1) << 28));
            d[1] = ((W2B(8, p1)) | (W2B(9, p6) << 4) | (W2B(10, p7) << 8) | (W2B(11, p4) << 12) | (W2B(12, p2) << 16) | (W2B(13, p2) << 20) | (W2B(14, p4) << 24) | (W2B(15, p1) << 28));
            d += 16;
            w += 128;
        } while (--t != 0);
        d -= 142;
        w -= 1136;
    } while (ra != RA + 8);
    BUF_B[266] = 0;
    BUF_B[267] = 0;
    BUF_B[268] = 0;
}

/* biases: rounding offset of the output shift added, scaled like the weights, plus the bias of the unsigned field */
static inline uint32_t qb1(int c) { return (uint32_t)((rnd(B1[c] * RB1[c]) + (1 << (K1[c] - 1))) * (1 << (KU1 - K1[c])) + 16384); }
static inline uint32_t qb2(int o) { return (uint32_t)((rnd(B2[o] * RO[o]) + OFF2[o]) + 16384); }   /* + 16384: the field stays positive */

/* ---- header words 0..48: conv1 weights W1[tap][c] as pairs of channels (1..36), conv1 and conv2 biases ---- */
#define W1Q(c) (q1(w[c] * R1[c]) << (KU1 - K1[c]))
static __attribute__((noinline)) void hdr_c1(void) {
    uint32_t *d = BUF_A;
    const float *w = W1;
    __builtin_prefetch(W1); __builtin_prefetch(W1 + 16); __builtin_prefetch(B1); __builtin_prefetch(B2);
    *d++ = 0;
    for (int t = 0; t < 9; t++) {
        __builtin_prefetch(w + 32);
        d[0] = (W1Q(1) << 16) + W1Q(0); d[1] = (W1Q(3) << 16) + W1Q(2);
        d[2] = (W1Q(5) << 16) + W1Q(4); d[3] = (W1Q(7) << 16) + W1Q(6);
        d += 4; w += 8;
    }
    __builtin_prefetch(C1); __builtin_prefetch(C1 + 16); __builtin_prefetch(C1 + 32); __builtin_prefetch(C1 + 48);
    for (int c = 0; c < 8; c += 2) *d++ = (qb1(c + 1) << 16) + qb1(c);                           /* 37..40 */
    for (int o = 0; o < 16; o += 2) *d++ = (qb2(o + 1) << 16) + (qb2(o) & 0xFFFFu);                          /* 41..48 */
}

/* ---- header words 49..74: FC1 biases of the live units, two per word in the order of HB3 ---- */
static inline uint32_t qb3(int a) { return (uint32_t)(rnd(C1[HB3[a]] * RB3P[a]) + OB3P[a]) & 0xFFFFu; }
static __attribute__((noinline)) void hdr_b3(void) {
    uint32_t *d = BUF_A + 49;
    __builtin_prefetch(F2); __builtin_prefetch(F2 + 16); __builtin_prefetch(F2 + 32);
    for (int a = 0; a < 52; a += 2) *d++ = (qb3(a) << 16) | qb3(a + 1);
}

/* ---- header words 75..214: FC2 weights of the live units, one byte each; then the 10 output biases ----
   Two units = 20 weights = 5 words of straight-line code. A byte is clamp(rnd(F2 * scale), -127, 127) in two's
   complement: with u = that value + 127 (0..254) it is (u + 1) ^ 0x80, done for the four bytes of a word at once. */
#define F2U(p, n, r) qf(ff((p) + (n)) * (r), 127.5f, 254)
#define F2W(a, b, c, e) ((((a) | ((b) << 8) | ((c) << 16) | ((e) << 24)) + 0x01010101u) ^ 0x80808080u)
static __attribute__((noinline)) void hdr_f2w(int u, int ue, uint32_t *d) {
    do {
        const float *p = F2 + 10 * LIVE[u], *q = F2 + 10 * LIVE[u + 1];
        const float r = R4U[u], s = R4U[u + 1];
        __builtin_prefetch(p + 48); __builtin_prefetch(p + 64);
        d[0] = F2W(F2U(p, 0, r), F2U(p, 1, r), F2U(p, 2, r), F2U(p, 3, r));
        d[1] = F2W(F2U(p, 4, r), F2U(p, 5, r), F2U(p, 6, r), F2U(p, 7, r));
        d[2] = F2W(F2U(p, 8, r), F2U(p, 9, r), F2U(q, 0, s), F2U(q, 1, s));
        d[3] = F2W(F2U(q, 2, s), F2U(q, 3, s), F2U(q, 4, s), F2U(q, 5, s));
        d[4] = F2W(F2U(q, 6, s), F2U(q, 7, s), F2U(q, 8, s), F2U(q, 9, s));
        d += 5; u += 2;
    } while (u < ue);
}
static __attribute__((noinline)) void hdr_f2(void) {
    uint32_t *d = BUF_B + 112;
    uint32_t t[5];                          /* the pair of units whose words lie in A and in B */
    hdr_f2w(0, 6, BUF_A + 75);
    hdr_f2w(6, 8, t);
    BUF_A[90] = t[0]; BUF_A[91] = t[1]; BUF_A[92] = t[2]; BUF_B[0] = t[3]; BUF_B[1] = t[4];
    hdr_f2w(8, 52, BUF_B + 2);
    __builtin_prefetch(W2 + 0); __builtin_prefetch(W2 + 128); __builtin_prefetch(W2 + 256); __builtin_prefetch(RA);
    for (int n = 0; n < 10; n++) {
        *d++ = (uint32_t)(rnd(C2[n] * RC2) + 32768);
        if (d == BUF_A + NHA) d = BUF_B;
    }
}

static void hdr(void) { hdr_c1(); hdr_b3(); hdr_f2(); }

/* ---- pixel words: band b = rows 4b .. 4b+3 (b = 0..6), column pair cp = 2..12 (columns 2cp, 2cp+1):
        one word of 8 nibbles, nibble 2*row + col. Only rows 2..26 and columns 4..24 are read. Word slot
        (k*16 + image)*11 + cp-2 of PA (even bands) or PB (odd bands), k = b/2.
        c points 56 floats into the band (the middle of its 4 rows), so every pixel pair of the band is within
        the reach of an 8-byte load. PXT is the code of a pixel or a negative number: only codes >= 0 are
        inserted, each at its own position of the word (the first one after relu() starts the word).
        One prefetch per 64 bytes, 14 lines ahead. ---- */
#define PXT(u) ((int32_t)((uint32_t)(u) >> 21) - K)
#define ST2(p, lo, hi) (*(volatile u64a *)(p) = ((uint64_t)(hi) << 32) | (lo))
static __attribute__((noinline, noclone, aligned(64))) void px_w(const float *s, uint32_t *x, uint32_t *y, int nb, int32_t K) {
    const float *c = s + 56;
    const char *q = (const char *)s + 1088;          /* next line to prefetch: 14 lines ahead */
    do {
        uint32_t w; int32_t t; uint64_t v; int n;
        /* band 0: rows 2 and 3 */
        __builtin_prefetch(q + 0);
        v = LD2(c + (4));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (32));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[0] = w;
        v = LD2(c + (6));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (34));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[1] = w;
        v = LD2(c + (8));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (36));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[2] = w;
        __builtin_prefetch(q + 64);
        v = LD2(c + (10));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (38));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[3] = w;
        v = LD2(c + (12));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (40));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[4] = w;
        __builtin_prefetch(q + 128);
        v = LD2(c + (14));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (42));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[5] = w;
        v = LD2(c + (16));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (44));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[6] = w;
        v = LD2(c + (18));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (46));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[7] = w;
        __builtin_prefetch(q + 192);
        v = LD2(c + (20));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (48));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[8] = w;
        v = LD2(c + (22));
        w = relu(PXT((uint32_t)v)) << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        v = LD2(c + (50));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
        x[9] = w;
        w = relu(PXT(fb(c + (24)))) << 16;
        t = PXT(fb(c + (52))); if (t >= 0) w |= (uint32_t)t << 24;
        x[10] = w;
        { uint32_t *z = x + 176; x = y; y = z; }
        c += 112;
        q += 256;
        n = 5;
        do {                                    /* bands 1 .. 5 */
            __builtin_prefetch(q + 0);
            v = LD2(c + (-52));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-24));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (4));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (32));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[0] = w;
            v = LD2(c + (-50));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-22));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (6));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (34));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[1] = w;
            __builtin_prefetch(q + 64);
            v = LD2(c + (-48));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-20));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (8));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (36));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[2] = w;
            __builtin_prefetch(q + 128);
            v = LD2(c + (-46));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-18));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (10));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (38));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[3] = w;
            v = LD2(c + (-44));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-16));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (12));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (40));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[4] = w;
            __builtin_prefetch(q + 192);
            v = LD2(c + (-42));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-14));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (14));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (42));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[5] = w;
            __builtin_prefetch(q + 256);
            v = LD2(c + (-40));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-12));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (16));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (44));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[6] = w;
            v = LD2(c + (-38));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-10));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (18));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (46));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[7] = w;
            __builtin_prefetch(q + 320);
            v = LD2(c + (-36));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-8));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (20));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (48));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[8] = w;
            if (n == 2) q += 256;            /* the rows 27, 0 and 1 are not read: skip their 4 lines */
            __builtin_prefetch(q + 384);
            v = LD2(c + (-34));
            w = relu(PXT((uint32_t)v));
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
            v = LD2(c + (-6));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
            v = LD2(c + (22));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
            v = LD2(c + (50));
            t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 24;
            t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 28;
            x[9] = w;
            w = relu(PXT(fb(c + (-32))));
            t = PXT(fb(c + (-4))); if (t >= 0) w |= (uint32_t)t << 8;
            t = PXT(fb(c + (24))); if (t >= 0) w |= (uint32_t)t << 16;
            t = PXT(fb(c + (52))); if (t >= 0) w |= (uint32_t)t << 24;
            x[10] = w;
            { uint32_t *z = x + 176; x = y; y = z; }
            c += 112;
            q += 448;
        } while (--n);
        /* band 6: rows 24 .. 26 */
        __builtin_prefetch(q + 0);
        v = LD2(c + (-52));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-24));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (4));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[0] = w;
        v = LD2(c + (-50));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-22));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (6));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[1] = w;
        __builtin_prefetch(q + 64);
        v = LD2(c + (-48));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-20));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (8));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[2] = w;
        v = LD2(c + (-46));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-18));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (10));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[3] = w;
        __builtin_prefetch(q + 128);
        v = LD2(c + (-44));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-16));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (12));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[4] = w;
        v = LD2(c + (-42));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-14));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (14));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[5] = w;
        __builtin_prefetch(q + 192);
        v = LD2(c + (-40));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-12));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (16));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[6] = w;
        v = LD2(c + (-38));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-10));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (18));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[7] = w;
        __builtin_prefetch(q + 256);
        v = LD2(c + (-36));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-8));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (20));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[8] = w;
        __builtin_prefetch(q + 320);
        v = LD2(c + (-34));
        w = relu(PXT((uint32_t)v));
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 4;
        v = LD2(c + (-6));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 12;
        v = LD2(c + (22));
        t = PXT((uint32_t)v); if (t >= 0) w |= (uint32_t)t << 16;
        t = PXT((uint32_t)(v >> 32)); if (t >= 0) w |= (uint32_t)t << 20;
        x[9] = w;
        w = relu(PXT(fb(c + (-32))));
        t = PXT(fb(c + (-4))); if (t >= 0) w |= (uint32_t)t << 8;
        t = PXT(fb(c + (24))); if (t >= 0) w |= (uint32_t)t << 16;
        x[10] = w;
        q += 384;
        x -= 517; y -= 517;
        c += 112;
    } while (--nb);
}

static void px(const float *imgs, int nb) {
    for (int k = 192; k < 1088; k += 64) __builtin_prefetch((const char *)imgs + k);
    if (nb > 0) px_w(imgs, PXA, PXB, nb, PX_K);
}

/* ---- result words: 6-bit code per logit, 5 codes per word, 2 words per image; logit = ((code << 10) + 512 - 32768) * OUT.
   nb <= 16 images. All (uncached) loads first, 8 in flight; the raw words wait in the
   last fifth of the logits (no other memory is touched), then they are converted in place. ---- */
static __attribute__((noinline, aligned(1024))) void rb(const uint32_t *q, float *lg, int nb) {
    float *r = lg + 8 * nb;             /* 2 nb words; word i is read before logit 5 i + 4 = 8 nb + i is written */
    const int n = 2 * nb;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t y0 = LD2(q + i), y1 = LD2(q + i + 2), y2 = LD2(q + i + 4), y3 = LD2(q + i + 6);
        __builtin_prefetch((const char *)lg + 20 * i); __builtin_prefetch((const char *)lg + 20 * i + 64);
        __builtin_prefetch((const char *)lg + 20 * i + 128);
        stw(r + i + 0, (uint32_t)y0); stw(r + i + 1, (uint32_t)(y0 >> 32)); stw(r + i + 2, (uint32_t)y1); stw(r + i + 3, (uint32_t)(y1 >> 32)); stw(r + i + 4, (uint32_t)y2); stw(r + i + 5, (uint32_t)(y2 >> 32)); stw(r + i + 6, (uint32_t)y3); stw(r + i + 7, (uint32_t)(y3 >> 32));
    }
    for (; i < n; i++) stw(r + i, q[i]);
    __builtin_prefetch((const char *)lg + 40 * nb - 4);
    for (i = 0; i < n; i++) {
        const uint32_t v = ldw(r + i);
        lg[0] = (float)((int32_t)((v >> 0) & 63) * 1024 + 512 - 32768) * OUT;
        lg[1] = (float)((int32_t)((v >> 6) & 63) * 1024 + 512 - 32768) * OUT;
        lg[2] = (float)((int32_t)((v >> 12) & 63) * 1024 + 512 - 32768) * OUT;
        lg[3] = (float)((int32_t)((v >> 18) & 63) * 1024 + 512 - 32768) * OUT;
        lg[4] = (float)((int32_t)((v >> 24) & 63) * 1024 + 512 - 32768) * OUT;
        lg += 5;
    }
}

static uint32_t ZWB[336] __attribute__((aligned(64)));      /* words that are not in the C buffer (all 0); its size
   and the part that is used place it, and the stack behind it, in the data cache */
#define ZW (ZWB + 0)

__attribute__((aligned(256))) void cnn_prepare(void) {
    f1();
    hdr();
    hdr_w2();
    px_w(F1, PXA, PXB, 1, PX_K);        /* a dry run on other data: the packer's code is then in the instruction cache */
    acc_set_args((const float *)BUF_A, (const float *)BUF_B, (float *)BUF_C);
}

void cnn_forward(const float *imgs, float *logits, int nb) {
    for (int i0 = 0; i0 < nb; i0 += 16) {
        const int n = nb - i0 < 16 ? nb - i0 : 16;
        px(imgs + i0 * 784, n);
        acc_start();
        rb(ZW, logits + i0 * 10, n);                      /* while the accelerator works: a dry run of the read-back on other
                                                           words, so that its code and the logits are in the caches */
        acc_wait();
        rb(BUF_C, logits + i0 * 10, n);
    }
}
