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
     A = [ header words 0..92 | PA: 704 pixel words (bands 0, 2, 4, 6) | FA: 2860 FC1 words | 3 x 0 ]
     B = [ header words 93..361 | PB: 528 pixel words (bands 1, 3, 5) | FB: 2860 FC1 words | 3 x 0 ]
     C = 32 result words (2 per image) */
#define NW 3660
#define BUF_A ((uint32_t *)DMA_REGION_BASE)
#define BUF_B (BUF_A + 3664)                /* 64-byte aligned: the DMA reads whole 64-byte requests */
#define BUF_C (BUF_A + 2 * 3664)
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
#define F1_T 0x3D200000u                 /* FC1, 2-bit cells: |w| >= T is a big weight (bit patterns of the floats). The threshold
                                           of pooled channel c (row c of a cell) is F1_T + (d[c] << 20): */
#define F1_DA 0x11135161u                /* d[0..7], 4 bits each (channel 0 in the low bits) */
#define F1_DB 0x73604726u                /* d[8..15] */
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
    324.91748f, 325.910828f, 380.159912f, 398.957001f,
    341.888245f, 357.49472f, 353.279755f, 314.077057f,
    364.613556f, 379.677795f, 400.685242f, 366.491028f,
    337.014618f, 361.631287f, 382.9664f, 344.299774f,
    357.364929f, 354.837189f, 412.109161f, 356.061493f,
    358.845306f, 339.732758f, 373.78302f, 334.782806f,
    378.157074f, 324.485077f, 367.928253f, 351.780609f,
    346.894196f, 337.943512f, 364.951965f, 374.722717f,
    413.07486f, 362.089172f, 358.890289f, 355.954559f,
    336.421875f, 387.408173f, 352.572571f, 395.341309f,
    382.725525f, 380.308929f, 358.371338f, 319.019104f,
    362.855438f, 329.101471f, 360.040314f, 364.353821f,
    334.440643f, 369.214569f, 350.394623f, 351.602905f};
static const int16_t OB3P[52] = {      /* FC1: rounding offset of the unit's divisor, in the order of HB3 */
    26, 26, 21, 30, 28, 33, 25, 27, 27, 27, 28, 21, 29,
    26, 19, 39, 26, 24, 22, 17, 24, 22, 28, 23, 20, 25,
    35, 27, 20, 41, 29, 20, 30, 18, 41, 25, 12, 33, 23,
    24, 39, 27, 27, 25, 34, 19, 24, 39, 26, 31, 33, 19};
static const uint8_t LIVE[52] = {       /* hidden units that are computed (the others are dropped) */
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 53, 54, 56, 57, 59, 61, 62};
static const uint8_t HB3[52] = {        /* the same units in the order of the FC1 bias words (high half, low half) */
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 15, 6, 17, 7, 18, 19, 29, 20, 30, 21, 31, 22, 32, 23, 33,
    24, 34, 25, 35, 28, 36, 37, 46, 39, 47, 40, 49, 41, 50, 42, 51, 43, 53, 44, 54, 45, 56, 57, 61, 59, 62};
static const float R4U[52] = {        /* FC2: weight scale per unit, in the order of LIVE */
    183.12677f, 124.031502f, 187.171509f, 162.069199f,
    166.268509f, 156.9039f, 193.209427f, 114.328094f,
    179.123917f, 171.653549f, 207.263748f, 196.596375f,
    159.67157f, 131.720734f, 161.430786f, 254.335449f,
    163.358017f, 119.864189f, 153.298492f, 168.196716f,
    121.719643f, 216.642807f, 132.689285f, 181.495285f,
    155.03009f, 107.202019f, 148.704498f, 157.610001f,
    172.991333f, 175.525345f, 275.72937f, 122.835213f,
    163.069046f, 256.508148f, 80.0895844f, 149.657471f,
    231.965164f, 172.297302f, 210.389633f, 149.671509f,
    111.618454f, 160.851334f, 191.260025f, 136.306976f,
    162.358566f, 175.955307f, 133.040482f, 240.336838f,
    177.912247f, 214.667557f, 188.521942f, 124.526329f};
#define OUT 0.000890740019f          /* one step of the integer logit */
#define RC2 1122.66199f               /* 1 / OUT */

/* ---- FC1 ---- */
#define F1_SKIP2 ((F1B - F1A) - 26)         /* from the end of the FA words of a 2-bit cell to its FB words */
#define F1_SKIP1 ((F1B - F1A) - 13)         /* the same for a 1-bit cell */

/* FC1 words. A run = cells that are consecutive in F1 and in the output and have the same number of bits per weight.
   The runs are not a table in memory but code: nl holds in its low 16 bits the floats of the run that are left and
   above them the number of the next run; after a run a tree of comparisons on that number moves s and x to the
   next run (most runs start where the last one ended) and enters the loop of its kind. Both loops are in this one
   function and keep everything in registers; the constants of the 2-bit loop are built from single bytes (oz is 0,
   in a form that the compiler cannot fold), because every other access to memory - a table, the stack, the
   literal pool - would push a line of F1 that is still needed out of the small data cache.
   1-bit cells (1 = positive weight): the slots of a cell are numbered row * 26 + a (a = pair of units);
   16 slots make a word: bit 31-k = high unit of the pair, bit 15-k = low unit (k = slot % 16). hs and ls collect the
   sign bits of the high and of the low units as two streams (newest bit at bit 0); n = slots that wait for the
   next word. A row has 26 slots: after the first 16 one word is always complete, after the rest sometimes another.
   ls holds only the bits that wait (a word takes its bits out), so the low half of a word needs no mask; of hs
   the word takes the low 16 bits of the shifted stream.
   The first 13 words of a cell go to FA, the others to FB.
   The sign bits of a group of slots are gathered without a shift of the stream: SB is the top byte of a weight,
   sign-extended, so SB >> (31 - p) has the bits p .. 0 set for a negative weight and is 0 otherwise (the 7 other
   bits of the byte are shifted out, p <= 15). The XOR of these values over the group holds at bit i the parity of
   the signs at the positions >= i, and g ^ (g >> 1) is the sign of every position.
   2-bit cells: one F1 row (64 floats = the weights of one input, 256 bytes) per iteration, 16 units -> one word,
   first unit in the top bits.
   X = 0xC0000000 - T: the top two bits of bits + X are (sign clear, |w| >= T); the XOR with M turns them into the
   code 0..3 = (weight + 3) / 2 of the weights -3, -1, +1, +3.
   T depends on the row c of the cell: X = X0 - (d[c] << 20); ka holds d of the next 8 rows (4 bits each, rotated by
   4 bits per row), kb those of the other half of the cell.
   Two codes a, b that follow each other in a word are joined first: P2 = b in the top two bits, a in the low two.
   The word is collected in v by rotation: v = rol(v, 4) | P2. After 8 pairs v holds the 16 codes rotated right by
   two bits (the last code at the top), and FIX2 rotates them into place together with the XOR.
   The last 4 units of 4 rows share one word (the "ring"): unit e of the high half of row c is code number
   2 c + e from the top, of the low half 8 + 2 c + e. z holds the ring rotated in the same way: its two pairs of a
   row enter after rotations by 20 and by 16 bits (in the first row of the four z is 0).
   8 rows (channels) of a cell go to FA, 8 to FB.
   Two neighbouring units are read with one 8-byte load where both are kept (a row starts at a multiple of 64 bytes).
   The data cache holds just the 16 lines of F1 that are in use, so the loop keeps everything in registers and
   prefetches each line 3 rows ahead. */
#define P2(a, b) (((((uint32_t)(b)) + X) & 0xC0000000u) | ((((uint32_t)(a)) + X) >> 30))
#define FIX2(v) ((M & ~(((v) << 1) | ((v) >> 31))) ^ (((v) << 2) | ((v) >> 30)))
#define SB(k) ((uint32_t)(int32_t)b[4 * (k) + 3])
#define P1(a, b) (((uint32_t)(b) & 0x80000000u) | ((uint32_t)(a) >> 31))
static __attribute__((noipa, noinline, noclone, aligned(64))) void f1_w(const float *s, uint32_t *x, uint32_t nl) {
    uint32_t ka, kb, z, M, X0, hs, ls, n;
    for (;;) {
        const uint32_t k = nl >> 16;
        if (k < 23) {
            if (k < 12) {
                if (k < 6) {
                    if (k < 3) {
                        if (k < 2) {
                            if (k < 1) {
                                nl += 0x10400u; goto P1;       /* run 0: cells 2..2, 1 bit */
                            } else {
                                nl += 0x11800u; goto R2;       /* run 1: cells 3..8, 2 bit */
                            }
                        } else {
                            nl += 0x10400u; goto R1;       /* run 2: cells 9..9, 1 bit */
                        }
                    } else {
                        if (k < 5) {
                            if (k < 4) {
                                s += 3072; x -= 377; nl += 0x10800u; goto P1;       /* run 3: cells 13..14, 1 bit */
                            } else {
                                x += 13; nl += 0x11800u; goto R2;       /* run 4: cells 15..20, 2 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 5: cells 21..21, 1 bit */
                        }
                    }
                } else {
                    if (k < 9) {
                        if (k < 8) {
                            if (k < 7) {
                                x -= 13; nl += 0x10400u; goto R1;       /* run 6: cells 22..22, 1 bit */
                            } else {
                                s += 2048; nl += 0x10400u; goto P1;       /* run 7: cells 25..25, 1 bit */
                            }
                        } else {
                            nl += 0x12000u; goto R2;       /* run 8: cells 26..33, 2 bit */
                        }
                    } else {
                        if (k < 11) {
                            if (k < 10) {
                                nl += 0x10400u; goto R1;       /* run 9: cells 34..34, 1 bit */
                            } else {
                                s += 1024; x -= 481; nl += 0x10800u; goto P1;       /* run 10: cells 36..37, 1 bit */
                            }
                        } else {
                            x += 13; nl += 0x12000u; goto R2;       /* run 11: cells 38..45, 2 bit */
                        }
                    }
                }
            } else {
                if (k < 18) {
                    if (k < 15) {
                        if (k < 14) {
                            if (k < 13) {
                                x -= 13; nl += 0x10400u; goto R1;       /* run 12: cells 46..46, 1 bit */
                            } else {
                                x -= 13; nl += 0x10400u; goto R1;       /* run 13: cells 47..47, 1 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10800u; goto R1;       /* run 14: cells 48..49, 1 bit */
                        }
                    } else {
                        if (k < 17) {
                            if (k < 16) {
                                x += 13; nl += 0x12000u; goto R2;       /* run 15: cells 50..57, 2 bit */
                            } else {
                                nl += 0x10400u; goto R1;       /* run 16: cells 58..58, 1 bit */
                            }
                        } else {
                            x += 13; nl += 0x10400u; goto R1;       /* run 17: cells 59..59, 1 bit */
                        }
                    }
                } else {
                    if (k < 21) {
                        if (k < 20) {
                            if (k < 19) {
                                x -= 533; nl += 0x10400u; goto R1;       /* run 18: cells 60..60, 1 bit */
                            } else {
                                nl += 0x12400u; goto R2;       /* run 19: cells 61..69, 2 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10400u; goto R2;       /* run 20: cells 70..70, 2 bit */
                        }
                    } else {
                        if (k < 22) {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 21: cells 71..71, 1 bit */
                        } else {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 22: cells 72..72, 1 bit */
                        }
                    }
                }
            }
        } else {
            if (k < 34) {
                if (k < 29) {
                    if (k < 26) {
                        if (k < 25) {
                            if (k < 24) {
                                nl += 0x10400u; goto R2;       /* run 23: cells 73..73, 2 bit */
                            } else {
                                x -= 13; nl += 0x12400u; goto R2;       /* run 24: cells 74..82, 2 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 25: cells 83..83, 1 bit */
                        }
                    } else {
                        if (k < 28) {
                            if (k < 27) {
                                x -= 533; nl += 0x10400u; goto R1;       /* run 26: cells 84..84, 1 bit */
                            } else {
                                x += 13; nl += 0x10400u; goto R1;       /* run 27: cells 85..85, 1 bit */
                            }
                        } else {
                            x += 13; nl += 0x12000u; goto R2;       /* run 28: cells 86..93, 2 bit */
                        }
                    }
                } else {
                    if (k < 32) {
                        if (k < 31) {
                            if (k < 30) {
                                nl += 0x10800u; goto R1;       /* run 29: cells 94..95, 1 bit */
                            } else {
                                x -= 13; nl += 0x10400u; goto R1;       /* run 30: cells 96..96, 1 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 31: cells 97..97, 1 bit */
                        }
                    } else {
                        if (k < 33) {
                            nl += 0x12000u; goto R2;       /* run 32: cells 98..105, 2 bit */
                        } else {
                            nl += 0x10800u; goto R1;       /* run 33: cells 106..107, 1 bit */
                        }
                    }
                }
            } else {
                if (k < 40) {
                    if (k < 37) {
                        if (k < 36) {
                            if (k < 35) {
                                s += 1024; x -= 481; nl += 0x10400u; goto P1;       /* run 34: cells 109..109, 1 bit */
                            } else {
                                x += 13; nl += 0x12000u; goto R2;       /* run 35: cells 110..117, 2 bit */
                            }
                        } else {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 36: cells 118..118, 1 bit */
                        }
                    } else {
                        if (k < 39) {
                            if (k < 38) {
                                s += 2048; nl += 0x10400u; goto P1;       /* run 37: cells 121..121, 1 bit */
                            } else {
                                x -= 13; nl += 0x10400u; goto R1;       /* run 38: cells 122..122, 1 bit */
                            }
                        } else {
                            nl += 0x11800u; goto R2;       /* run 39: cells 123..128, 2 bit */
                        }
                    }
                } else {
                    if (k < 43) {
                        if (k < 42) {
                            if (k < 41) {
                                nl += 0x10800u; goto R1;       /* run 40: cells 129..130, 1 bit */
                            } else {
                                s += 3072; x -= 377; nl += 0x10400u; goto P1;       /* run 41: cells 134..134, 1 bit */
                            }
                        } else {
                            x += 13; nl += 0x11800u; goto R2;       /* run 42: cells 135..140, 2 bit */
                        }
                    } else {
                        if (k < 44) {
                            x -= 13; nl += 0x10400u; goto R1;       /* run 43: cells 141..141, 1 bit */
                        } else {
                            return;
                        }
                    }
                }
            }
        }
        __builtin_prefetch((const char *)s + 0);
        __builtin_prefetch((const char *)s + 64);
        __builtin_prefetch((const char *)s + 128);
        __builtin_prefetch((const char *)s + 192);
        __builtin_prefetch((const char *)s + 256);
        __builtin_prefetch((const char *)s + 320);
        __builtin_prefetch((const char *)s + 384);
        __builtin_prefetch((const char *)s + 448);
        __builtin_prefetch((const char *)s + 512);
        __builtin_prefetch((const char *)s + 576);
        __builtin_prefetch((const char *)s + 640);
        __builtin_prefetch((const char *)s + 704);
        __builtin_prefetch((const char *)s + 768);
        __builtin_prefetch((const char *)s + 832);
        __builtin_prefetch((const char *)s + 896);
        __builtin_prefetch((const char *)s + 960);
R2:
        {
            const uint32_t oz = (uint32_t)(uintptr_t)s & 3u;      /* 0: a float is at a multiple of 4 */
            M = 0x55555555u;
            X0 = 0xC0000000u - F1_T;
            ka = ((((oz + 0x11000000u) ^ 0x00130000u) | 0x00005100u) + 0x00000061u)       /* F1_DA */;
            kb = ((((oz + 0x73000000u) ^ 0x00600000u) | 0x00004700u) + 0x00000026u)       /* F1_DB */;
            z = 0;
        }
    do {
        const uint32_t X = X0 - ((ka & 15) << 20);
        uint32_t v, p, u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u15, u17, u18, u19, u20, u21, u22, u23, u24, u25, u28, u29, u30, u31, u32, u33, u34, u35, u36, u37, u39, u40, u41, u42, u43, u44, u45, u46, u47, u49, u50, u51, u53, u54, u56, u57, u59, u61, u62;
        ka = (ka >> 4) | (ka << 28);
        __builtin_prefetch((const char *)s + 1024);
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
        __builtin_prefetch((const char *)s + 1088);
        u12 = fb(s + 12);
        u15 = fb(s + 15);
        p = P2(u12, u15); v = p | ((v << 4) | (v >> 28));
        u17 = fb(s + 17);
        u18 = fb(s + 18);
        p = P2(u17, u18); v = p | ((v << 4) | (v >> 28));
        x[0] = FIX2(v);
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
        __builtin_prefetch((const char *)s + 1152);
        u31 = fb(s + 31);
        u32 = fb(s + 32);
        p = P2(u31, u32); v = p | ((v << 4) | (v >> 28));
        u33 = fb(s + 33);
        u34 = fb(s + 34);
        p = P2(u33, u34); v = p | ((v << 4) | (v >> 28));
        u35 = fb(s + 35);
        u36 = fb(s + 36);
        p = P2(u35, u36); v = p | ((v << 4) | (v >> 28));
        x[1] = FIX2(v);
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
        __builtin_prefetch((const char *)s + 1216);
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
        x[2] = FIX2(v);
        u57 = fb(s + 57);
        u59 = fb(s + 59);
        p = P2(u57, u59); z = p | ((z << 20) | (z >> 12));
        u61 = fb(s + 61);
        u62 = fb(s + 62);
        p = P2(u61, u62); z = p | ((z << 16) | (z >> 16));
        s += 64; nl -= 64; x += 3;
        if ((nl & 192) == 0) {                       /* 4 rows: the ring word is complete */
            *x++ = FIX2(z); z = 0;
            if ((nl & 448) == 0) { { uint32_t t = ka; ka = kb; kb = t; } if (nl & 512) x += F1_SKIP2; else x -= F1_SKIP2; }         /* 8 rows: FA -> FB of the cell, FB -> FA of the next cell */
        }
    } while ((uint16_t)nl != 0);
        continue;
P1:
        __builtin_prefetch((const char *)s + 0);
        __builtin_prefetch((const char *)s + 64);
        __builtin_prefetch((const char *)s + 128);
        __builtin_prefetch((const char *)s + 192);
        __builtin_prefetch((const char *)s + 256);
        __builtin_prefetch((const char *)s + 320);
        __builtin_prefetch((const char *)s + 384);
        __builtin_prefetch((const char *)s + 448);
        __builtin_prefetch((const char *)s + 512);
        __builtin_prefetch((const char *)s + 576);
        __builtin_prefetch((const char *)s + 640);
        __builtin_prefetch((const char *)s + 704);
        __builtin_prefetch((const char *)s + 768);
        __builtin_prefetch((const char *)s + 832);
        __builtin_prefetch((const char *)s + 896);
        __builtin_prefetch((const char *)s + 960);
R1:
        hs = 0; ls = 0; n = 0;
    do {
        const signed char *b = (const signed char *)s;
        uint32_t g, h, t, u;
        __builtin_prefetch((const char *)s + 1024);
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
        __builtin_prefetch((const char *)s + 1088);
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
        t = hs >> n; u = ls >> n; *x++ = ~((t << 16) | u); ls ^= u << n;                   /* 16 slots since the start of the row: one word is complete */
        __builtin_prefetch((const char *)s + 1152);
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
        __builtin_prefetch((const char *)s + 1216);
        h ^= SB(53) >> 27;
        h ^= SB(54) >> 28;
        h ^= SB(56) >> 29;
        h ^= SB(61) >> 30;
        h ^= SB(62) >> 31;
        g ^= SB(57) >> 30;
        g ^= SB(59) >> 31;
        hs = (hs << 10) | (g ^ (g >> 1)); ls = (ls << 10) | (h ^ (h >> 1));
        n += 10;                                            /* 10 more slots */
        if (n >= 16) { n -= 16; t = hs >> n; u = ls >> n; *x++ = ~((t << 16) | u); ls ^= u << n; }
        s += 64; nl -= 64;
        if ((nl & 448) == 0) { if (nl & 512) x += F1_SKIP1; else x -= F1_SKIP1; }   /* 8 rows: FA -> FB, FB -> next FA */
    } while ((uint16_t)nl != 0);
    }
}

/* The cells that FC1 uses are the runs above, in the order in which F1 is read. A cell is the F1 rows
   cell*16 .. cell*16+15; its words start at F1A / F1B + the first word of the run (+ 52 per 2-bit cell and
   + 26 per 1-bit cell inside a run). */
static void f1(void) {
    f1_w(F1 + 1024 * 2, F1A + 13, 0);
    for (int i = 2860; i < 2863; i++) { F1A[i] = 0; F1B[i] = 0; }       /* padding up to NW */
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

static uint32_t ZWB[400] __attribute__((aligned(64)));      /* words that are not in the C buffer (all 0); its size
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
