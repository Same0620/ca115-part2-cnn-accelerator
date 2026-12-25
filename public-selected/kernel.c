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
     A = [ header words 0..163 | PA: 704 pixel words (bands 0, 2, 4, 6) | FA: 2860 FC1 words | 4 x 0 ]
     B = [ header words 164..503 | PB: 528 pixel words (bands 1, 3, 5) | FB: 2860 FC1 words | 4 x 0 ]
     C = 32 result words (2 per image) */
#define NW 3732
#define BUF_A ((uint32_t *)DMA_REGION_BASE)
#define BUF_B (BUF_A + 3744)                /* 64-byte aligned: the DMA reads whole 64-byte requests */
#define BUF_C (BUF_A + 2 * 3744)
#define NHA 164                         /* header words in A; the rest of the header is at the start of B */
#define PXA (BUF_A + 164)
#define PXB (BUF_B + 340)
#define F1A (BUF_A + 868)
#define F1B (BUF_B + 868)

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
#define F1_T 0x3D100000u                 /* FC1, 2-bit cells: |w| >= T is a big weight (bit patterns of the floats). The threshold
                                           of pooled channel c (row c of a cell) is F1_T + (d[c] << 19): */
#define F1_DA 0x706FA886u                /* d[0..7], 4 bits each (channel 0 in the low bits) */
#define F1_DB 0x20802824u                /* d[8..15] */
#define F1_DH 0x00400000u                /* added to F1_T for the channels 8..15 (mod 2^32) */
static const float R1[8] = {            /* conv1: weight scale per output channel */
    17.0757027f, 23.3537521f, 24.9309292f, 31.248909f,
    24.2318897f, 15.5825005f, 31.2376995f, 45.1976547f};
static const float RB1[8] = {           /* conv1: bias scale per output channel */
    1075.76929f, 1471.28638f, 1570.64856f, 1968.68127f,
    1526.60913f, 981.697571f, 1967.97498f, 2847.45215f};
static const uint8_t K1[8] = {6, 6, 6, 7, 6, 6, 7, 7};             /* conv1: output shift per channel */
#define KU1 7                           /* largest of them: all conv1 values are sent with this shift */
#define W1LO (-32)                        /* conv1 weight range */
#define W1HI 31
static const float RA[8] = {            /* conv2: weight scale per input channel */
    0.0594923086f, 0.0434993505f, 0.0407474972f, 0.0650181398f,
    0.0419229791f, 0.0651931986f, 0.065041475f, 0.0449524671f};
static const float RO[16] = {           /* conv2: scale per output channel (weights and biases) */
    261.643127f, 523.286255f, 523.286255f, 523.286255f,
    523.286255f, 261.643127f, 523.286255f, 523.286255f,
    523.286255f, 261.606476f, 523.286255f, 523.286255f,
    523.286255f, 523.286255f, 523.286255f, 523.286255f};
static const uint8_t K2[16] = {5, 6, 6, 6, 6, 5, 6, 6, 6, 5, 6, 6, 6, 6, 6, 6};    /* conv2: output shift per channel */
#define KU2 6
#define W2LO (-16)                        /* conv2 weight range */
#define W2HI 15
static const float RB3P[52] = {       /* FC1: bias scale per unit, in the order of HB3 */
    273.656708f, 277.204376f, 330.155365f, 341.178986f,
    280.722687f, 294.648407f, 295.814209f, 255.681503f,
    296.14325f, 301.563477f, 335.823914f, 322.602478f,
    281.047333f, 299.527679f, 347.060425f, 271.488495f,
    320.843079f, 319.09433f, 342.406799f, 310.963013f,
    283.558289f, 275.06781f, 304.893494f, 294.090698f,
    261.014038f, 284.058716f, 306.951202f, 281.211212f,
    257.099701f, 283.765991f, 285.059723f, 291.282715f,
    334.113739f, 312.52533f, 302.54425f, 301.657135f,
    258.628754f, 319.98764f, 307.638367f, 310.385956f,
    330.511627f, 316.67453f, 323.656555f, 261.606598f,
    298.123718f, 276.018127f, 301.340118f, 293.753723f,
    293.189178f, 277.848389f, 289.842529f, 301.755432f};
static const int16_t OB3P[52] = {      /* FC1: rounding offset of the unit's divisor, in the order of HB3 */
    23, 23, 19, 27, 25, 29, 23, 23, 23, 23, 24, 20, 26,
    23, 18, 32, 25, 23, 19, 15, 20, 19, 24, 21, 15, 23,
    31, 23, 16, 37, 24, 17, 25, 16, 36, 23, 9, 29, 22,
    20, 36, 24, 26, 21, 29, 17, 21, 33, 24, 24, 29, 17};
static const uint8_t LIVE[52] = {       /* hidden units that are computed (the others are dropped) */
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 53, 54, 56, 57, 59, 61, 62};
static const uint8_t HB3[52] = {        /* the same units in the order of the FC1 bias words (high half, low half) */
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 15, 6, 17, 7, 18, 19, 29, 20, 30, 21, 31, 22, 32, 23, 33,
    24, 34, 25, 35, 28, 36, 37, 46, 39, 47, 40, 49, 41, 50, 42, 51, 43, 53, 44, 54, 45, 56, 57, 61, 59, 62};
static const float R4U[52] = {        /* FC2: weight scale per unit, in the order of LIVE */
    180.87059f, 124.400589f, 187.572296f, 163.762711f,
    167.136856f, 153.659943f, 194.849854f, 112.272354f,
    178.555801f, 169.768311f, 207.300369f, 193.586365f,
    160.640594f, 130.577545f, 161.732422f, 252.137909f,
    164.116989f, 119.949501f, 152.271179f, 169.24823f,
    121.041313f, 216.146118f, 131.076447f, 181.024109f,
    151.815094f, 104.985458f, 149.314178f, 153.97966f,
    170.539871f, 176.011673f, 274.629761f, 122.925056f,
    160.750397f, 254.103226f, 77.3665085f, 150.621979f,
    229.41507f, 172.451782f, 208.41629f, 150.27533f,
    111.200035f, 160.590714f, 190.884644f, 135.716965f,
    162.951797f, 173.099564f, 133.538544f, 240.197037f,
    176.00473f, 214.371048f, 185.722458f, 122.148788f};
#define OUT 0.000949562993f          /* one step of the integer logit */
#define RC2 1053.11597f               /* 1 / OUT */

/* ---- FC1 ---- */
struct f1run { const float *s, *e; uint32_t *x; uint32_t m; };
#define F1_SKIP2 ((F1B - F1A) - 26)         /* from the end of the FA words of a 2-bit cell to its FB words */
#define F1_SKIP1 ((F1B - F1A) - 13)         /* the same for a 1-bit cell */

/* FC1 words. r[]: runs of cells that are consecutive in F1 (rows s .. e) and in the output (first word x), m = bits
   per weight of these cells (0 ends the list).
   2-bit cells: one F1 row per iteration, 16 units -> one word, first unit in the top bits.
   X = 0xC0000000 - T: the top two bits of bits + X are (sign clear, |w| >= T); the XOR with M turns them into the
   code 0..3 = (weight + 3) / 2 of the weights -3, -1, +1, +3.
   T depends on the row c of the cell: X = X0 - (d[c] << 19); ka holds d of the next 8 rows (4 bits each, rotated by
   4 bits per row), kb those of the other half of the cell; the rows 8..15 have their own base (X0 - F1_DH).
   The last 4 units of 4 rows share one word (the "ring"): unit e of the high half of row c is code number
   2 c + e from the top, of the low half 8 + 2 c + e; every code enters at the low bits after a rotation.
   8 rows (channels) of a cell go to FA, 8 to FB.
   1-bit cells (1 = positive weight): the slots of a cell are numbered row * NA + a (a = pair of units);
   16 slots make a word: bit 31-k = high unit of the pair, bit 15-k = low unit (k = slot % 16). hs and ls collect the
   sign bits of the high and of the low units as two streams (newest bit at bit 0); n = slots that wait for the
   next word. A row has 26 slots: after the first 16 one word is always complete, after the rest sometimes another.
   The first 13 words of a cell go to FA, the others to FB.
   The data cache holds just the 16 lines of F1 that are in use, so the loops keep everything in registers and
   prefetch each line 3 rows ahead; both loops are in one function so that a change of the code costs no call. */
static __attribute__((noipa, noinline, noclone, aligned(64))) void f1_w(const struct f1run *r) {
    const uint32_t X00 = 0xC0000000u - F1_T, M = 0x55555555u, ka0 = F1_DA, kb0 = F1_DB;
    for (;;) {
        const float *s = r->s, *e = r->e;
        uint32_t *x = r->x;
        const uint32_t m = r->m;
        r++;
        if (m == 0) break;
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
        if (m == 2) {
            int32_t nl = e - s; uint32_t ka = ka0, kb = kb0, X0 = X00, z = 0;       /* nl: floats of the run that are left */
            do {
                const uint32_t X = X0 - ((ka & 15) << 19);
                uint32_t w;
                ka = (ka >> 4) | (ka << 28);
                __builtin_prefetch((const char *)s + 768);
                w = ((fb(s + 0) + X) >> 30);
                w = (w << 2) | ((fb(s + 1) + X) >> 30);
                w = (w << 2) | ((fb(s + 2) + X) >> 30);
                w = (w << 2) | ((fb(s + 3) + X) >> 30);
                w = (w << 2) | ((fb(s + 4) + X) >> 30);
                w = (w << 2) | ((fb(s + 5) + X) >> 30);
                w = (w << 2) | ((fb(s + 6) + X) >> 30);
                w = (w << 2) | ((fb(s + 7) + X) >> 30);
                w = (w << 2) | ((fb(s + 8) + X) >> 30);
                w = (w << 2) | ((fb(s + 9) + X) >> 30);
                w = (w << 2) | ((fb(s + 10) + X) >> 30);
                w = (w << 2) | ((fb(s + 11) + X) >> 30);
                w = (w << 2) | ((fb(s + 12) + X) >> 30);
                w = (w << 2) | ((fb(s + 15) + X) >> 30);
                __builtin_prefetch((const char *)s + 832);
                w = (w << 2) | ((fb(s + 17) + X) >> 30);
                w = (w << 2) | ((fb(s + 18) + X) >> 30);
                x[0] = w ^ (~(w >> 1) & M);
                w = ((fb(s + 19) + X) >> 30);
                w = (w << 2) | ((fb(s + 20) + X) >> 30);
                w = (w << 2) | ((fb(s + 21) + X) >> 30);
                w = (w << 2) | ((fb(s + 22) + X) >> 30);
                w = (w << 2) | ((fb(s + 23) + X) >> 30);
                w = (w << 2) | ((fb(s + 24) + X) >> 30);
                w = (w << 2) | ((fb(s + 25) + X) >> 30);
                w = (w << 2) | ((fb(s + 28) + X) >> 30);
                w = (w << 2) | ((fb(s + 29) + X) >> 30);
                w = (w << 2) | ((fb(s + 30) + X) >> 30);
                w = (w << 2) | ((fb(s + 31) + X) >> 30);
                __builtin_prefetch((const char *)s + 896);
                w = (w << 2) | ((fb(s + 32) + X) >> 30);
                w = (w << 2) | ((fb(s + 33) + X) >> 30);
                w = (w << 2) | ((fb(s + 34) + X) >> 30);
                w = (w << 2) | ((fb(s + 35) + X) >> 30);
                w = (w << 2) | ((fb(s + 36) + X) >> 30);
                x[1] = w ^ (~(w >> 1) & M);
                w = ((fb(s + 37) + X) >> 30);
                w = (w << 2) | ((fb(s + 39) + X) >> 30);
                w = (w << 2) | ((fb(s + 40) + X) >> 30);
                w = (w << 2) | ((fb(s + 41) + X) >> 30);
                w = (w << 2) | ((fb(s + 42) + X) >> 30);
                w = (w << 2) | ((fb(s + 43) + X) >> 30);
                w = (w << 2) | ((fb(s + 44) + X) >> 30);
                w = (w << 2) | ((fb(s + 45) + X) >> 30);
                w = (w << 2) | ((fb(s + 46) + X) >> 30);
                w = (w << 2) | ((fb(s + 47) + X) >> 30);
                __builtin_prefetch((const char *)s + 960);
                w = (w << 2) | ((fb(s + 49) + X) >> 30);
                w = (w << 2) | ((fb(s + 50) + X) >> 30);
                w = (w << 2) | ((fb(s + 51) + X) >> 30);
                w = (w << 2) | ((fb(s + 53) + X) >> 30);
                w = (w << 2) | ((fb(s + 54) + X) >> 30);
                w = (w << 2) | ((fb(s + 56) + X) >> 30);
                x[2] = w ^ (~(w >> 1) & M);
                z = ((z << 18) | (z >> 14)) | ((fb(s + 57) + X) >> 30);
                z = ((z << 2) | (z >> 30)) | ((fb(s + 59) + X) >> 30);
                z = ((z << 14) | (z >> 18)) | ((fb(s + 61) + X) >> 30);
                z = ((z << 2) | (z >> 30)) | ((fb(s + 62) + X) >> 30);
                s += 64; nl -= 64; x += 3;
                if ((nl & 192) == 0) {                       /* 4 rows: the ring word is complete */
                    *x++ = z ^ (~(z >> 1) & M); z = 0;
                    if ((nl & 448) == 0) { { uint32_t t = ka; ka = kb; kb = t; } if (nl & 512) { x += F1_SKIP2; X0 -= F1_DH; } else { x -= F1_SKIP2; X0 += F1_DH; } }         /* 8 rows: FA -> FB of the cell, FB -> FA of the next cell */
                }
            } while (nl != 0);
        } else {
            uint32_t hs = 0, ls = 0, n = 0;
            do {
                uint32_t t, u;
                __builtin_prefetch((const char *)s + 768);
                hs = (hs << 1) | (fb(s + 0) >> 31);
                hs = (hs << 1) | (fb(s + 1) >> 31);
                hs = (hs << 1) | (fb(s + 2) >> 31);
                hs = (hs << 1) | (fb(s + 3) >> 31);
                hs = (hs << 1) | (fb(s + 4) >> 31);
                hs = (hs << 1) | (fb(s + 5) >> 31);
                hs = (hs << 1) | (fb(s + 6) >> 31);
                hs = (hs << 1) | (fb(s + 7) >> 31);
                ls = (ls << 1) | (fb(s + 8) >> 31);
                ls = (ls << 1) | (fb(s + 9) >> 31);
                ls = (ls << 1) | (fb(s + 10) >> 31);
                ls = (ls << 1) | (fb(s + 11) >> 31);
                ls = (ls << 1) | (fb(s + 12) >> 31);
                ls = (ls << 1) | (fb(s + 15) >> 31);
                __builtin_prefetch((const char *)s + 832);
                ls = (ls << 1) | (fb(s + 17) >> 31);
                ls = (ls << 1) | (fb(s + 18) >> 31);
                hs = (hs << 1) | (fb(s + 19) >> 31);
                hs = (hs << 1) | (fb(s + 20) >> 31);
                hs = (hs << 1) | (fb(s + 21) >> 31);
                hs = (hs << 1) | (fb(s + 22) >> 31);
                hs = (hs << 1) | (fb(s + 23) >> 31);
                hs = (hs << 1) | (fb(s + 24) >> 31);
                hs = (hs << 1) | (fb(s + 25) >> 31);
                hs = (hs << 1) | (fb(s + 28) >> 31);
                ls = (ls << 1) | (fb(s + 29) >> 31);
                ls = (ls << 1) | (fb(s + 30) >> 31);
                ls = (ls << 1) | (fb(s + 31) >> 31);
                __builtin_prefetch((const char *)s + 896);
                ls = (ls << 1) | (fb(s + 32) >> 31);
                ls = (ls << 1) | (fb(s + 33) >> 31);
                ls = (ls << 1) | (fb(s + 34) >> 31);
                ls = (ls << 1) | (fb(s + 35) >> 31);
                ls = (ls << 1) | (fb(s + 36) >> 31);
                t = hs >> n; u = (ls >> n) << 16; *x++ = ~((t << 16) | (u >> 16));                 /* 16 slots since the start of the row: one word is complete */
                hs = (hs << 1) | (fb(s + 37) >> 31);
                hs = (hs << 1) | (fb(s + 39) >> 31);
                hs = (hs << 1) | (fb(s + 40) >> 31);
                hs = (hs << 1) | (fb(s + 41) >> 31);
                hs = (hs << 1) | (fb(s + 42) >> 31);
                hs = (hs << 1) | (fb(s + 43) >> 31);
                hs = (hs << 1) | (fb(s + 44) >> 31);
                hs = (hs << 1) | (fb(s + 45) >> 31);
                ls = (ls << 1) | (fb(s + 46) >> 31);
                ls = (ls << 1) | (fb(s + 47) >> 31);
                __builtin_prefetch((const char *)s + 960);
                ls = (ls << 1) | (fb(s + 49) >> 31);
                ls = (ls << 1) | (fb(s + 50) >> 31);
                ls = (ls << 1) | (fb(s + 51) >> 31);
                ls = (ls << 1) | (fb(s + 53) >> 31);
                ls = (ls << 1) | (fb(s + 54) >> 31);
                ls = (ls << 1) | (fb(s + 56) >> 31);
                hs = (hs << 1) | (fb(s + 57) >> 31);
                hs = (hs << 1) | (fb(s + 59) >> 31);
                ls = (ls << 1) | (fb(s + 61) >> 31);
                ls = (ls << 1) | (fb(s + 62) >> 31);
                n += 10;                                            /* 10 more slots */
                if (n >= 16) { n -= 16; t = hs >> n; u = (ls >> n) << 16; *x++ = ~((t << 16) | (u >> 16)); }
                s += 64;
                if (((e - s) & 448) == 0) { if ((e - s) & 512) x += F1_SKIP1; else x -= F1_SKIP1; }   /* 8 rows: FA -> FB, FB -> next FA */
            } while (s != e);
        }
    }
}

/* The cells that FC1 uses, as runs in the order in which F1 is read: first cell (py*12+px) + 256 * number of cells,
   first word in FA / FB (+ 0x8000: 1-bit cells). A cell is the F1 rows cell*16 .. cell*16+15. */
static const uint16_t F1R[88] = {
    258, 32781, 1539, 39, 265, 33119, 525, 32768, 1551, 65, 277, 33132, 278, 33145, 281, 33171,
    2074, 429, 290, 33613, 548, 33158, 2086, 455, 302, 33626, 303, 33639, 560, 33652, 2098, 949,
    314, 34133, 315, 34172, 316, 33665, 2365, 923, 326, 1378, 327, 34185, 328, 34198, 329, 1456,
    2378, 1495, 339, 34718, 340, 34211, 341, 34250, 2134, 1521, 606, 34705, 352, 34744, 353, 34757,
    2146, 2015, 618, 35199, 365, 34770, 2158, 2041, 374, 35212, 377, 35238, 378, 35251, 1659, 2509,
    641, 35589, 390, 35264, 1671, 2535, 397, 35602};

static void f1(void) {
    struct f1run R[45];
    const uint16_t *t = F1R;
    for (int i = 0; i < 44; i++, t += 2) {
        R[i].s = F1 + 1024 * (t[0] & 255); R[i].e = R[i].s + 1024 * (t[0] >> 8);
        R[i].x = F1A + (t[1] & 0x7FFF); R[i].m = 2 - (t[1] >> 15);
    }
    R[44].s = 0; R[44].e = 0; R[44].x = 0; R[44].m = 0;
    f1_w(R);
    for (int i = 2860; i < 2864; i++) { F1A[i] = 0; F1B[i] = 0; }       /* padding up to NW */
}

/* rnd(x) = floor(x + 0.5f), the sum rounded to float first. (double)t + 2^20 is exact, so the cast is an exact floor. */
static inline int32_t rnd(float x) { const float t = x + 0.5f; return (int32_t)((double)t + 1048576.0) - 1048576; }
static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline float ff(const float *p) { float v; memcpy(&v, p, 4); return v; }   /* a load that the compiler keeps in
                                                                                       order with the stores around it */
static inline uint32_t q1(float x) { return (uint32_t)clampi(rnd(x), W1LO, W1HI); }       /* a conv1 weight */
static inline uint32_t q2(float x) { return (uint32_t)clampi(rnd(x), W2LO, W2HI); }       /* a conv2 weight */

/* ---- header words 215..502: conv2 weights as bytes. Row r = tap * 8 + input channel (one cache line of W2), 4 words
        per row; word m holds the outputs 4m, 4m+2, 4m+1, 4m+3 (byte 0..3), each (weight << (KU2 - K2)) + 128.
        The scale of W2[r][o] is RA[c] * RO[o] (one float multiply); RO[] has 3 different values, so there are 3 products
        per row (p0 ..). K2[] has constant indices here: the loop body is straight-line code without table accesses. ---- */
/* qz(x, c, R) = clamp(floor(x + 0.5) - lo, 0, R) with c = 0.5 - lo: the sum is exact in double; the conversion
   truncates, which is the floor for sums >= 0, and a negative sum gives a value <= 0 that the clamp turns into 0.
   (floor(x + 0.5) here is the exact sum; it differs from rnd(), which rounds the sum to float first, only for the
   single float just below 0.5.) */
static inline uint32_t qz(float x, double c, int32_t R) { int32_t v = (int32_t)((double)x + c); if (v < 0) v = 0; return (uint32_t)(v > R ? R : v); }
#define W2B(o, p) (qz(ff(w + (o)) * (p), 0.5 - W2LO, W2HI - W2LO) << (KU2 - K2[o]))     /* (weight - W2LO) << shift */
#define W2K(o) (128u + (uint32_t)(W2LO * (1 << (KU2 - K2[o]))))                         /* 128 + (W2LO << shift): 0..128 */
static __attribute__((noinline)) void hdr_w2(void) {
    const float *w = W2;
    uint32_t *d = BUF_B + 51;
    for (int r = 0; r < 72; r++) {
        const float ra = RA[r & 7], p0 = ra * 261.643127f, p1 = ra * 523.286255f, p2 = ra * 261.606476f;
        __builtin_prefetch(w + 48);
        d[0] = (W2B(0, p0)) + (W2B(2, p1) << 8) + (W2B(1, p1) << 16) + (W2B(3, p1) << 24) + ((W2K(0)) | (W2K(2) << 8) | (W2K(1) << 16) | (W2K(3) << 24));
        d[1] = (W2B(4, p1)) + (W2B(6, p1) << 8) + (W2B(5, p0) << 16) + (W2B(7, p1) << 24) + ((W2K(4)) | (W2K(6) << 8) | (W2K(5) << 16) | (W2K(7) << 24));
        d[2] = (W2B(8, p1)) + (W2B(10, p1) << 8) + (W2B(9, p2) << 16) + (W2B(11, p1) << 24) + ((W2K(8)) | (W2K(10) << 8) | (W2K(9) << 16) | (W2K(11) << 24));
        d[3] = (W2B(12, p1)) + (W2B(14, p1) << 8) + (W2B(13, p1) << 16) + (W2B(15, p1) << 24) + ((W2K(12)) | (W2K(14) << 8) | (W2K(13) << 16) | (W2K(15) << 24));
        d += 4;
        w += 16;
    }
    BUF_B[339] = 0;
}

/* biases: rounding offset of the output shift added, scaled like the weights, plus the bias of the unsigned field */
static inline uint32_t qb1(int c) { return (uint32_t)((rnd(B1[c] * RB1[c]) + (1 << (K1[c] - 1))) * (1 << (KU1 - K1[c])) + 16384); }
static inline uint32_t qb2(int o) { return (uint32_t)((rnd(B2[o] * RO[o]) + (1 << (K2[o] - 1))) * (1 << (KU2 - K2[o])) + 32768); }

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
    for (int o = 0; o < 16; o += 2) *d++ = (qb2(o + 1) << 16) + qb2(o);                          /* 41..48 */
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
#define F2U(p, n, r) qz(ff((p) + (n)) * (r), 127.5, 254)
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
    uint32_t *d = BUF_B + 41;
    uint32_t t[5];                          /* the pair of units whose words lie in A and in B */
    hdr_f2w(0, 34, BUF_A + 75);
    hdr_f2w(34, 36, t);
    BUF_A[160] = t[0]; BUF_A[161] = t[1]; BUF_A[162] = t[2]; BUF_A[163] = t[3]; BUF_B[0] = t[4];
    hdr_f2w(36, 52, BUF_B + 1);
    __builtin_prefetch(W2 + 0); __builtin_prefetch(W2 + 16); __builtin_prefetch(W2 + 32);
    for (int n = 0; n < 10; n++) {
        *d++ = (uint32_t)(rnd(C2[n] * RC2) + 32768);
        if (d == BUF_A + NHA) d = BUF_B;
    }
}

static void hdr(void) { hdr_c1(); hdr_b3(); hdr_f2(); }

/* ---- pixel words: band b = rows 4b .. 4b+3 (b = 0..6), column pair cp = 2..12 (columns 2cp, 2cp+1):
        one word of 8 nibbles, nibble 2*row + col. Only rows 2..26 and columns 4..24 are read. Word slot
        (k*16 + image)*11 + cp-2 of PA (even bands) or PB (odd bands), k = b/2.
        One prefetch per 64 bytes, 14 lines ahead. ---- */
static __attribute__((noinline, noclone, aligned(64))) void px_w(const float *s, uint32_t *x, uint32_t *y, int nb, int32_t K) {
    do {
        const float *p, *pe; uint32_t w; const char *q;
        q = (const char *)(s + 0) + 896;
        __builtin_prefetch(q);
        q += 64;
        p = s + 0 + 4; pe = p + 20;
        do {
            __builtin_prefetch(q);
            w = relu((int32_t)(fb(p + 85) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 84) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 57) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 56) >> 21) - K);
            x[0] = w << 16;
            __builtin_prefetch(q + 64);
            w = relu((int32_t)(fb(p + 87) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 86) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 59) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 58) >> 21) - K);
            x[1] = w << 16;
            w = relu((int32_t)(fb(p + 89) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 88) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 61) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 60) >> 21) - K);
            x[2] = w << 16;
            __builtin_prefetch(q + 128);
            w = relu((int32_t)(fb(p + 91) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 90) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 63) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 62) >> 21) - K);
            x[3] = w << 16;
            w = relu((int32_t)(fb(p + 93) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 92) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 65) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 64) >> 21) - K);
            x[4] = w << 16;
            p += 10; x += 5; q += 192;
        } while (p != pe);
        w = relu((int32_t)(fb(p + 84) >> 21) - K);
        w = (w << 8) | relu((int32_t)(fb(p + 56) >> 21) - K);
        *x++ = w << 16;
        { uint32_t *t = x + 165; x = y; y = t; }
        {
            const float *b = s + 112, *be = s + 672;
            do {
                q = (const char *)(b) + 896;
                __builtin_prefetch(q);
                q += 64;
                p = b + 4; pe = p + 20;
                do {
                    __builtin_prefetch(q);
                    w = relu((int32_t)(fb(p + 85) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 84) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 57) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 56) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 29) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 28) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 1) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 0) >> 21) - K);
                    x[0] = w;
                    __builtin_prefetch(q + 64);
                    w = relu((int32_t)(fb(p + 87) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 86) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 59) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 58) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 31) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 30) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 3) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 2) >> 21) - K);
                    x[1] = w;
                    w = relu((int32_t)(fb(p + 89) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 88) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 61) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 60) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 33) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 32) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 5) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 4) >> 21) - K);
                    x[2] = w;
                    __builtin_prefetch(q + 128);
                    w = relu((int32_t)(fb(p + 91) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 90) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 63) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 62) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 35) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 34) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 7) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 6) >> 21) - K);
                    x[3] = w;
                    w = relu((int32_t)(fb(p + 93) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 92) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 65) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 64) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 37) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 36) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 9) >> 21) - K);
                    w = (w << 4) | relu((int32_t)(fb(p + 8) >> 21) - K);
                    x[4] = w;
                    p += 10; x += 5; q += 192;
                } while (p != pe);
                w = relu((int32_t)(fb(p + 84) >> 21) - K);
                w = (w << 8) | relu((int32_t)(fb(p + 56) >> 21) - K);
                w = (w << 8) | relu((int32_t)(fb(p + 28) >> 21) - K);
                w = (w << 8) | relu((int32_t)(fb(p + 0) >> 21) - K);
                *x++ = w;
                { uint32_t *t = x + 165; x = y; y = t; }
                b += 112;
            } while (b != be);
        }
        q = (const char *)(s + 672) + 896;
        __builtin_prefetch(q);
        q += 64;
        p = s + 672 + 4; pe = p + 20;
        do {
            __builtin_prefetch(q);
            w = relu((int32_t)(fb(p + 57) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 56) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 29) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 28) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 1) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 0) >> 21) - K);
            x[0] = w;
            __builtin_prefetch(q + 64);
            w = relu((int32_t)(fb(p + 59) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 58) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 31) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 30) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 3) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 2) >> 21) - K);
            x[1] = w;
            w = relu((int32_t)(fb(p + 61) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 60) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 33) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 32) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 5) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 4) >> 21) - K);
            x[2] = w;
            __builtin_prefetch(q + 128);
            w = relu((int32_t)(fb(p + 63) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 62) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 35) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 34) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 7) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 6) >> 21) - K);
            x[3] = w;
            w = relu((int32_t)(fb(p + 65) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 64) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 37) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 36) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 9) >> 21) - K);
            w = (w << 4) | relu((int32_t)(fb(p + 8) >> 21) - K);
            x[4] = w;
            p += 10; x += 5; q += 192;
        } while (p != pe);
        w = relu((int32_t)(fb(p + 56) >> 21) - K);
        w = (w << 8) | relu((int32_t)(fb(p + 28) >> 21) - K);
        w = (w << 8) | relu((int32_t)(fb(p + 0) >> 21) - K);
        *x++ = w;
        x -= 528; y -= 517;
        s += 784;
    } while (--nb);
}

static void px(const float *imgs, int nb) {
    for (int k = 0; k < 896; k += 64) __builtin_prefetch((const char *)imgs + k);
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

static uint32_t ZWB[208] __attribute__((aligned(64)));      /* words that are not in the C buffer (all 0); its size
   and the part that is used place it, and the stack behind it, in the data cache */
#define ZW (ZWB + 0)

void cnn_prepare(void) {
    f1();
    hdr();
    hdr_w2();
    px_w(F1, PXA, PXB, 1, PX_K);        /* a dry run on other data: the packer's code is then in the instruction cache */
    acc_set_args((const float *)BUF_A, (const float *)BUF_B, (float *)BUF_C);
}

__attribute__((aligned(128))) void cnn_forward(const float *imgs, float *logits, int nb) {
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
