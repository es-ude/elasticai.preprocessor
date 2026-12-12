#ifndef RESCALER_TEMPLATE_H
#define RESCALER_TEMPLATE_H
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

/* Target: 32-bit MCU with a single-precision FPU, e.g. the ARM cores of the RP2350 (Cortex-M33, FPv5-SP).
 *  - Power-of-two scale: integer only, one multiplication-free shift. The accumulator is int32_t if the value range
 *    allows it (set by the generator), int64_t only otherwise.
 *  - Other scales: float32 only (no double, no int64, no libm call except rintf which is a single instruction
 *    on FPv5). Exact for outputs up to 24 bit (mantissa of float32), the generator rejects wider outputs.
 *  Without an FPU (e.g. the Hazard3 RISC-V cores of the RP2350) use a power-of-two scale. */


/* Scale = mult / 2**shift (power of two: mult = 1 and shift >= 0, or shift = 0 and mult = 2**k)
 *   q = clip(((data * mult + add) >> shift)), add = 2**(shift-1) + (zero_point << shift)  (rounding half-up)
 * All values are constants calculated by the generator, so the compiler removes the unused operations.
 * The right shift of negative values has to be an arithmetic shift (as for all common compilers). */
#ifndef DEF_RESCALER_INT_IMPL
#define DEF_RESCALER_INT_IMPL(id, input_type, output_type, acc_type, min_val, max_val, mult_val, add_val, shift_val) \
static inline output_type rescaling_int_ ## id(input_type data) { \
    acc_type q = (((acc_type)data * (acc_type)(mult_val)) + (acc_type)(add_val)) >> (shift_val); \
    if (q < (acc_type)(min_val)) q = (acc_type)(min_val); \
    if (q > (acc_type)(max_val)) q = (acc_type)(max_val); \
    return (output_type)q; \
} \
bool rescaling_data_ ## id(input_type data, output_type *out) { \
    *out = rescaling_int_ ## id(data); \
    return true; \
}
#endif


/* Scale is NOT a power of two: q = clip(rint(data / scale) + zero_point), float32, rounding half-to-even.
 * The limits are clipped in float, so the conversion to the integer type is always in range. */
#ifndef DEF_RESCALER_FLOAT_IMPL
#define DEF_RESCALER_FLOAT_IMPL(id, input_type, output_type, min_val, max_val, scale_val, zero_point_val) \
static inline output_type rescaling_float_ ## id(input_type data) { \
    float v = rintf((float)data / (scale_val)) + (float)(zero_point_val); \
    if (v < (float)(min_val)) v = (float)(min_val); \
    if (v > (float)(max_val)) v = (float)(max_val); \
    return (output_type)v; \
} \
bool rescaling_data_ ## id(input_type data, output_type *out) { \
    *out = rescaling_float_ ## id(data); \
    return true; \
}
#endif


#ifndef DEF_RESCALER_QUANT_PROTO
#define DEF_RESCALER_QUANT_PROTO(id, input_type, output_type) \
bool rescaling_data_ ## id(input_type data, output_type *out);
#endif


#endif /* RESCALER_TEMPLATE_H */
