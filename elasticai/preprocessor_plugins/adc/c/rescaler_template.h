#ifndef RESCALER_TEMPLATE_H
#define RESCALER_TEMPLATE_H
#include <stdbool.h>
#include <stdint.h>

/* Target: 32-bit MCU, e.g. the RP2350. The scale is a power of two, so the code is integer only and needs no FPU.
 *  The accumulator is int32_t if the value range allows it (set by the generator), int64_t only otherwise. */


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


#ifndef DEF_RESCALER_QUANT_PROTO
#define DEF_RESCALER_QUANT_PROTO(id, input_type, output_type) \
bool rescaling_data_ ## id(input_type data, output_type *out);
#endif


#endif /* RESCALER_TEMPLATE_H */
