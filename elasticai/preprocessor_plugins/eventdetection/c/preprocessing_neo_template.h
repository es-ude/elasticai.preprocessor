#ifndef PREPROCESSING_NEO_TEMPLATE_H
#define PREPROCESSING_NEO_TEMPLATE_H

#include <stdbool.h>
#include <stdint.h>

#ifndef DEF_NEW_PREPROCESSING_NEO_IMPL
    // k-NEO: y[n] = x[n]^2 - x[n-k] * x[n+k], the output is delayed by k samples.
    // output_type has to be signed and twice as wide as the input.
    #define DEF_NEW_PREPROCESSING_NEO_IMPL(id, input_type, output_type, dk) \
        bool calc_neo_ ## id(input_type data, output_type *out) { \
            static input_type taps[2 * (dk) + 1] = {0}; \
            static uint16_t count = 0; \
            for (uint16_t i = 0; i < 2 * (dk); i++) taps[i] = taps[i + 1]; \
            taps[2 * (dk)] = data; \
            if (count < 2 * (dk)) { \
                count++; \
                return false; \
            } \
            *out = (output_type)taps[dk] * (output_type)taps[dk] \
                 - (output_type)taps[0] * (output_type)taps[2 * (dk)]; \
            return true; \
        }
#endif

#ifndef DEF_NEW_PREPROCESSING_NEO_PROTO
    #define DEF_NEW_PREPROCESSING_NEO_PROTO(id, input_type, output_type) \
        bool calc_neo_ ## id(input_type data, output_type *out);
#endif

#endif//PREPROCESSING_NEO_TEMPLATE_H
