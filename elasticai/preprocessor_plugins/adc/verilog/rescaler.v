//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     20.10.2026, 18:06:32
// Last Change:     14.12.2026, 10:27:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Data Rescaler Function for Time Series Analysis (using bitshifting)
// Target Devices:  FPGA
// Tool Versions:   1v3
// Processing:      Combinational logic, one calculation unit per sample
// Dependencies:    None
//
// State: 	        Not tested since the change to combinational logic
// Improvements:    None
// Mapping:         SHIFT > 0:  q = clip(((x + 2**(SHIFT-1)) >> SHIFT) + ZERO_POINT)
//                  SHIFT <= 0: q = clip((x << -SHIFT) + ZERO_POINT)
//                  Rounding half-up. Rounding and zero point are one constant, so one adder per sample is used:
//                  q = ((x * 2**(LSH+1)) >> RSH + 2*ZERO_POINT + 1) >> 1
// Parameters:      BITWIDTH_IN  --> Bitwidth of input data
//                  IS_SIGNED_IN --> Input is signed (1) or unsigned (0)
//                  BITWIDTH_OUT --> Bitwidth of output data
//                  IS_SIGNED_OUT--> Output is signed (1) or unsigned (0)
//                  NUM_SAMPLES  --> Number of samples per word (sample 0 at the lowest bits)
// Interface:       Ports of the sample interface, so the block fits into the module chain. CLK_SYS and RSTN are
//                  not used. DATA_VALID follows DO_CALC (with EN), DATA_OUT follows DATA_IN without latency and
//                  is valid as long as DATA_IN is stable.
//////////////////////////////////////////////////////////////////////////////////


module RESCALER #(
    parameter integer BITWIDTH_IN = 8,
    parameter integer IS_SIGNED_IN = 0,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer IS_SIGNED_OUT = 0,
    parameter integer NUM_SAMPLES = 1
)(
    input wire                                  CLK_SYS,
    input wire                                  RSTN,
    input wire                                  EN,
    input wire                                  DO_CALC,
    input wire [NUM_SAMPLES* BITWIDTH_IN-1:0]   DATA_IN,
    output wire                                 DATA_VALID,
    output wire [NUM_SAMPLES* BITWIDTH_OUT-1:0] DATA_OUT
);

    localparam integer ZERO_POINT = 0;
    localparam integer SHIFT = 0;
    localparam integer SYMMETRIC_RANGE = 0;

    // left shift or right shift (a right shift beyond the input width does not change the result)
    localparam integer LSH = (SHIFT < 0) ? -SHIFT : 0;
    localparam integer RSH = (SHIFT <= 0) ? 0 : (SHIFT > BITWIDTH_IN + 1) ? (BITWIDTH_IN + 1) : SHIFT;

    // width of the sum: shifted input, zero point and output range
    localparam integer ZP_ABS = (ZERO_POINT < 0) ? -ZERO_POINT : ZERO_POINT;
    localparam integer W_IN   = BITWIDTH_IN + LSH + 1;
    localparam integer W_ZP   = $clog2(ZP_ABS + 1) + 1;
    localparam integer W_MAX  = (W_IN > W_ZP) ? W_IN : W_ZP;
    localparam integer WA     = ((W_MAX > BITWIDTH_OUT) ? W_MAX : BITWIDTH_OUT) + 3;

    localparam signed [WA-1:0] ADD_V = 2 * ZERO_POINT + 1;

    // output limits, only used if the sum is out of range
    localparam [BITWIDTH_OUT-1:0] MIN_S = {1'b1, {(BITWIDTH_OUT-1){1'b0}}};
    localparam [BITWIDTH_OUT-1:0] MAX_S = ~MIN_S;

    function [BITWIDTH_OUT-1:0] rescale;
        input [BITWIDTH_IN-1:0] raw;
        reg signed [WA-1:0] x;
        reg signed [WA-1:0] q;
        begin
            x = $signed({(IS_SIGNED_IN != 0) & raw[BITWIDTH_IN-1], raw});
            q = (((x <<< (LSH + 1)) >>> RSH) + ADD_V) >>> 1;

            if (IS_SIGNED_OUT != 0) begin
                // in range if all upper bits are copies of the sign bit
                if (q[WA-1] && !(&q[WA-1:BITWIDTH_OUT-1]))
                    rescale = (SYMMETRIC_RANGE != 0) ? (MIN_S | 1'b1) : MIN_S;
                else if (!q[WA-1] && (|q[WA-1:BITWIDTH_OUT-1]))
                    rescale = MAX_S;
                else if (SYMMETRIC_RANGE != 0 && q[BITWIDTH_OUT-1:0] == MIN_S)
                    rescale = MIN_S | 1'b1;
                else
                    rescale = q[BITWIDTH_OUT-1:0];
            end else begin
                if (q[WA-1])
                    rescale = {BITWIDTH_OUT{1'b0}};
                else if (|q[WA-1:BITWIDTH_OUT])
                    rescale = {BITWIDTH_OUT{1'b1}};
                else
                    rescale = q[BITWIDTH_OUT-1:0];
            end
        end
    endfunction

    genvar i;
    generate
        for (i = 0; i < NUM_SAMPLES; i = i + 1) begin : g_rescale
            assign DATA_OUT[i*BITWIDTH_OUT +: BITWIDTH_OUT] = rescale(DATA_IN[i*BITWIDTH_IN +: BITWIDTH_IN]);
        end
    endgenerate

    assign DATA_VALID = EN && DO_CALC;
endmodule
