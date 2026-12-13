//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        ND, AE
//
// Create Date:     20.10.2026, 18:06:32
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Data Rescaler Function for Time Series Analysis (using multiplier)
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Data applied on posedge CLK_SYS
// Dependencies:    None
//
// State: 	        Tested (codesign test against Rescaler.forward_hw)
// Improvements:    None
// Mapping:         q = clip(((x * SCALE_MULT + 2**(SCALE_SHIFT-1)) >> SCALE_SHIFT) + ZERO_POINT)
//                  Rounding half-up, the rounding offset and the zero point are folded into one constant (one adder).
// Parameters:      BITWIDTH_IN  --> Bitwidth of input data
//                  IS_SIGNED_IN --> Input is signed (1) or unsigned (0)
//                  BITWIDTH_OUT --> Bitwidth of output data
//                  IS_SIGNED_OUT--> Output is signed (1) or unsigned (0)
//                  NUM_SAMPLES  --> Number of samples per word (sample 0 at the lowest bits)
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next accepted DO_CALC.
//                  DATA_IN is taken in the cycle of DO_CALC. DO_CALC is ignored while a word is calculated.
//                  Latency: 1 clock cycle for NUM_SAMPLES = 1, else NUM_SAMPLES + 1 clock cycles.
//                  For NUM_SAMPLES > 1 DATA_OUT holds intermediate values during the calculation.
//////////////////////////////////////////////////////////////////////////////////


module RESCALER_MULT #(
    parameter integer BITWIDTH_IN = 8,
    parameter integer IS_SIGNED_IN = 0,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer IS_SIGNED_OUT = 0,
    parameter integer NUM_SAMPLES = 5
)(
    input wire                                  CLK_SYS,
    input wire                                  RSTN,
    input wire                                  EN,
    input wire                                  DO_CALC,
    input wire [NUM_SAMPLES* BITWIDTH_IN-1:0]   DATA_IN,
    output reg                                  DATA_VALID,
    output reg [NUM_SAMPLES* BITWIDTH_OUT-1:0]  DATA_OUT
);

    localparam integer ZERO_POINT = 0;
    localparam integer SCALE_MULT = 1;
    localparam integer SCALE_SHIFT = 0;
    localparam integer SYMMETRIC_RANGE = 0;

    // Width of the arithmetic: product of the (signed) input and the multiplier, constant (rounding + zero point), output
    localparam integer ZP_ABS = (ZERO_POINT < 0) ? -ZERO_POINT : ZERO_POINT;
    localparam integer W_PROD = BITWIDTH_IN + $clog2(SCALE_MULT + 1) + 1;
    localparam integer W_ADD  = $clog2(ZP_ABS + 1) + SCALE_SHIFT + 2;
    localparam integer W_OUT  = BITWIDTH_OUT + 2;
    localparam integer W_MAX  = (W_PROD > W_ADD) ? W_PROD : W_ADD;
    localparam integer WA     = ((W_MAX > W_OUT) ? W_MAX : W_OUT) + 1;

    localparam signed [WA-1:0] ONE   = 1;
    localparam signed [WA-1:0] M_V   = SCALE_MULT;
    localparam signed [WA-1:0] ZP_V  = ZERO_POINT;
    localparam signed [WA-1:0] ADD_V = ((ONE <<< SCALE_SHIFT) >>> 1) + (ZP_V <<< SCALE_SHIFT);
    localparam signed [WA-1:0] MAX_V = IS_SIGNED_OUT ? ((ONE <<< (BITWIDTH_OUT - 1)) - 1) : ((ONE <<< BITWIDTH_OUT) - 1);
    localparam signed [WA-1:0] MIN_V = IS_SIGNED_OUT ? (SYMMETRIC_RANGE ? -MAX_V : -(ONE <<< (BITWIDTH_OUT - 1))) : 0;

    function [BITWIDTH_OUT-1:0] rescale;
        input [BITWIDTH_IN-1:0] raw;
        reg signed [WA-1:0] x;
        reg signed [WA-1:0] q;
        begin
            if (IS_SIGNED_IN != 0)
                x = $signed(raw);
            else
                x = $signed({{(WA - BITWIDTH_IN){1'b0}}, raw});

            q = (x * M_V + ADD_V) >>> SCALE_SHIFT;

            if (q > MAX_V)      q = MAX_V;
            else if (q < MIN_V) q = MIN_V;

            rescale = q[BITWIDTH_OUT-1:0];
        end
    endfunction

    reg  do_calc_dly;

    generate
        if (NUM_SAMPLES == 1) begin : g_single
            // One sample: calculation directly from DATA_IN, no input register needed
            wire start = EN && DO_CALC && !do_calc_dly;

            always @(posedge CLK_SYS) begin
                if (!RSTN) begin
                    do_calc_dly <= 1'b0;
                    DATA_VALID  <= 1'b0;
                    DATA_OUT    <= 0;
                end else begin
                    do_calc_dly <= DO_CALC;
                    DATA_VALID  <= start;
                    if (start)
                        DATA_OUT <= rescale(DATA_IN);
                end
            end
        end else begin : g_multi
            // Several samples: serial processing with one calculation unit and ONE shift register for input and result.
            // Each sample owns a slot of WM = max(BITWIDTH_IN, BITWIDTH_OUT) bits. The input word is loaded zero-extended
            // into the slots, every cycle the lowest slot is rescaled and shifted out, the result is shifted in at the top.
            // After NUM_SAMPLES cycles slot i holds result i, so sample 0 is at the lowest bits of DATA_OUT.
            // The slots and the counter are loaded with start before they are used and need no reset.
            localparam integer WM = (BITWIDTH_IN > BITWIDTH_OUT) ? BITWIDTH_IN : BITWIDTH_OUT;

            reg  [NUM_SAMPLES*WM-1:0]     slots;
            reg  [$clog2(NUM_SAMPLES)-1:0] counter;
            wire [WM-1:0]                 result = rescale(slots[BITWIDTH_IN-1:0]);
            integer k, j;
            reg  busy;
            wire start = EN && DO_CALC && !do_calc_dly && !busy;

            always @(posedge CLK_SYS) begin
                if (!RSTN) begin
                    do_calc_dly <= 1'b0;
                    busy        <= 1'b0;
                    DATA_VALID  <= 1'b0;
                end else begin
                    do_calc_dly <= DO_CALC;
                    DATA_VALID  <= busy && (counter == NUM_SAMPLES-1);
                    if (start)
                        busy <= 1'b1;
                    else if (busy)
                        busy <= (counter != NUM_SAMPLES-1);
                end
            end

            always @(posedge CLK_SYS) begin
                if (start) begin
                    for (k = 0; k < NUM_SAMPLES; k = k + 1)
                        slots[k*WM +: WM] <= DATA_IN[k*BITWIDTH_IN +: BITWIDTH_IN];
                    counter <= 0;
                end else if (busy) begin
                    slots   <= {result, slots[NUM_SAMPLES*WM-1:WM]};
                    counter <= counter + 1'b1;
                end
            end

            always @* begin
                for (j = 0; j < NUM_SAMPLES; j = j + 1)
                    DATA_OUT[j*BITWIDTH_OUT +: BITWIDTH_OUT] = slots[j*WM +: BITWIDTH_OUT];
            end
        end
    endgenerate
endmodule
