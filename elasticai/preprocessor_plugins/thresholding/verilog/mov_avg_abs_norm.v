//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date: 	10.08.2026 12:38:44
// Last Change:     13.12.2026, 17:25:00
// Copied on: 	    §{date_copy_created}
// Module Name:     FIR-based Moving Average Absolute Filter
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Description:     Moving Average with N = {$length} for signed input data
// Processing:      Data applied on posedge clk
// Dependencies:    LENGTH is only a logarithmic value (otherwise result is invalid)
//                  Internal operation with unsigned values and scaling weight has fraction width of bitwidth
//
// State:		    Not tested!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  LENGTH --> Length of window (=number of taps)
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 4 clock cycles. DATA_OUT is the mean of the last LENGTH samples including
//                  this one, rounded towards zero (one multiplier for the division by LENGTH).
//////////////////////////////////////////////////////////////////////////////////


module MOVING_AVERAGE_ABSOLUTE#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 4,
    // ceil(2**SHIFT / LENGTH), the generator sets the number
    parameter integer RECIPROCAL = ((64'd1 << (BITWIDTH - 1 + 2*$clog2(LENGTH))) + LENGTH - 1) / LENGTH
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH-'d1:0] DATA_IN,
    output reg DATA_VALID,
    output reg signed [BITWIDTH-'d1:0] DATA_OUT
);
    localparam integer BITS_POS = $clog2(LENGTH);
    localparam integer BITS_SUM = BITWIDTH + BITS_POS;
    localparam integer SHIFT = BITS_SUM - 1 + BITS_POS;
    localparam signed [BITS_SUM:0] FACTOR = RECIPROCAL;

    reg do_calc_dly, do_update;
    reg [BITS_POS-'d1:0] cnt_pos;
    reg signed [BITWIDTH-'d1:0] taps_fir [LENGTH-'d1:0];
    reg signed [BITWIDTH-'d1:0] tap_old;
    reg signed [BITS_SUM-'d1:0] pre_out;
    // approximated absolute value: negative values are inverted (~x = -x - 1)
    wire signed [BITWIDTH-'d1:0] sample = (DATA_IN[BITWIDTH-'d1]) ? ~DATA_IN : DATA_IN;
    wire signed [BITS_SUM-'d1:0] next_sum = pre_out - tap_old + sample;


    // --- Division by LENGTH as multiplication with its reciprocal
    reg do_multiply, do_output;
    (* use_dsp = "yes" *) reg signed [2*BITS_SUM:0] product;
    // the shift rounds down, negative results with a remainder are corrected to round towards zero
    wire round_up = product[2*BITS_SUM] && (|product[SHIFT-'d1:0]);
    wire start = EN && DO_CALC && !do_calc_dly;

    integer i0;
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            do_update <= 1'd0;
            do_multiply <= 1'd0;
            do_output <= 1'd0;
            cnt_pos <= 'd0;
            tap_old <= 'd0;
            pre_out <= 'd0;
            product <= 'd0;
            DATA_VALID <= 1'd0;
            DATA_OUT <= 'd0;
            for(i0 = 0; i0 < LENGTH; i0 = i0 + 'd1) begin
                taps_fir[i0] <= 'd0;
            end
        end else begin
            do_calc_dly <= DO_CALC;
            do_update <= start;
            do_multiply <= do_update;
            do_output <= do_multiply;
            DATA_VALID <= do_output;
            if(start) begin
                tap_old <= taps_fir[cnt_pos];
            end
            if(do_update) begin
                taps_fir[cnt_pos] <= sample;
                pre_out <= next_sum;
                cnt_pos <= (cnt_pos == 'd0) ? LENGTH -'d1 : cnt_pos - 'd1;
            end
            if(do_multiply) begin
                product <= pre_out * FACTOR;
            end
            if(do_output) begin
                DATA_OUT <= product[SHIFT+:BITWIDTH] + round_up;
            end
        end
    end
endmodule
