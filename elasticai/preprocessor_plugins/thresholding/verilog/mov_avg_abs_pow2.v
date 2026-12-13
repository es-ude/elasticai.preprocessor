//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date: 	10.08.2026 12:38:44
// Last Change:     13.12.2026, 15:40:00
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
//                  Latency: 2 clock cycles. DATA_OUT is the mean of the last LENGTH samples including this one.
//                  LENGTH has to be a power of two.
//////////////////////////////////////////////////////////////////////////////////


module MOVING_AVERAGE#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 4
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH-'d1:0] DATA_IN,
    output reg DATA_VALID,
    output wire signed [BITWIDTH-'d1:0] DATA_OUT
);
    localparam integer BITS_POS = $clog2(LENGTH);
    localparam integer BITS_SUM = BITWIDTH + BITS_POS;

    reg do_calc_dly, do_update;
    reg [BITS_POS-'d1:0] cnt_pos;
    reg signed [BITWIDTH-'d1:0] taps_fir [LENGTH-'d1:0];
    reg signed [BITWIDTH-'d1:0] tap_old;
    reg signed [BITS_SUM-'d1:0] pre_out;
    // approximated absolute value: negative values are inverted (~x = -x - 1)
    wire signed [BITWIDTH-'d1:0] sample = (DATA_IN[BITWIDTH-'d1]) ? ~DATA_IN : DATA_IN;
    wire signed [BITS_SUM-'d1:0] next_sum = pre_out - tap_old + sample;
    wire start = EN && DO_CALC && !do_calc_dly && !do_update;
    assign DATA_OUT = pre_out[BITS_POS+:BITWIDTH];

    // Two stages: first the oldest value is read from the taps, then the sum is updated
    integer i0;
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            do_update <= 1'd0;
            cnt_pos <= 'd0;
            tap_old <= 'd0;
            pre_out <= 'd0;
            DATA_VALID <= 1'd0;
            for(i0 = 0; i0 < LENGTH; i0 = i0 + 'd1) begin
                taps_fir[i0] <= 'd0;
            end
        end else begin
            do_calc_dly <= DO_CALC;
            do_update <= start;
            DATA_VALID <= do_update;
            if(start) begin
                tap_old <= taps_fir[cnt_pos];
            end
            if(do_update) begin
                taps_fir[cnt_pos] <= sample;
                pre_out <= next_sum;
                cnt_pos <= (cnt_pos == 'd0) ? LENGTH -'d1 : cnt_pos - 'd1;
            end
        end
    end
endmodule
