//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     12.01.2026 15:44:31
// Last Change:     14.12.2026, 11:12:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Module for Implementing a Ring Register in Hardware
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Logical Design
//
// State: 	        Tested successfully (on 28.12.2026)
// Dependencies:    None
// Improvements:    None
// Parameters:      BITWIDTH - Number of bitwidth of each sample
//                  SAMPLES - Number of sample in the window
//
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. DATA_OUT is the sample SAMPLES samples ago, DATA_BUF holds the last SAMPLES
//                  samples (newest at the lowest bits).
//////////////////////////////////////////////////////////////////////////////////


module RING_BUFFER#(
    parameter integer BITWIDTH = 12,
    parameter integer SAMPLES = 2
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire [BITWIDTH-1:0] DATA_IN,
    output reg DATA_VALID,
    output reg [BITWIDTH-1:0] DATA_OUT,
    output reg [BITWIDTH* SAMPLES-1:0] DATA_BUF
);
    reg do_calc_dly;
    reg [$clog2(SAMPLES)-1:0] cnt;
    reg [BITWIDTH-1:0] buffer [SAMPLES-1:0];
    wire start = EN && DO_CALC && !do_calc_dly;

    // Slicing buffer array output vector (backward indexing)
    integer i0, idx;
    always@(*) begin
        for (i0 = 0; i0 < SAMPLES; i0 = i0 + 1) begin
            idx = cnt - i0 - 1;
            if (idx < 0) begin
                idx = idx + SAMPLES;
            end
            DATA_BUF[i0*BITWIDTH +: BITWIDTH] = buffer[idx];
        end
    end

    // Processing
    integer i1;
    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            cnt <= 'd0;
            do_calc_dly <= 1'd0;
            for(i1 = 0; i1 < SAMPLES; i1 = i1 + 1) begin
                buffer[i1] <= 'd0;
            end
            DATA_OUT <= 'd0;
            DATA_VALID <= 1'd0;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start;
            if(start) begin
                cnt <= (cnt == SAMPLES-1) ? 'd0 : cnt + 'd1;
                buffer[cnt] <= DATA_IN;
                DATA_OUT <= buffer[cnt];
            end
        end
    end
endmodule
