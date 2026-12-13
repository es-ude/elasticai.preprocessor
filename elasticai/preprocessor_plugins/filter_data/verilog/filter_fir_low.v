//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     23.05.2024 17:07:43
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     FIR Filter, Simple Low-pass Filter
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Description:     Simple FIR Filter (Low-pass filter, 2nd order, corner frequency at fs/2)
// Processing:      Data applied on posedge clk
// Dependencies:    None
//
// State: 	        Works! (System Test done: 29.10.2024 on Arty A7-35T with 20% usage)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input signed data
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle.
//////////////////////////////////////////////////////////////////////////////////


module FIR_SIMPLE_LOW#(
    parameter integer BITWIDTH = 16
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH-'d1:0] DATA_IN,
    output reg DATA_VALID,
    output wire signed [BITWIDTH-'d1:0] DATA_OUT
);
    reg signed [BITWIDTH-'d1:0] dly_data;
    reg signed [BITWIDTH:0] sum;
    reg do_calc_dly;
    wire start = EN && DO_CALC && !do_calc_dly;
    assign DATA_OUT = sum[1+:BITWIDTH];

    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            dly_data <= 'sd0;
            sum <= 'sd0;
            DATA_VALID <= 1'd0;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start;
            if(start) begin
                dly_data <= DATA_IN;
                sum <= DATA_IN + dly_data;
            end
        end
    end
endmodule
