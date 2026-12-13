//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     22.10.2024 14:16:08
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     FIR Delay-Line Filter
// Target Devices:  ASIC
//                  FPGA
// Tool Versions:   1v1
// Description:     Performing a delay (FIR) filter
// Processing:      Data applied on posedge clk
// Dependencies:    None
//
// State: 	        Works! (System Test done: 29.10.2024 on Arty A7-35T with 20% usage)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  LENGTH --> Length of used taps (= FIR filter order)
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. DATA_OUT is the input delayed by LENGTH-1 samples.
//////////////////////////////////////////////////////////////////////////////////


module FIR_DELAY#(
    parameter integer BITWIDTH = 8,
    parameter integer LENGTH = 8
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire [BITWIDTH-'d1:0] DATA_IN,
    output wire DATA_VALID,
    output wire [BITWIDTH-'d1:0] DATA_OUT
);
    RING_BUFFER#(BITWIDTH, LENGTH-'d1) BUFFER(
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(DO_CALC),
        .DATA_IN(DATA_IN),
        .DATA_VALID(DATA_VALID),
        .DATA_OUT(DATA_OUT),
        .DATA_BUF()
    );
endmodule
