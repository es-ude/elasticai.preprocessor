//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date: 	28.08.2026 12:38:44
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Event Detection for signed data input (substraction)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v2
// Description:     
// Processing:      Data applied on posedge clk
// Dependencies:    
//
// State:		    Not tested!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. THR is read in the cycle of DO_CALC.
//////////////////////////////////////////////////////////////////////////////////


module EVENTDETECTOR_SUB_SIGNED#(
    parameter integer BITWIDTH = 8,
    parameter integer OUT_INVERT = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH-'d1:0] DATA_IN,
    input wire signed [BITWIDTH-'d1:0] THR,
    output reg DATA_VALID,
    output reg DATA_OUT
);

    wire signed [BITWIDTH:0] DIFF;
    assign DIFF = {DATA_IN[BITWIDTH-1], DATA_IN} - {THR[BITWIDTH-1], THR};
    reg do_calc_dly;
    wire start = EN && DO_CALC && !do_calc_dly;

    always @(posedge CLK_SYS) begin
        if (!RSTN) begin
            do_calc_dly <= 1'b0;
            DATA_VALID <= 1'b0;
            DATA_OUT <= OUT_INVERT;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start;
            if (start) begin
                DATA_OUT <= ~DIFF[BITWIDTH] ^ OUT_INVERT;
            end
        end
    end
endmodule
