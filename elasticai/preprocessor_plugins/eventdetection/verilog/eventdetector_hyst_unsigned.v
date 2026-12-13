//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date: 	28.08.2026 12:38:44
// Last Change:     13.12.2026, 17:42:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Event Detection for unsigned data input (with hysterese)
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Description:
// Processing:      Data applied on posedge clk
// Dependencies:
//
// State:		    Not tested!
// Improvements:    None
// Parameters:      BITWIDTH    --> Bitwidth of input data
//                  THR_ON      --> Window size for enabling the output state (THR + THR_ON <= DATA)
//                  THR_OFF     --> Window size for disabling the output state (THR - THR_OFF >= DATA)
//                  OUT_INVERT  --> Boolean for inverting the output value
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. THR is read in the cycle of DO_CALC.
//////////////////////////////////////////////////////////////////////////////////


module EVENTDETECTOR_HYSTERESE_UNSIGNED #(
    parameter integer BITWIDTH = 8,
    parameter integer THR_ON = 4,
    parameter integer THR_OFF = 4,
    parameter integer OUT_INVERT = 0
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire [BITWIDTH-1:0] DATA_IN,
    input wire [BITWIDTH-1:0] THR,
    output reg DATA_VALID,
    output reg DATA_OUT
);
    // Width of the switching level: the wider one of data and offsets plus one bit for the carry
    localparam integer BITS_ON = $clog2(THR_ON + 1) + 0;
    localparam integer BITS_OFF = $clog2(THR_OFF + 1) + 0;
    localparam integer BITS_OFFSET = (BITS_ON > BITS_OFF) ? BITS_ON : BITS_OFF;
    localparam integer WL = ((BITWIDTH > BITS_OFFSET) ? BITWIDTH : BITS_OFFSET) + 1;
    localparam [WL-1:0] STEP_ON = THR_ON;
    localparam [WL-1:0] STEP_OFF = THR_OFF;

    reg do_calc_dly;
    wire start = EN && DO_CALC && !do_calc_dly;
    wire state = DATA_OUT ^ OUT_INVERT;
    // one adder and one comparator for both switching levels, the state selects the offset
    wire [WL-1:0] offset = state ? -STEP_OFF : STEP_ON;
    wire [WL-1:0] level = THR + offset;
    // a threshold below THR_OFF would give a negative lower level: then the event ends
    wire underflow = state && (THR < THR_OFF);
    wire is_above = (DATA_IN >= level) && !underflow;

    always @(posedge CLK_SYS) begin
        if (!RSTN) begin
            do_calc_dly <= 1'b0;
            DATA_VALID <= 1'b0;
            DATA_OUT <= OUT_INVERT;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start;
            if (start) begin
                DATA_OUT <= is_above ^ OUT_INVERT;
            end
        end
    end
endmodule
