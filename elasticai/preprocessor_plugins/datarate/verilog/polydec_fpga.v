//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     26.04.2023 18:22:50
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Non-Recursive Polyphase Decimation Filter
// Target Devices:  FPGA
// Tool Versions:   1v2
// Processing:      Data applied on posedge clk, Gain = 2 ** POLY_ORDER
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  POLY_ORDER -->  Order of polyphase decimation filter
//                  DATA_IN has one additional bit and is signed: connect {1'b0, data} for unsigned
//                  data (Verilog does this for unsigned signals) and copy the sign bit for signed data
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. DATA_VALID and DATA_OUT only for every second sample (every sample for
//                  POLY_ORDER 0).
//////////////////////////////////////////////////////////////////////////////////


module FILTER_POLYDEC_FPGA#(
    parameter BITWIDTH = 12,
    parameter POLY_ORDER = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH:0] DATA_IN,
    output reg DATA_VALID,
    output reg signed [BITWIDTH+POLY_ORDER:0] DATA_OUT
);

    reg do_calc_dly, is_second;
    reg [BITWIDTH:0] din_first, din_prev;
    wire start = EN && DO_CALC && !do_calc_dly;
    // POLY_ORDER 0 passes every sample, otherwise every second sample gives an output
    wire do_out = start && (POLY_ORDER == 0 || is_second);

    // sign extension to the output width
    function [BITWIDTH+POLY_ORDER:0] extend;
        input [BITWIDTH:0] value;
        extend = $signed(value);
    endfunction

    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            is_second <= 1'd0;
            din_first <= 'd0;
            din_prev <= 'd0;
            DATA_VALID <= 1'd0;
            DATA_OUT <= 'd0;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= do_out;
            if(start) begin
                is_second <= !is_second;
                if(!is_second) begin
                    din_first <= DATA_IN;
                end else begin
                    din_prev <= DATA_IN;
                end
            end
            if(do_out) begin
                case(POLY_ORDER)
                    2'd1: DATA_OUT <= extend(DATA_IN) + extend(din_first);
                    2'd2: DATA_OUT <= extend(DATA_IN) + (extend(din_first) << 1) + extend(din_prev);
                    default: DATA_OUT <= extend(DATA_IN);
                endcase
            end
        end
    end
endmodule
