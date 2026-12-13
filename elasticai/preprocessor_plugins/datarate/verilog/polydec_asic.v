//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     23.07.2025 13:12:11
// Last Change:     13.12.2026, 10:12:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Non-Recursive Polyphase Decimation Filter
// Target Devices:  ASIC
// Tool Versions:   1v1
// Processing:      Data applied on posedge clk, Gain = 2 ** POLY_ORDER
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  POLY_ORDER -->  Order of polyphase decimation filter
//                  DATA_IN has one additional bit and is signed: connect {1'b0, data} for unsigned
//                  data (Verilog does this for unsigned signals) and copy the sign bit for signed data
//////////////////////////////////////////////////////////////////////////////////


module FILTER_POLYDEC_ASIC#(
    parameter BITWIDTH = 12,
    parameter POLY_ORDER = 1
)(
    input wire CLK_HGH,
	output wire CLK_LOW,
    input wire RSTN,
    input wire EN,
    input wire signed [BITWIDTH:0] DATA_IN,
    output reg signed [BITWIDTH+POLY_ORDER:0] DATA_OUT
);
    localparam POLY_ORDER_EFF = (POLY_ORDER < 'd2) ? 'd0 : POLY_ORDER-'d2;

    reg clk_half;
	reg [BITWIDTH:0] din_dly_hgh;
	reg [BITWIDTH:0] din_dly_low [POLY_ORDER_EFF:0];
	assign CLK_LOW = (POLY_ORDER == 2'd0) ? CLK_HGH : clk_half;

	// --- Control sequence
    // sign extension to the output width
    function [BITWIDTH+POLY_ORDER:0] extend;
        input [BITWIDTH:0] value;
        extend = {{POLY_ORDER{value[BITWIDTH]}}, value};
    endfunction

	integer i0;
	always@(posedge CLK_HGH or negedge RSTN) begin
		if(~RSTN) begin
		     clk_half <= 1'd0;
			 din_dly_hgh <= 'd0;
			 for(i0 = 'd0; i0 <= POLY_ORDER_EFF; i0 = i0 + 'd1) begin
			    din_dly_low[i0] <= 'd0;
			 end
			 DATA_OUT <= 'd0;
		end else if(EN) begin  
			// Clock Generation
			clk_half <= ~clk_half;
			
			// Data ProcessingSampling the data input on high sampling rate and Data calculating on low level
			din_dly_hgh <= DATA_IN;
            case(POLY_ORDER)
               2'd1: begin
                   if(clk_half) DATA_OUT <= extend(DATA_IN) + extend(din_dly_hgh);
               end
               2'd2: begin
                   if(clk_half) begin
                       DATA_OUT <= extend(DATA_IN) + (extend(din_dly_hgh) << 1) + extend(din_dly_low[0]);
                       din_dly_low[0] <= DATA_IN;
                   end
                end
                default: begin
                    DATA_OUT <= extend(DATA_IN);
                end
            endcase
			end
		end
endmodule


	
