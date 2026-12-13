//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        ND, AE
//
// Create Date:     10.08.2026, 17:54:12
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Simple Datarate Subsampler
// Target Devices:  FPGA
// Tool Versions:   1v1
// Processing:      Data applied on posedge CLK_SYS
// Dependencies:    None
//
// State: 	        Not tested!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  DEC_RATE --> Decimation rate
//                  INDEX    --> Index with updating output
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 1 clock cycle. DATA_VALID only for the sample INDEX of each block of DEC_RATE samples.
//////////////////////////////////////////////////////////////////////////////////


module SUBSAMPLER #(
    parameter integer DEC_RATE = 4,
    parameter integer INDEX = 0,
    parameter integer BITWIDTH = 8
)(
    input wire                      CLK_SYS,
    input wire                      RSTN,
    input wire                      EN,
    input wire                      DO_CALC,
    input wire [BITWIDTH-'d1:0]     DATA_IN,
    output reg                      DATA_VALID,
    output reg  [BITWIDTH-'d1:0]    DATA_OUT
);

    reg [$clog2(DEC_RATE):0] counter;
    reg do_calc_dly;
    wire start = EN && DO_CALC && !do_calc_dly;

    always @(posedge CLK_SYS) begin
        if (!RSTN) begin
            counter <= 'd0;
            do_calc_dly <= 1'd0;
            DATA_VALID <= 1'b0;
            DATA_OUT  <= {BITWIDTH{1'b0}};
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start && (counter == INDEX);
            if (start) begin
                counter <= (counter == DEC_RATE - 'd1) ? 'd0 : counter + 'd1;
                if (counter == INDEX) begin
                    DATA_OUT <= DATA_IN;
                end
            end
        end
    end
endmodule
