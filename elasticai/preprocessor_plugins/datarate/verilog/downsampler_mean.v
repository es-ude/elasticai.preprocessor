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
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: 2 clock cycles after the last sample of a block. DATA_VALID and DATA_OUT only once per
//                  DEC_RATE samples (mean of the block).
//////////////////////////////////////////////////////////////////////////////////


module DOWNSAMPLER_MEAN #(
    parameter integer BITWIDTH = 16,
    parameter integer DEC_RATE = 8
)(
    input wire                          CLK_SYS,
    input wire                          RSTN,
    input wire                          EN,
    input wire                          DO_CALC,
    input wire signed [BITWIDTH-1:0]    DATA_IN,
    output reg                          DATA_VALID,
    output reg  signed [BITWIDTH-1:0]   DATA_OUT
);

    localparam integer ACC_WIDTH = BITWIDTH + $clog2(DEC_RATE);
    localparam integer IS_POW2 = (DEC_RATE != 0) && ((DEC_RATE & (DEC_RATE - 1)) == 0);

    reg do_calc_dly, block_done;
    reg [$clog2(DEC_RATE):0] sample_cnt;
    reg signed [ACC_WIDTH-1:0] sum_reg;
    wire start = EN && DO_CALC && !do_calc_dly;
    wire signed [ACC_WIDTH-1:0] sample = DATA_IN;

    // Two stages: first the sum of the block, then the mean
    always @(posedge CLK_SYS) begin
        if (!RSTN) begin
            do_calc_dly <= 1'b0;
            block_done <= 1'b0;
            sample_cnt <= 'd0;
            sum_reg    <= 'd0;
            DATA_VALID <= 1'b0;
            DATA_OUT   <= 'd0;
        end else begin
            do_calc_dly <= DO_CALC;
            block_done <= start && (sample_cnt == DEC_RATE - 'd1);
            DATA_VALID <= block_done;
            if (start) begin
                sample_cnt <= (sample_cnt == DEC_RATE - 'd1) ? 'd0 : sample_cnt + 'd1;
                sum_reg    <= (sample_cnt == 'd0) ? sample : sum_reg + sample;
            end
            if (block_done) begin
                DATA_OUT <= (IS_POW2) ? (sum_reg >>> $clog2(DEC_RATE)) : (sum_reg / DEC_RATE);
            end
        end
    end
endmodule
