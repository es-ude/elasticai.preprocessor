//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     26.04.2023 18:22:50
// Last Change:     17.12.2026, 12:31:33
// Copied on: 	    §{date_copy_created}
// Module Name:     Non-Recursive Polyphase Decimation Filter
// Target Devices:  FPGA
// Tool Versions:   1v3
// Processing:      Data applied on posedge clk, Gain = 2 ** (POLY_ORDER * NUM_STAGES)
// Dependencies:    None
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  POLY_ORDER --> Order of the filter of each stage (1: [1, 1], 2: [1, 2, 1])
//                  NUM_STAGES --> Number of decimation-by-2 stages (downsampling ratio = 2 ** NUM_STAGES, >= 1)
//                  DATA_IN has one additional bit and is signed: connect {1'b0, data} for unsigned
//                  data (Verilog does this for unsigned signals) and copy the sign bit for signed data
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: NUM_STAGES clock cycles. DATA_VALID and DATA_OUT only for every 2 ** NUM_STAGES-th
//                  sample.
//////////////////////////////////////////////////////////////////////////////////


module FILTER_POLYDEC_FPGA#(
    parameter BITWIDTH = 12,
    parameter POLY_ORDER = 2,
    parameter NUM_STAGES = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire signed [BITWIDTH:0] DATA_IN,
    output wire DATA_VALID,
    output wire signed [BITWIDTH+POLY_ORDER*NUM_STAGES:0] DATA_OUT
);
    reg do_calc_dly;
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
        end else begin
            do_calc_dly <= DO_CALC;
        end
    end

    // Cascade of decimation-by-2 stages, each stage is POLY_ORDER bits wider than its input
    genvar s;
    generate
        for(s = 0; s < NUM_STAGES; s = s + 1) begin: stage
            localparam WIDTH_IN = BITWIDTH + POLY_ORDER * s;
            localparam WIDTH_OUT = WIDTH_IN + POLY_ORDER;

            wire take;
            wire signed [WIDTH_IN:0] din;
            if(s == 0) begin: first
                assign take = EN && DO_CALC && !do_calc_dly;
                assign din = DATA_IN;
            end else begin: next
                assign take = stage[s-1].valid;
                assign din = stage[s-1].dout;
            end

            reg is_second, valid;
            reg signed [WIDTH_IN:0] din_first, din_prev;
            reg signed [WIDTH_OUT:0] dout;
            always@(posedge CLK_SYS) begin
                if(!RSTN) begin
                    is_second <= 1'd0;
                    valid <= 1'd0;
                    din_first <= 'd0;
                    din_prev <= 'd0;
                    dout <= 'd0;
                end else begin
                    valid <= take && is_second;
                    if(take) begin
                        is_second <= !is_second;
                        if(!is_second) begin
                            din_first <= din;
                        end else begin
                            din_prev <= din;
                        end
                    end
                    // all operands are signed, so they are sign-extended to the width of dout
                    if(take && is_second) begin
                        if(POLY_ORDER == 1) begin
                            dout <= din + din_first;
                        end else begin
                            dout <= din + (din_first <<< 1) + din_prev;
                        end
                    end
                end
            end
        end
    endgenerate

    assign DATA_VALID = stage[NUM_STAGES-1].valid;
    assign DATA_OUT = stage[NUM_STAGES-1].dout;
endmodule
