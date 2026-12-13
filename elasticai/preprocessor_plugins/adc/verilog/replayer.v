//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     22.01.2026
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Testbench file for playing data sets in FPGA/ASIC simulations
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Emulating pre-recorded data with sampling rate fs
//
// State: 	        Works!
// Dependencies:    None
// Improvements:    None
// Parameters:      None
//
// Interface:       Sample interface: each rising edge of DO_CALC (with EN) gives the next value. DATA_VALID is high
//                  for one cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  Latency: 1 clock cycle. DATA_END marks the last value, after it the replay starts again.
//////////////////////////////////////////////////////////////////////////////////
// ---------------------------------------------------
// Code Example for Implementation in Testbenches:
// DATA_EMULATOR SIM(
//      .CLK_SYS(clk0),
//      .RSTN(reset_n),
//      .EN(enable_sim),
//      .DO_CALC(sample_tick),
//      .DATA_VALID(data_valid),
//      .DATA_OUT(data_sim),
//      .DATA_TRGG(trgg_sim),
//      .DATA_END(sim_end)
// );
// ---------------------------------------------------
//`define ADD_TRIGGER


module REPLAYER#(
    parameter BITWIDTH = 12,
    parameter NUM_VALUES = 19,
    `ifdef ADD_TRIGGER
        parameter PATH2TRGG = "replay_trgg.mem",
    `endif
    parameter PATH2DATA = "replay_data.mem"
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    output reg DATA_VALID,
    output reg signed [BITWIDTH-'d1:0] DATA_OUT,
    `ifdef ADD_TRIGGER
        output reg DATA_TRGG,
    `endif
    output reg DATA_END
);

    reg do_calc_dly;
    reg [$clog2(NUM_VALUES)-'d1:0] cnt_pos;
    reg signed [BITWIDTH-'d1:0] bram_data [0:NUM_VALUES-'d1];
    `ifdef ADD_TRIGGER
        reg bram_trgg [0:NUM_VALUES-'d1];
    `endif
    wire start = EN && DO_CALC && !do_calc_dly;
    wire is_last = (cnt_pos == (NUM_VALUES-'d1));

    initial begin
        $readmemh(PATH2DATA, bram_data);
        `ifdef ADD_TRIGGER
            $readmemb(PATH2TRGG, bram_trgg);
        `endif
    end

    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            cnt_pos <= 'd0;
            DATA_VALID <= 1'd0;
            DATA_OUT <= 'd0;
            DATA_END <= 1'd0;
            `ifdef ADD_TRIGGER
                DATA_TRGG <= 1'd0;
            `endif
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= start;
            if(start) begin
                DATA_OUT <= bram_data[cnt_pos];
                DATA_END <= is_last;
                `ifdef ADD_TRIGGER
                    DATA_TRGG <= bram_trgg[cnt_pos];
                `endif
                cnt_pos <= is_last ? 'd0 : cnt_pos + 'd1;
            end
        end
    end
endmodule
