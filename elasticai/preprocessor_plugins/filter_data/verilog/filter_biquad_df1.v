//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date:     15.10.2024 13:26:51
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Biquad (2nd Order IIR) Filter with pipelined and parallized MAC operator
// Target Devices:  ASIC (Using MAC_LUT for multiplication)
//                  FPGA (Using MAC_DSP for multiplication)
// Tool Versions:   2v4
// Description:     Structure: Direct Form 1, signed integer operation
// Processing:      Data applied on posedge clk
// Dependencies:    mutArrayS with custom-made multiplier (for ASIC)
// 
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: ceil(5 / NUM_MULT) + 5 clock cycles. DO_CALC is ignored while a sample is computed,
//                  EN low aborts the computation, the taps are kept.
//////////////////////////////////////////////////////////////////////////////////
//`define USE_EXT_WEIGHTS
//`define USE_EXT_MAC

// Input values are signed integers with size of BITWIDTH (no fixed point)
// Internal operation with signed values and all weights have fraction width of BITWIDTH-2 [-2., +2.);


module BIQUAD_DF1#(
    parameter integer BITWIDTH = 8,
    parameter integer NUM_MULT = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
	`ifdef USE_EXT_WEIGHTS
	    // Filter coefficients input (b0, b1, b2, -a1, -a2)
		input wire signed [5* BITWIDTH-1:0] FILT_WEIGHTS,
	`endif
	`ifdef USE_EXT_MAC
	    output wire signed [5* BITWIDTH-1:0] MAC_INPUT_A,
	    output wire signed [5* BITWIDTH-1:0] MAC_INPUT_B,
	    output wire MAC_START_FLAG,
	    input wire signed [BITWIDTH-1:0] MAC_OUTPUT,
	    input wire MAC_DVALID,
	`endif
    input wire signed [BITWIDTH-1:0] DATA_IN,
    output reg DATA_VALID,
    output wire signed [BITWIDTH-1:0] DATA_OUT
);
    localparam STATE_IDLE = 2'd0, STATE_MAC = 2'd1, STATE_CALC = 2'd2, STATE_TAPS = 2'd3;
    // --- Filter coefficients input (b0, b1, b2, -a1, -a2), a0 is ignored due to 1
    localparam signed [5* BITWIDTH-1:0] FILT_COEFFS = { 8'sd19 , 8'sd37, 8'sd19, 8'sd0 , -8'sd11 };

    //################## Internal signals ##################
    reg do_calc_dly;
    reg [1:0] state;
    reg signed [BITWIDTH-1:0] tap_input [1:0], tap_output [1:0];

    wire mac_dvalid_int;
    wire [5* BITWIDTH-1:0] filt_data, filt_coeff;
    wire signed [BITWIDTH-1:0] mac_out;
    
    assign DATA_OUT = tap_output[0];
   
    //################## Choosing the multiplier module ##################
    // --- Control signals and data flow to Multiplier
    //assign filt_data = {tap_output[1], tap_output[0], tap_input[1], tap_input[0], DATA_IN[BITWIDTH-1:0]};
    assign filt_data = {DATA_IN[BITWIDTH-1:0], tap_input[0], tap_input[1], tap_output[0], tap_output[1]};
    `ifdef USE_EXT_WEIGHTS
        assign filt_coeff = FILT_WEIGHTS;
    `else
        assign filt_coeff = FILT_COEFFS;
    `endif

    // Selecting the multiplier module
    // The MAC operator rounds half up
    `ifndef USE_EXT_MAC
        // MAC operator: feeds NUM_MULT value pairs per clock cycle into the MAC core,
        // one additional cycle flushes the multiplier pipeline of the core
        localparam integer MAC_NUM_CYC = (5 + NUM_MULT - 1) / NUM_MULT;
        localparam integer MAC_WIDTH_PAD = (MAC_NUM_CYC + 1) * NUM_MULT * BITWIDTH;

        reg mac_active, mac_start_dly;
        reg [$clog2(MAC_NUM_CYC+1):0] mac_cnt;
        wire [MAC_WIDTH_PAD-1:0] mac_data_pad, mac_weights_pad;
        assign mac_data_pad = {{(MAC_WIDTH_PAD - 5*BITWIDTH){1'b0}}, filt_data};
        assign mac_weights_pad = {{(MAC_WIDTH_PAD - 5*BITWIDTH){1'b0}}, filt_coeff};
        assign mac_dvalid_int = !mac_active;

        always@(posedge CLK_SYS) begin
            if(!RSTN) begin
                mac_active <= 1'b0;
                mac_start_dly <= 1'b0;
                mac_cnt <= 'd0;
            end else begin
                if(EN && mac_active) begin
                    mac_active <= !(mac_cnt == MAC_NUM_CYC);
                    mac_cnt <= mac_cnt + 'd1;
                end else begin
                    mac_active <= !mac_start_dly && (state == STATE_MAC);
                    mac_start_dly <= EN && (state == STATE_MAC);
                    mac_cnt <= 'd0;
                end
            end
        end

        MAC_CORE#(
            .BITWIDTH(BITWIDTH),
            .NUM_MULT(NUM_MULT),
            .BITS_OVERSIZE($clog2(5)),
            .BITS_SCALE_BIAS(0),
            .BITS_SCALE_DOUT(BITWIDTH-2)
        ) MAC (
            .CLK_SYS(CLK_SYS),
            .RSTN(RSTN),
            .EN(EN),
            .DO_CALC(mac_active),
            .DO_CLEAR(mac_active && (mac_cnt == 'd0)),
            .DO_BIAS(1'b0),
            .IN_BIAS({(BITWIDTH){1'b0}}),
            .IN_WEIGHTS(mac_weights_pad[mac_cnt * NUM_MULT * BITWIDTH +: NUM_MULT * BITWIDTH]),
            .IN_DATA(mac_data_pad[mac_cnt * NUM_MULT * BITWIDTH +: NUM_MULT * BITWIDTH]),
            .OUT_DATA(mac_out)
        );
     `else
        assign MAC_INPUT_A = filt_coeff;
        assign MAC_INPUT_B = filt_data;
        assign MAC_START_FLAG = (state == STATE_MAC);
        assign mac_out = MAC_OUTPUT;
        assign mac_dvalid_int = MAC_DVALID;
     `endif

    integer i0;
    //Control-Structure
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            do_calc_dly <= 1'd0;
            state <= STATE_IDLE;
            DATA_VALID <= 1'd0;
            for(i0 = 0; i0 < 2; i0 = i0 + 1) begin
                tap_input[i0] <= 'd0;
                tap_output[i0] <= 'd0;
            end
        end else if(!EN) begin
            do_calc_dly <= DO_CALC;
            state <= STATE_IDLE;
            DATA_VALID <= 1'd0;
        end else begin
            do_calc_dly <= DO_CALC;
            DATA_VALID <= (state == STATE_TAPS);
            case(state)
                STATE_IDLE: begin
                    state <= (DO_CALC && !do_calc_dly) ? STATE_MAC : STATE_IDLE;
                end
                STATE_MAC: begin
                    state <= (!mac_dvalid_int) ? STATE_CALC : STATE_MAC;
                end
                STATE_CALC: begin
                    state <= (mac_dvalid_int) ? STATE_TAPS : STATE_CALC;
                end
                STATE_TAPS: begin
                    tap_input[0] <= DATA_IN[BITWIDTH-1:0];
                    tap_input[1] <= tap_input[0];
                    tap_output[0] <= mac_out;
                    tap_output[1] <= tap_output[0];
                    state <= STATE_IDLE;
                end
            endcase
        end
    end
endmodule
