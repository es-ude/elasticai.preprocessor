//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
// 
// Create Date:     15.10.2024 14:16:08
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     FIR Filter (Half weights)
// Target Devices:  ASIC (Using LUT-based MAC)
//                  FPGA (AMD) (Using DSP-based MAC)
// Tool Versions:   3v2
// Description:     Performing a FIR filtering on FPGA with half filter coefficients
// Processing:      Data applied on posedge clk
// Dependencies:    None
//
// State: 	        Works! (System Test done: 29.10.2024 on Arty A7-35T with 20% usage)
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input signed data
//                  LENGTH --> Length of used taps of first half (=int(FIR filter order / 2)+1)
//                  NUM_MULT_FILE --> Number of used multiplier in MAC operator (>= 1)
// Interface:       Sample interface: a rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one
//                  cycle when DATA_OUT is new, DATA_OUT holds its value until the next DATA_VALID.
//                  DATA_IN has to be stable from DO_CALC until DATA_VALID.
//                  Latency: ceil((2*LENGTH-1) / NUM_MULT) + 4 clock cycles. DO_CALC is ignored while a sample is computed,
//                  EN low aborts the computation.
//////////////////////////////////////////////////////////////////////////////////
//`define USE_EXT_WEIGHTS
//`define USE_EXT_MAC


// Input values are signed integers with size of BITWIDTH (no fixed point)
// Internal operation with signed values and all weights have fraction width of BITWIDTH-1 [-0.15, +1.);


module FIR_HALF#(
	parameter integer BITWIDTH = 8,
	parameter integer LENGTH = 6,
	parameter integer NUM_MULT = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
	// Filter coefficients input (b0, b1, b2, ..., bN)
	`ifdef USE_EXT_WEIGHTS
		input wire signed [LENGTH * BITWIDTH-1:0] FILT_WEIGHTS,
	`endif
    `ifdef USE_EXT_MAC
        output wire signed [(FULL_LENGTH) * BITWIDTH-1:0] MAC_INPUT_A,
	    output wire signed [(FULL_LENGTH) * BITWIDTH-1:0] MAC_INPUT_B,
	    output wire MAC_START_FLAG,
	    input wire signed [2* BITWIDTH-1:0] MAC_OUTPUT,
	    input wire MAC_DVALID,
    `endif
    input wire signed [BITWIDTH-1:0] DATA_IN,
    output reg DATA_VALID,
    output reg signed [BITWIDTH-1:0] DATA_OUT
);
    localparam FULL_LENGTH = 2*LENGTH - 1;
    localparam signed [LENGTH* BITWIDTH-1:0] FILT_COEFFS = { 8'sd1, 8'sd4, 8'sd11, 8'sd23, 8'sd38, 8'sd50 };

    // --- Control signals
    // Data flow to MAC operator
    wire buffer_valid, is_busy;
    reg do_calc_dly;
    wire start = EN && DO_CALC && !do_calc_dly && !is_busy;
    always@(posedge CLK_SYS) begin
        do_calc_dly <= RSTN && DO_CALC;
    end
    wire signed [LENGTH* BITWIDTH-1:0] weights_used;
    wire signed [FULL_LENGTH* BITWIDTH-1:0] mac_ina, mac_inb;
    wire signed [BITWIDTH-1:0] mac_out;

    // Filter coefficients
    `ifdef USE_EXT_WEIGHTS
        assign weights_used = FILT_WEIGHTS;
    `else
        assign weights_used = FILT_COEFFS;
    `endif
    // Build adding half array
    genvar k1;
    for(k1 = 0; k1 < FULL_LENGTH; k1 = k1 + 1) begin
        if(k1 < LENGTH) begin
            assign mac_inb[(k1* BITWIDTH)+:BITWIDTH] = weights_used[((LENGTH-k1-1)* BITWIDTH)+:BITWIDTH];
        end else begin
            assign mac_inb[(k1* BITWIDTH)+:BITWIDTH] = weights_used[((k1-LENGTH+1)* BITWIDTH)+:BITWIDTH];
        end
    end

    // --- Implementation of modules
    // Data buffer
    SHIFT_REGISTER#(
        .BITWIDTH(BITWIDTH),
        .SAMPLES(FULL_LENGTH)
    ) BUFFER (
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(start),
        .DATA_IN(DATA_IN),
        .DATA_OUT(),
        .DATA_BUF(mac_ina),
        .DATA_VALID(buffer_valid)
    );
    `ifdef USE_EXT_MAC
        // Handling external MAC operator
        assign MAC_START_FLAG = buffer_valid;
        assign MAC_INPUT_A = mac_ina;
        assign MAC_INPUT_B = mac_inb;
        assign mac_out = MAC_OUTPUT;

        // the result is taken with the rising edge of MAC_DVALID
        reg ext_wait, ext_dvalid_dly;
        assign is_busy = buffer_valid || ext_wait;
        always@(posedge CLK_SYS) begin
            if(!RSTN) begin
                ext_wait <= 1'b0;
                ext_dvalid_dly <= 1'b0;
                DATA_VALID <= 1'b0;
                DATA_OUT <= 'd0;
            end else begin
                ext_dvalid_dly <= MAC_DVALID;
                DATA_VALID <= 1'b0;
                if(!EN) begin
                    ext_wait <= 1'b0;
                end else if(buffer_valid) begin
                    ext_wait <= 1'b1;
                end else if(ext_wait && MAC_DVALID && !ext_dvalid_dly) begin
                    ext_wait <= 1'b0;
                    DATA_VALID <= 1'b1;
                    DATA_OUT <= mac_out;
                end
            end
        end
    `else
        // MAC operator: feeds NUM_MULT value pairs per clock cycle into the MAC core,
        // one additional cycle flushes the multiplier pipeline of the core
        localparam integer MAC_NUM_CYC = (FULL_LENGTH + NUM_MULT - 1) / NUM_MULT;
        localparam integer MAC_WIDTH_PAD = (MAC_NUM_CYC + 1) * NUM_MULT * BITWIDTH;

        reg mac_active, mac_run;
        reg [$clog2(MAC_NUM_CYC+1):0] mac_cnt;
        wire [MAC_WIDTH_PAD-1:0] mac_data_pad, mac_weights_pad;
        assign mac_data_pad = {{(MAC_WIDTH_PAD - FULL_LENGTH*BITWIDTH){1'b0}}, mac_ina};
        assign mac_weights_pad = {{(MAC_WIDTH_PAD - FULL_LENGTH*BITWIDTH){1'b0}}, mac_inb};
        assign is_busy = buffer_valid || mac_active || mac_run;

        // one run of the MAC for each sample, the result is registered in the cycle after it
        always@(posedge CLK_SYS) begin
            if(!RSTN) begin
                mac_active <= 1'b0;
                mac_run <= 1'b0;
                mac_cnt <= 'd0;
                DATA_VALID <= 1'b0;
                DATA_OUT <= 'd0;
            end else begin
                if(!EN) begin
                    mac_active <= 1'b0;
                    mac_cnt <= 'd0;
                end else if(mac_active) begin
                    mac_active <= !(mac_cnt == MAC_NUM_CYC);
                    mac_cnt <= mac_cnt + 'd1;
                end else begin
                    mac_active <= buffer_valid;
                    mac_cnt <= 'd0;
                end
                mac_run <= EN && mac_active;
                DATA_VALID <= EN && mac_run && !mac_active;
                if(EN && mac_run && !mac_active) begin
                    DATA_OUT <= mac_out;
                end
            end
        end

        MAC_CORE#(
            .BITWIDTH(BITWIDTH),
            .NUM_MULT(NUM_MULT),
            .BITS_OVERSIZE($clog2(FULL_LENGTH)),
            .BITS_SCALE_BIAS(0),
            .BITS_SCALE_DOUT(BITWIDTH-1)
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
    `endif
endmodule
