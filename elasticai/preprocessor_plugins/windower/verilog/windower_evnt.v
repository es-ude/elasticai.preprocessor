//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     12.01.2026 22:01:08
// Last Change:     13.12.2026, 15:40:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Module for Implementing an event-based windower in Hardware
// Target Devices:  FPGA
// Tool Versions:   1v1
// Processing:      Logical Design
//
// State: 	        Not tested in hardware!
// Dependencies:    SHIFT_REGISTER
// Improvements:    None
// Parameters:      BITWIDTH - Number of bitwidth of each sample
//                  SAMPLES - Number of sample in the window
//                  NUM_SHIFT - Number of moved samples to identicate ready
//
// Interface:       A rising edge of DO_CALC (with EN) takes DATA_IN. DATA_VALID is high for one cycle when DATA_OUT
//                  holds a new window, DATA_OUT keeps it until the next DATA_VALID.
//                  DATA_OUT: SAMPLES values, the oldest one (element 0) at the highest bits, the newest at the lowest.
//                  NEXT_RDY low drops a window (connect MOD_RDY of the following network, else tie to 1).
//                  Latency: 2 clock cycles.
//                  Only samples with IS_EVNT are taken, one window every SAMPLES of them. With an event detector:
//                  DO_CALC = DATA_VALID of the detector, IS_EVNT = DATA_OUT of the detector. NUM_SHIFT is unused.
//////////////////////////////////////////////////////////////////////////////////


module EVENT_WINDOWER#(
    parameter integer BITWIDTH = 12,
    parameter integer SAMPLES = 2,
    parameter integer NUM_SHIFT = 1
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire DO_CALC,
    input wire IS_EVNT,
    input wire [BITWIDTH-1:0] DATA_IN,
    input wire NEXT_RDY,
    output reg DATA_VALID,
    output reg [BITWIDTH* SAMPLES-1:0] DATA_OUT
);
    reg [$clog2(SAMPLES):0] cnt;

    wire buffer_valid;
    wire [BITWIDTH* SAMPLES-1:0] window;

    SHIFT_REGISTER#(BITWIDTH, SAMPLES) DATA(
        .CLK_SYS(CLK_SYS),
        .RSTN(RSTN),
        .EN(EN),
        .DO_CALC(DO_CALC && IS_EVNT),
        .DATA_IN(DATA_IN),
        .DATA_VALID(buffer_valid),
        .DATA_OUT(),
        .DATA_BUF(window)
    );

    // the window is copied, so that it stays stable while it is read
    always@(posedge CLK_SYS) begin
        if(~RSTN) begin
            cnt <= 'd0;
            DATA_VALID <= 1'd0;
            DATA_OUT <= 'd0;
        end else begin
            DATA_VALID <= 1'd0;
            if(buffer_valid) begin
                if(cnt == SAMPLES - 'd1) begin
                    cnt <= 'd0;
                    if(NEXT_RDY) begin
                        DATA_VALID <= 1'd1;
                        DATA_OUT <= window;
                    end
                end else begin
                    cnt <= cnt + 'd1;
                end
            end
        end
    end
endmodule
