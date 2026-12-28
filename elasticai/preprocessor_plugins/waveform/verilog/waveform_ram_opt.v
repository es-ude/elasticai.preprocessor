//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date: 	30.07.2025, 09:57:24
// Last Change:     12.12.2026, 17:16:57
// Copied on: 	    §{date_copy_created}
// Module Name:     BlockRam Generator for Storing/Calling Quarter Waveforms
// Target Devices:  ASIC, FPGA
// Tool Versions:   1v1
// Description:     Digital Direct Syntheziser with Analog Signal Waveforms (§{BITWIDTH} x §{RAMWIDTH} bit)
// Dependencies:    None
//
// State:		    Tested successfully (on 28.12.2026)
// Improvements:    None
// Parameters:      BITWIDTH        --> Bitwidth of the output value
//                  RAMWIDTH        --> Length of RAM for saving waveform
//                  WAIT_WIDTH      --> Bitwidth for defining WAIT_CYC with external middleware
//                  SIGNED_OUT --> Datatype of the output is signed (true) or unsigned (false)
//////////////////////////////////////////////////////////////////////////////////
//`define TRGG_EXTERNAL

// --- CODE FOR SETTING WAIT CYCLES FROM EXTERNAL
// wire WAIT_CYC;
// assign [WAIT_WIDTH-'d1:0] WAIT_CYC = 4;


module RAM_WAVEFORM_OPT#(
    parameter integer BITWIDTH = 6'd6,
	parameter integer RAMWIDTH = 10'd12,
	`ifndef TRGG_EXTERNAL
	   parameter integer WAIT_WIDTH = 10'd7,
	`endif
	parameter integer SIGNED_OUT = 1'b0,
	parameter PATH2MEM = ""
)(
	input wire CLK_SYS,
	input wire RSTN,
	input wire EN_FLAG,
	`ifdef TRGG_EXTERNAL
	    input wire TRGG_CNT,
    `else
        input wire [WAIT_WIDTH-'d1:0] WAIT_CYC,
    `endif
    output wire TRGG_NEW_SAMPLE,
    input wire RAM_WE,
    input wire [$clog2(RAMWIDTH)-'d1:0] RAM_ADR,
	input wire [BITWIDTH-'d2:0] RAM_IN,
	output reg [BITWIDTH-'d1:0] RAM_OUT,
	output wire RAM_END
);
    // --- Registers for counting and controlling
    wire inc_cnt_pos;
    reg state;
    reg [1:0] cnt_phase;
    reg [$clog2(RAMWIDTH)-'d1:0] cnt_wvf_pos;
    
    // --- Processing LUT data
    wire [$clog2(RAMWIDTH)-'d1:0] sel_ram_adr;
    wire [BITWIDTH-'d2:0] ram_dout;
    assign sel_ram_adr = (RAM_WE) ? RAM_ADR : ((cnt_phase == 2'd0 || cnt_phase == 2'd2) ? cnt_wvf_pos : RAMWIDTH-cnt_wvf_pos-'d1);
    assign RAM_END = (cnt_wvf_pos == RAMWIDTH -'d1);

    always@(TRGG_NEW_SAMPLE) begin
        RAM_OUT = (SIGNED_OUT) ? ((cnt_phase == 2'd0) ? {1'd0, ram_dout} : ((cnt_phase == 2'd1) ? {1'd0, ram_dout} : ((cnt_phase == 2'd2) ? -{1'd0, ram_dout}                            : ((RAM_END) ? {1'd0, ram_dout} : -{1'd0, ram_dout})))) :
                                  ((cnt_phase == 2'd0) ? {1'd1, ram_dout} : ((cnt_phase == 2'd1) ? {1'd1, ram_dout} : ((cnt_phase == 2'd2) ? {1'd1, {(BITWIDTH-'d1){1'd0}}} - {1'd0, ram_dout}    : ((RAM_END) ? {1'd1, ram_dout} : {1'd1, {(BITWIDTH-'d1){1'd0}}} - {1'd0, ram_dout}))));
    end

    BRAM_SINGLE#(BITWIDTH-'d1, RAMWIDTH, PATH2MEM) BRAM (
        .CLK_RAM(CLK_SYS),
        .EN(state || RAM_WE),
        .WE(RAM_WE),
        .ADR(sel_ram_adr),
        .DIN(RAM_IN),
        .DOUT(ram_dout)
    );

    // --- Control scheme for handling the read function
    `ifndef TRGG_EXTERNAL
        reg [WAIT_WIDTH-'d1:0] cnt_wait;
        // --- Counter for Downsampling System Clock
        always@(posedge CLK_SYS) begin
            if(!RSTN) begin
                cnt_wait <= 'd0;
            end else begin
                if(!state || cnt_wait == WAIT_CYC-'d1) begin
                    cnt_wait <= 'd0;
                end else begin
                    cnt_wait <= cnt_wait + 'd1;
                end
            end
        end
        assign inc_cnt_pos = (cnt_wait == WAIT_CYC-'d1);
        assign TRGG_NEW_SAMPLE = (cnt_wait == 'd1);
    `else
        reg [2:0] trgg_cnt_dly;
        always@(posedge CLK_SYS) begin
            trgg_cnt_dly <= (!RSTN) ? 3'd0 : {trgg_cnt_dly[1:0], TRGG_CNT};
        end
        assign inc_cnt_pos = !trgg_cnt_dly[0] && TRGG_CNT;
        assign TRGG_NEW_SAMPLE = !trgg_cnt_dly[2] && trgg_cnt_dly[1];
    `endif

    // --- Counter for Getting RAM value
    //--- Counter for Quarter Wave Reading (Symmetric)
    always@(posedge CLK_SYS) begin
        if(!RSTN) begin
            cnt_phase <= 2'd0;
            cnt_wvf_pos <= 'd0;
            state <= 1'd0;
        end else begin
            state <= (EN_FLAG) ? 1'd1 : ((cnt_wvf_pos == RAMWIDTH-'d1 && cnt_phase == 2'd3 && inc_cnt_pos) ? 1'd0 : state);
            if(inc_cnt_pos && state) begin
                cnt_phase <= cnt_phase + ((cnt_wvf_pos == RAMWIDTH-'d1) ? 2'd1 : 2'd0);
                cnt_wvf_pos <= (cnt_wvf_pos == (RAMWIDTH-'d1)) ? ((cnt_phase == 2'd3) ? ((EN_FLAG) ? 'd1 : 'd0) : 'd1) : cnt_wvf_pos + 'd1;
            end else begin
                cnt_phase <= cnt_phase;
                cnt_wvf_pos <= cnt_wvf_pos;
            end
        end
    end
endmodule
