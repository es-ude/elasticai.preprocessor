//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     28.12.2026, 10:00:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Skeleton for testing the waveform modules (LUT and RAM)
// Target Devices:  FPGA
// Tool Versions:   1v0
// Processing:      A start plays the waveform once and records it, then the host reads the samples
// Dependencies:    WAVEFORM_PLAYER (waveform_lut_*.v or waveform_ram_*.v with internal trigger, for RAM also BRAM_SINGLE)
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
//
// Protocol:        Skeleton interface of the test environment of elasticAI.hw_measurements (test_dut.v)
// Address map:     Write address 0:    clock cycles per sample (at least 3, 3 after selecting the skeleton)
//                  Write address 1:    first sample which is read (for waveforms longer than the address range)
//                  Write address 2:    address of the RAM (only USE_RAM)
//                  Write address 3:    value for this address of the RAM (only USE_RAM, not while BUSY is high)
//                  Read address k:     sample (first sample + k), sign extended if OUT_SIGNED
// Parameters:      BITWIDTH_SYS    --> Bitwidth of the data bus (at least BITWIDTH)
//                  BITWIDTH_ADR    --> Bitwidth of the address
// Local ones:      Properties of the module, written by the generator
//                  BITWIDTH        --> Bitwidth of the samples
//                  BITWIDTH_WAIT   --> WAIT_WIDTH of the module
//                  BITWIDTH_RAM    --> Bitwidth of the values in the RAM (quarter waveform: BITWIDTH - 1)
//                  SIZE_RAM        --> Number of values in the LUT or RAM
//                  NUM_SAMPLES     --> Number of samples of one waveform (quarter waveform: 4 * SIZE_RAM - 3)
//                  USE_RAM         --> The module has a RAM (1) or a LUT (0)
//                  OUT_SIGNED      --> Samples are signed (1) or unsigned (0)
//////////////////////////////////////////////////////////////////////////////////


module SKELETON_WAVEFORM #(
    parameter integer BITWIDTH_SYS = 16,
    parameter integer BITWIDTH_ADR = 6
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire TRGG_START_CALC,
    input wire RnW,
    input wire [BITWIDTH_ADR-1:0] ADR,
    input wire [BITWIDTH_SYS-1:0] DATA_IN,
    output wire [BITWIDTH_SYS-1:0] DATA_OUT,
    output wire [37:0] DATA_HEAD,
    output wire [63:0] DATA_ID,
    output wire BUSY,
    output wire MOD_RDY,
    output wire DOWNSTREAM_READY
);

    localparam integer BITWIDTH = 8;
    localparam integer BITWIDTH_WAIT = 8;
    localparam integer BITWIDTH_RAM = 8;
    localparam integer SIZE_RAM = 32;
    localparam integer NUM_SAMPLES = 32;
    localparam integer USE_RAM = 0;
    localparam integer OUT_SIGNED = 1;

    localparam integer BITWIDTH_CNT = $clog2(NUM_SAMPLES);
    localparam integer NUM_INPUTS = (USE_RAM != 0) ? 4 : 2;
    // Hash of the files of the module, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] SKELETON_ID = 64'h0000000000000000;
    assign DATA_ID = SKELETON_ID;
    // Type (2: ROM / LUT), number of inputs, number of outputs, input and output bitwidth
    assign DATA_HEAD = {4'd2, NUM_INPUTS[11:0], NUM_SAMPLES[11:0], BITWIDTH[4:0], BITWIDTH[4:0]};

    wire select = RSTN && EN;
    wire write = select && !RnW;

    reg [BITWIDTH_WAIT-1:0] wait_cyc;
    reg [BITWIDTH_CNT-1:0] first_sample, cnt_sample;
    reg [$clog2(SIZE_RAM)-1:0] ram_adr;
    reg is_busy, is_done, do_start;
    wire player_new;
    wire [BITWIDTH-1:0] player_out, sample;

    assign BUSY = is_busy;
    assign MOD_RDY = !is_busy;
    assign DOWNSTREAM_READY = is_done;

    // --- DUT (in reset as long as nothing is played)
    generate
        if (USE_RAM != 0) begin : g_ram
            // The sample is valid together with its trigger
            assign sample = player_out;
            WAVEFORM_PLAYER DUT (
                .CLK_SYS(CLK_SYS),
                .RSTN(select && is_busy),
                .EN_FLAG(do_start),
                .WAIT_CYC(wait_cyc),
                .TRGG_NEW_SAMPLE(player_new),
                .RAM_WE(write && !is_busy && (ADR == 'd3)),
                .RAM_ADR(ram_adr),
                .RAM_IN(DATA_IN[BITWIDTH_RAM-1:0]),
                .RAM_OUT(player_out),
                .RAM_END()
            );
        end else begin : g_lut
            // The trigger comes with the next sample, so the one before is used
            reg [BITWIDTH-1:0] player_out_dly;
            always@(posedge CLK_SYS) player_out_dly <= player_out;
            assign sample = player_out_dly;
            WAVEFORM_PLAYER DUT (
                .CLK_SYS(CLK_SYS),
                .RSTN(select && is_busy),
                .EN_FLAG(do_start),
                .WAIT_CYC(wait_cyc),
                .TRGG_NEW_SAMPLE(player_new),
                .LUT_OUT(player_out),
                .LUT_END()
            );
        end
    endgenerate

    // --- Registers of the host
    always@(posedge CLK_SYS) begin
        if(!select) begin
            wait_cyc <= 'd3;
            first_sample <= 'd0;
            ram_adr <= 'd0;
        end else if(write) begin
            if(ADR == 'd0) wait_cyc <= DATA_IN[BITWIDTH_WAIT-1:0];
            if(ADR == 'd1) first_sample <= DATA_IN[BITWIDTH_CNT-1:0];
            if(ADR == 'd2) ram_adr <= DATA_IN[$clog2(SIZE_RAM)-1:0];
        end
    end

    // --- Control lines
    wire new_sample = is_busy && !do_start && player_new;
    always@(posedge CLK_SYS) begin
        if(!select) begin
            is_busy <= 1'b0;
            is_done <= 1'b0;
            do_start <= 1'b0;
            cnt_sample <= 'd0;
        end else begin
            do_start <= TRGG_START_CALC;
            if(TRGG_START_CALC) begin
                is_busy <= 1'b1;
                is_done <= 1'b0;
                cnt_sample <= 'd0;
            end else if(new_sample) begin
                cnt_sample <= cnt_sample + 'd1;
                if(cnt_sample == NUM_SAMPLES - 1) begin
                    is_busy <= 1'b0;
                    is_done <= 1'b1;
                end
            end
        end
    end

    // --- Memory with the recorded samples (synchronous, the middleware waits for its data)
    reg [BITWIDTH-1:0] samples [0:2**BITWIDTH_CNT-1];
    reg [BITWIDTH-1:0] data_read;
    wire [BITWIDTH_CNT-1:0] adr_read = first_sample + ADR;
    always@(posedge CLK_SYS) begin
        if(new_sample) samples[cnt_sample] <= sample;
        data_read <= samples[adr_read];
    end
    wire out_sign = (OUT_SIGNED != 0) && data_read[BITWIDTH-1];
    wire [BITWIDTH_SYS:0] data_extended = $signed({out_sign, data_read});
    assign DATA_OUT = data_extended[BITWIDTH_SYS-1:0];
endmodule
