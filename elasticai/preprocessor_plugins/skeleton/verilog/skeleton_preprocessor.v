//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     14.12.2026, 11:00:00
// Last Change:     28.12.2026
// Copied on: 	    §{date_copy_created}
// Module Name:     Skeleton for operating a pre-processing chain
// Target Devices:  FPGA
// Tool Versions:   2v0
// Processing:      The host writes one sample and starts the chain, then the result is read
// Dependencies:    SEQUENTIAL_0 (the chain) and its modules
//
// State: 	        Tested successfully (on 28.12.2026)
// Improvements:    None
//
// Protocol:        Skeleton interface of the test environment of elasticAI.hw_measurements (test_dut.v). Status, clock
//                  cycles, number of results, header and ID are delivered by the test environment.
// Address map:     Write address k:                word k of the input sample
//                  Read address i*WORDS_OUT + k:   word k of output value i (sign extended if OUT_SIGNED), value 0 is
//                                                  at the MSB of the output vector
//                  The words have the bitwidth of the data bus (BITWIDTH_SYS), lowest word first. The access is level
//                  based (a write is repeated as long as the address is applied).
// Start:           TRGG_START_CALC is high for one clock cycle. A chain which starts with a replayer ignores the input
//                  sample. The test environment ignores a start while BUSY is high.
// Stop:            RSTN is low for one clock cycle, which also resets the states of the chain (e.g. of the filters).
// BUSY:            The chain has no ready signal and decimators do not answer every sample, so BUSY ends with the
//                  result or after LOCK_CYCLES clock cycles.
// Parameters:      BITWIDTH_SYS --> Bitwidth of the data bus
//                  BITWIDTH_ADR --> Bitwidth of the address
// Local ones:      Properties of the chain, written by the generator
//                  BITWIDTH_IN  --> Bitwidth of the input sample
//                  BITWIDTH_OUT --> Bitwidth of each output value
//                  SIZE_OUTPUT  --> Number of output values
//                  OUT_SIGNED   --> Output values are signed (1) or unsigned (0)
//                  LOCK_CYCLES  --> Longest time of BUSY, at least the latency of the chain and shorter than the
//                                   time between two samples
//////////////////////////////////////////////////////////////////////////////////


module SKELETON_PREPROCESSOR #(
    parameter integer BITWIDTH_SYS = 8,
    parameter integer BITWIDTH_ADR = 14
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

    localparam integer BITWIDTH_IN = 8;
    localparam integer BITWIDTH_OUT = 8;
    localparam integer SIZE_OUTPUT = 1;
    localparam integer OUT_SIGNED = 1;
    localparam integer LOCK_CYCLES = 256;

    localparam integer WORDS_IN = (BITWIDTH_IN + BITWIDTH_SYS - 1) / BITWIDTH_SYS;
    localparam integer WORDS_OUT = (BITWIDTH_OUT + BITWIDTH_SYS - 1) / BITWIDTH_SYS;
    localparam integer NUM_OUT_HEAD = (SIZE_OUTPUT > 4095) ? 4095 : SIZE_OUTPUT;
    // Hash of the files of the chain, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] SKELETON_ID = 64'h0000000000000000;
    assign DATA_ID = SKELETON_ID;

    // Type (8: preprocessor, 5: only a filter, set by build_skeleton), number of inputs, number of outputs, input and output bitwidth
    assign DATA_HEAD = {4'd8, 12'd1, NUM_OUT_HEAD[11:0], BITWIDTH_IN[4:0], BITWIDTH_OUT[4:0]};

    wire select = RSTN && EN;

    reg [WORDS_IN*BITWIDTH_SYS-1:0] in_reg = 0;
    reg [SIZE_OUTPUT*BITWIDTH_OUT-1:0] out_buffer = 0;
    reg do_calc, done, valid_dly;
    reg [$clog2(LOCK_CYCLES+1)-1:0] lock_cnt;
    wire [SIZE_OUTPUT*BITWIDTH_OUT-1:0] chain_out;
    wire chain_valid;
    wire new_result = chain_valid && !valid_dly;

    assign BUSY = (lock_cnt != 0);
    assign DOWNSTREAM_READY = done;
    assign MOD_RDY = !BUSY;

    // --- Pre-processing chain (in reset as long as the skeleton is not selected)
    SEQUENTIAL_0 CHAIN (
        .CLK_SYS(CLK_SYS),
        .RSTN(select),
        .EN(EN),
        .DO_CALC(do_calc),
        .DATA_IN(in_reg[BITWIDTH_IN-1:0]),
        .DATA_OUT(chain_out),
        .DATA_VALID(chain_valid)
    );

    // --- Input sample
    always@(posedge CLK_SYS) begin
        if(select && !RnW && (ADR < WORDS_IN))
            in_reg[ADR*BITWIDTH_SYS+:BITWIDTH_SYS] <= DATA_IN;
    end

    // --- Control lines
    always@(posedge CLK_SYS) begin
        if(!select) begin
            do_calc <= 1'b0;
            valid_dly <= 1'b0;
            done <= 1'b0;
            lock_cnt <= 0;
        end else begin
            valid_dly <= chain_valid;
            do_calc <= TRGG_START_CALC;
            if(TRGG_START_CALC) begin
                done <= 1'b0;
                lock_cnt <= LOCK_CYCLES;
            end else if(new_result) begin
                done <= 1'b1;
                lock_cnt <= 0;
                out_buffer <= chain_out;
            end else if(lock_cnt != 0) begin
                lock_cnt <= lock_cnt - 1'b1;
            end
        end
    end

    // --- Read data (value of the address which is applied, the middleware handles the timing)
    wire [BITWIDTH_ADR-1:0] out_index = ADR / WORDS_OUT;
    wire [BITWIDTH_ADR-1:0] out_word = ADR % WORDS_OUT;
    wire [BITWIDTH_OUT-1:0] out_value = (out_index < SIZE_OUTPUT) ?
        out_buffer[(SIZE_OUTPUT-1-out_index)*BITWIDTH_OUT+:BITWIDTH_OUT] : {BITWIDTH_OUT{1'b0}};
    wire out_sign = (OUT_SIGNED != 0) && out_value[BITWIDTH_OUT-1];
    wire [WORDS_OUT*BITWIDTH_SYS:0] out_extended = $signed({out_sign, out_value});
    assign DATA_OUT = out_extended[out_word*BITWIDTH_SYS+:BITWIDTH_SYS];
endmodule
