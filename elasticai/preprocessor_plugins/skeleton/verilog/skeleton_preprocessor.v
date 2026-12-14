//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     14.12.2026, 11:00:00
// Last Change:     14.12.2026, 11:00:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Skeleton for operating a pre-processing chain
// Target Devices:  FPGA
// Tool Versions:   1v0
// Processing:      The host writes one sample and starts the chain, the result is read byte by byte
// Dependencies:    SEQUENTIAL_0 (the chain) and its modules
//
// State: 	        Not tested!
// Improvements:    None
//
// Protocol:        Same as the skeleton of elasticAI.creator: 8 bit data, 14 bit address, level based access
//                  (a write is repeated as long as the address is applied).
// Address map (the upper two bits of ADR select the area, the lower bits are the index):
//   Area 0 (0x0000)  registers
//     0  STATUS     R    Bit 0: waiting for a result, bit 1: result is valid
//     1  CYCLES_L   R    Lower byte of the clock cycles from the start to the last result
//     2  CYCLES_H   R    Upper byte
//     3  SIZE_IN_L  R    Number of input values (1)
//     4  SIZE_IN_H  R    0
//     5  SIZE_OUT_L R    Number of output values (lower byte)
//     6  SIZE_OUT_H R    Number of output values (upper byte)
//     7..14 HASH    R    Hash of the Verilog files of the chain (64 bit), highest byte first
//     15 BYTES_IN   R    Bytes of one input value
//     16 BYTES_OUT  R    Bytes of one output value
//     17 RESULTS    R    Number of results since reset (modulo 256), decimators do not answer every sample
//     18..21 HEAD   R    DATA_HEAD (26 bit), highest byte first
//   Area 1 (0x1000 + k)  W  Byte k of the input sample (lowest byte first)
//   Area 2 (0x2000 + i*BYTES_OUT + k)  R  Byte k of output value i (sign extended if OUT_SIGNED),
//                  value 0 is at the MSB of the output vector
// Start:           A rising edge of TRGG_START_CALC gives one DO_CALC pulse to the chain. A chain which starts
//                  with a replayer ignores the input sample.
// Parameters:      BITWIDTH_IN  --> Bitwidth of the input sample
//                  BITWIDTH_OUT --> Bitwidth of each output value
//                  SIZE_OUTPUT  --> Number of output values
//                  OUT_SIGNED   --> Output values are signed (1) or unsigned (0)
//////////////////////////////////////////////////////////////////////////////////


module SKELETON_PREPROCESSOR #(
    parameter integer BITWIDTH_IN = 8,
    parameter integer BITWIDTH_OUT = 8,
    parameter integer SIZE_OUTPUT = 1,
    parameter integer OUT_SIGNED = 1,
    parameter integer BITWIDTH_SYS = 8,
    parameter integer BITWIDTH_HEAD = 26,
    parameter integer ADR_WIDTH = 14
)(
    input wire CLK_SYS,
    input wire RSTN,
    input wire EN,
    input wire TRGG_START_CALC,
    input wire RnW,
    input wire [ADR_WIDTH-1:0] ADR,
    input wire [BITWIDTH_SYS-1:0] DATA_IN,
    output reg [BITWIDTH_SYS-1:0] DATA_OUT,
    output wire [BITWIDTH_HEAD-1:0] DATA_HEAD,
    output wire DATA_VALID
);

    localparam integer IDX_WIDTH = ADR_WIDTH - 2;
    localparam [1:0] AREA_REG = 2'd0, AREA_IN = 2'd1, AREA_OUT = 2'd2;
    localparam integer BYTES_IN = (BITWIDTH_IN + 7) / 8;
    localparam integer BYTES_OUT = (BITWIDTH_OUT + 7) / 8;
    localparam integer NUM_OUT_HEAD = (SIZE_OUTPUT > 63) ? 63 : SIZE_OUTPUT;
    localparam integer ADR_HASH = 7;
    localparam integer NUM_HASH_BYTES = 8;
    // Hash of the files of the chain, the line is written by the generator (VerilogHwFunctionIdUpdater)
    localparam [63:0] NETWORK_HASH = 64'h0000000000000000;

    // Type, number of inputs, number of outputs, input and output bitwidth (the numbers of values have only
    // 6 bit, the real number of outputs is in SIZE_OUT)
    assign DATA_HEAD = {4'd8, 6'd1, NUM_OUT_HEAD[5:0], BITWIDTH_IN[4:0], BITWIDTH_OUT[4:0]};
    wire [31:0] head_word = DATA_HEAD;

    wire select = RSTN && EN;
    wire [1:0] area = ADR[ADR_WIDTH-1-:2];
    wire [IDX_WIDTH-1:0] idx = ADR[IDX_WIDTH-1:0];

    reg [BYTES_IN*8-1:0] in_reg = 0;
    reg [SIZE_OUTPUT*BITWIDTH_OUT-1:0] out_buffer = 0;
    reg do_calc, waiting, done, trgg_dly, valid_dly;
    wire [SIZE_OUTPUT*BITWIDTH_OUT-1:0] chain_out;
    wire chain_valid;
    reg [15:0] cycle_cnt, cycles;
    reg [7:0] results;

    wire start = TRGG_START_CALC && !trgg_dly;
    wire new_result = chain_valid && !valid_dly;

    assign DATA_VALID = done;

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
        if(select && !RnW && (area == AREA_IN) && (idx < BYTES_IN))
            in_reg[idx*8+:8] <= DATA_IN[7:0];
    end

    // --- Control lines
    always@(posedge CLK_SYS) begin
        if(!select) begin
            do_calc <= 1'b0;
            trgg_dly <= 1'b0;
            valid_dly <= 1'b0;
            waiting <= 1'b0;
            done <= 1'b0;
            cycle_cnt <= 0;
            cycles <= 0;
            results <= 0;
        end else begin
            trgg_dly <= TRGG_START_CALC;
            valid_dly <= chain_valid;
            do_calc <= start;
            if(start) begin
                waiting <= 1'b1;
                done <= 1'b0;
                cycle_cnt <= 0;
            end else if(waiting) begin
                cycle_cnt <= cycle_cnt + 1'b1;
            end
            if(new_result) begin
                waiting <= 1'b0;
                done <= 1'b1;
                cycles <= cycle_cnt;
                results <= results + 1'b1;
                out_buffer <= chain_out;
            end
        end
    end

    // --- Read data (value of the address which is applied, the middleware handles the timing)
    wire [IDX_WIDTH-1:0] out_index = idx / BYTES_OUT;
    wire [IDX_WIDTH-1:0] out_byte = idx % BYTES_OUT;
    wire [BITWIDTH_OUT-1:0] out_value = (out_index < SIZE_OUTPUT) ?
        out_buffer[(SIZE_OUTPUT-1-out_index)*BITWIDTH_OUT+:BITWIDTH_OUT] : {BITWIDTH_OUT{1'b0}};
    wire out_sign = (OUT_SIGNED != 0) && out_value[BITWIDTH_OUT-1];
    wire [BYTES_OUT*8:0] out_extended = $signed({out_sign, out_value});

    always@(*) begin
        DATA_OUT = 0;
        case(area)
            AREA_OUT:       DATA_OUT = out_extended[out_byte*8+:8];
            AREA_REG: begin
                case(idx)
                    0:      DATA_OUT = {done, waiting};
                    1:      DATA_OUT = cycles[7:0];
                    2:      DATA_OUT = cycles[15:8];
                    3:      DATA_OUT = 1;
                    5:      DATA_OUT = SIZE_OUTPUT & 8'hFF;
                    6:      DATA_OUT = (SIZE_OUTPUT >> 8) & 8'hFF;
                    15:     DATA_OUT = BYTES_IN;
                    16:     DATA_OUT = BYTES_OUT;
                    17:     DATA_OUT = results;
                    18:     DATA_OUT = head_word[31:24];
                    19:     DATA_OUT = head_word[23:16];
                    20:     DATA_OUT = head_word[15:8];
                    21:     DATA_OUT = head_word[7:0];
                    default: begin
                        if(idx >= ADR_HASH && idx < ADR_HASH + NUM_HASH_BYTES)
                            DATA_OUT = NETWORK_HASH[(NUM_HASH_BYTES - 1 - (idx - ADR_HASH))*8+:8];
                    end
                endcase
            end
            default:        DATA_OUT = 0;
        endcase
    end
endmodule
