//////////////////////////////////////////////////////////////////////////////////
// Company:         University of Duisburg-Essen, Intelligent Embedded Systems Lab
// Engineer:        AE
//
// Create Date:     08.06.2022 18:22:50
// Last Change:     13.12.2026, 10:12:00
// Copied on: 	    §{date_copy_created}
// Module Name:     Cascaded Integrator Comb Filter for Data Rate Decimation of input streaming data
// Target Devices:  ASIC / FPGA
// Tool Versions:   1v1
// Processing:      Data applied on posedge clk
// Dependencies:    (DEC < 128), Delta Bitwidth Gain = N_DEC * log2(N_DEC)
//
// State: 	        Works!
// Improvements:    None
// Parameters:      BITWIDTH --> Bitwidth of input data
//                  DEC_RATE --> Decimation rate
//                  N_DEC --> Order of the integrator stage
//                  DATA_IN has one additional bit and is signed: connect {1'b0, data} for unsigned
//                  data (Verilog does this for unsigned signals) and copy the sign bit for signed data
// Information:     https://www.dsprelated.com/showarticle/1337.php
//////////////////////////////////////////////////////////////////////////////////


module FILTER_CIC#(
    parameter BITWIDTH = 5'd8,
    parameter DEC_RATE = 8'd128,
    parameter N_DEC = 4'd2
 )(
    input wire               				CLK_SYS,
    input wire                              CLK_SMP,
    input wire               				RSTN,
    input wire                              EN,
    input wire signed [BITWIDTH:0]                    DATA_IN,
    output wire signed [BITWIDTH+N_DEC*$clog2(DEC_RATE):0] DATA_OUT,
    output wire 			 				DEC_CLK
);

    localparam BIT_OVR = N_DEC*$clog2(DEC_RATE);

    reg [BIT_OVR+BITWIDTH:0] dhigh [N_DEC-'d1:0];
    reg [BIT_OVR+BITWIDTH:0] dlow [N_DEC-'d1:0];
    reg [BIT_OVR+BITWIDTH:0] dout;

    wire [BIT_OVR+BITWIDTH:0] integ_chain [N_DEC:0];
    // sign extension to the internal width
    assign integ_chain[0] = {{BIT_OVR{DATA_IN[BITWIDTH]}}, DATA_IN};
    genvar gi;
    generate
        for (gi = 0; gi < N_DEC; gi = gi + 1) begin: integ_stage
            assign integ_chain[gi+1] = dhigh[gi] + integ_chain[gi];
        end
    endgenerate

    wire [BIT_OVR+BITWIDTH:0] comb_chain [N_DEC:0];
    assign comb_chain[0] = dhigh[N_DEC-'d1];
    genvar gc;
    generate
        for (gc = 0; gc < N_DEC; gc = gc + 1) begin: comb_stage
            assign comb_chain[gc+1] = comb_chain[gc] - dlow[gc];
        end
    endgenerate

    // Control signals
    reg shift_clk_hgh;
    reg [$clog2(DEC_RATE):0] count;
    reg v_comb;
    wire do_dec;

    assign do_dec = CLK_SMP && !shift_clk_hgh;
    assign DEC_CLK = v_comb;
    assign DATA_OUT = dout;

    integer i0;
    always@(posedge CLK_SYS) begin
        if(!EN || !RSTN) begin
            count <= 'd0;
            shift_clk_hgh <= 'd0;
            for (i0 = 0; i0 < N_DEC; i0 = i0 + 'd1) begin
                dhigh[i0] <= 'd0;
                dlow[i0] <= 'd0;
            end
            dout <= 'd0;
            v_comb <= 1'd0;
        end else begin
            shift_clk_hgh <= CLK_SMP;

            if (do_dec) begin
                v_comb <= (count == 'd0) ? 1'b1 : 1'b0;
                count <= (count == DEC_RATE-'d1) ? 'd0 : count + 8'd1;
            end else begin
                v_comb <= 1'b0;
            end

            // Integrator section running at sampling clock 
            if(do_dec) begin
                for (i0 = 0; i0 < N_DEC; i0 = i0 + 1) begin
                    dhigh[i0] <= integ_chain[i0+1];
                end
            end

            // Comb section running at output rate 
            if (v_comb) begin
                for (i0 = 0; i0 < N_DEC; i0 = i0 + 1) begin
                    dlow[i0] <= comb_chain[i0];
                end
            end
            dout <= (v_comb) ? comb_chain[N_DEC] : dout;
        end
    end
endmodule
