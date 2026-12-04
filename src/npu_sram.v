// Open-NPU RTL — Generic Dual-Port Synchronous SRAM (16-Subbank Physical Architecture)
// SPDX-License-Identifier: Apache-2.0
//
// True dual-port SRAM: Port A (read/write), Port B (read/write).
// When synthesized (`ifdef SYNTHESIS) with PORT_B_W == 16*DATA_W and DEPTH%16 == 0
// (e.g. 12 KB parameter SRAM: 3072 x 32-bit = 16 x (192 x 32-bit) sub-banks),
// maps directly into 16 independent standard dual-port SRAM macros with barrel
// rotation and sub-bank address carry.

`include "npu_defines.vh"

module npu_sram #(
    parameter DATA_W   = 32,
    parameter DEPTH    = 1024,
    parameter ADDR_W   = $clog2(DEPTH),
    parameter PORT_A_W = DATA_W,
    parameter PORT_B_W = DATA_W
)(
    input  wire                         clk,

    // ─── Port A (DMA write / read) ───
    input  wire                         a_en,
    input  wire [(PORT_A_W/DATA_W)-1:0] a_we,
    input  wire [ADDR_W-1:0]            a_addr,
    input  wire [PORT_A_W-1:0]          a_wdata,
    output reg  [DATA_W-1:0]            a_rdata,

    // ─── Port B (read/write) ───
    input  wire                         b_en,
    input  wire                         b_we,
    input  wire [ADDR_W-1:0]            b_addr,
    input  wire [DATA_W-1:0]            b_wdata,
    output reg  [PORT_B_W-1:0]          b_rdata
);

    localparam PORT_A_WORDS = PORT_A_W / DATA_W;
    localparam PORT_B_WORDS = PORT_B_W / DATA_W;

`ifdef SYNTHESIS
    generate
        if ((PORT_B_WORDS == 16) && ((DEPTH % 16) == 0) && (DEPTH >= 32)) begin : gen_phys_16subbank
            localparam SUB_DEPTH  = DEPTH / 16;
            localparam SUB_ADDR_W = $clog2(SUB_DEPTH);
            localparam [SUB_ADDR_W:0] SUB_DEPTH_U = SUB_DEPTH[SUB_ADDR_W:0];
            localparam IS_POW2    = (SUB_DEPTH == (1 << SUB_ADDR_W));

            wire [3:0]            a_rot = a_addr[3:0];
            wire [SUB_ADDR_W-1:0] a_row = a_addr[ADDR_W-1:4];
            wire [3:0]            b_rot = b_addr[3:0];
            wire [SUB_ADDR_W-1:0] b_row = b_addr[ADDR_W-1:4];

            wire [DATA_W-1:0] sb_a_rdata [0:15];
            wire [DATA_W-1:0] sb_b_rdata [0:15];
            wire [15:0]       sb_b_oob_w;

            reg  [3:0]  r_a_rot;
            reg  [3:0]  r_b_rot;
            reg  [15:0] r_b_oob;

            always @(posedge clk) begin
                if (a_en)
                    r_a_rot <= a_rot;
                if (b_en) begin
                    r_b_rot <= b_rot;
                    r_b_oob <= sb_b_oob_w;
                end
            end

            genvar sb;
            for (sb = 0; sb < 16; sb = sb + 1) begin : g_sb
                wire [3:0]            a_k       = sb[3:0] - a_rot;
                wire                  a_carry;
                if (sb == 15) begin : g_ac15
                    assign a_carry = 1'b0;
                end else begin : g_acn
                    assign a_carry = (sb[3:0] < a_rot);
                end
                wire [SUB_ADDR_W:0]   a_row_ext = {1'b0, a_row} + {{SUB_ADDR_W{1'b0}}, a_carry};
                wire                  sb_a_oob;
                if (IS_POW2) begin : g_aoob_p2
                    assign sb_a_oob = a_row_ext[SUB_ADDR_W];
                end else begin : g_aoob_np2
                    assign sb_a_oob = (a_row_ext >= SUB_DEPTH_U);
                end
                wire [SUB_ADDR_W-1:0] sb_a_addr = a_row_ext[SUB_ADDR_W-1:0];
                wire                  sb_a_we;
                wire [DATA_W-1:0]     sb_a_wd;

                if (PORT_A_WORDS == 1) begin : g_pa1
                    assign sb_a_we = (a_k == 4'd0) && a_we[0] && !sb_a_oob;
                    assign sb_a_wd = a_wdata[DATA_W-1:0];
                end else if (PORT_A_WORDS == 2) begin : g_pa2
                    assign sb_a_we = (a_k < 4'd2) && a_we[a_k[0]] && !sb_a_oob;
                    assign sb_a_wd = a_wdata[DATA_W*a_k[0] +: DATA_W];
                end else begin : g_pa4
                    assign sb_a_we = (a_k < 4'd4) && a_we[a_k[1:0]] && !sb_a_oob;
                    assign sb_a_wd = a_wdata[DATA_W*a_k[1:0] +: DATA_W];
                end

                wire                  b_carry;
                if (sb == 15) begin : g_bc15
                    assign b_carry = 1'b0;
                end else begin : g_bcn
                    assign b_carry = (sb[3:0] < b_rot);
                end
                wire [SUB_ADDR_W:0]   b_row_ext = {1'b0, b_row} + {{SUB_ADDR_W{1'b0}}, b_carry};
                wire                  sb_b_oob;
                if (IS_POW2) begin : g_boob_p2
                    assign sb_b_oob = b_row_ext[SUB_ADDR_W];
                end else begin : g_boob_np2
                    assign sb_b_oob = (b_row_ext >= SUB_DEPTH_U);
                end
                wire [SUB_ADDR_W-1:0] sb_b_addr = b_row_ext[SUB_ADDR_W-1:0];
                wire                  sb_b_we   = b_we && (sb[3:0] == b_rot) && !sb_b_oob;

                assign sb_b_oob_w[sb] = sb_b_oob;

                reg [DATA_W-1:0] sub_mem [0:SUB_DEPTH-1];
                reg [DATA_W-1:0] r_qa;
                reg [DATA_W-1:0] r_qb;

                integer si;
                initial begin
                    r_qa = {DATA_W{1'b0}};
                    r_qb = {DATA_W{1'b0}};
                    for (si = 0; si < SUB_DEPTH; si = si + 1)
                        sub_mem[si] = {DATA_W{1'b0}};
                end

                always @(posedge clk) begin
                    if (a_en) begin
                        if (sb_a_we)
                            sub_mem[sb_a_addr] <= sb_a_wd;
                        if (!sb_a_oob)
                            r_qa <= sub_mem[sb_a_addr];
                    end
                    if (b_en) begin
                        if (sb_b_we)
                            sub_mem[sb_b_addr] <= b_wdata;
                        if (!sb_b_oob)
                            r_qb <= sub_mem[sb_b_addr];
                    end
                end

                assign sb_a_rdata[sb] = r_qa;
                assign sb_b_rdata[sb] = r_qb;
            end

            integer oi;
            reg [3:0] src_sb;
            always @(*) begin
                a_rdata = sb_a_rdata[r_a_rot];
                for (oi = 0; oi < 16; oi = oi + 1) begin
                    src_sb = r_b_rot + oi[3:0];
                    b_rdata[DATA_W*oi +: DATA_W] = r_b_oob[src_sb] ? {DATA_W{1'b0}} : sb_b_rdata[src_sb];
                end
            end
        end else begin : gen_synth_generic
            reg [DATA_W-1:0] mem [0:DEPTH-1];
            integer aw, bw;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw] && ({1'b0, a_addr} + aw[ADDR_W:0] < DEPTH[ADDR_W:0]))
                            mem[a_addr + aw[ADDR_W-1:0]] <= a_wdata[DATA_W*aw +: DATA_W];
                    a_rdata <= mem[a_addr];
                end
                if (b_en) begin
                    if (b_we)
                        mem[b_addr] <= b_wdata;
                    for (bw = 0; bw < PORT_B_WORDS; bw = bw + 1)
                        if ({1'b0, b_addr} + bw[ADDR_W:0] < DEPTH[ADDR_W:0])
                            b_rdata[DATA_W*bw +: DATA_W] <= mem[b_addr + bw[ADDR_W-1:0]];
                        else
                            b_rdata[DATA_W*bw +: DATA_W] <= {DATA_W{1'b0}};
                end
            end
        end
    endgenerate
`else
    // ─── Behavioral linear memory array (for cocotb `.mem[addr]` tests) ───
    reg [DATA_W-1:0] mem [0:DEPTH-1];

    generate
        if (PORT_A_WORDS == 1) begin : gen_porta_narrow
            always @(posedge clk) begin
                if (a_en) begin
                    if (a_we[0])
                        mem[a_addr] <= a_wdata;
                    a_rdata <= mem[a_addr];
                end
            end
        end else begin : gen_porta_wide
            integer aw;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw])
                            mem[a_addr + aw] <= a_wdata[DATA_W*aw +: DATA_W];
                end
            end
            always @(posedge clk) begin
                if (a_en)
                    a_rdata <= mem[a_addr];
            end
        end
    endgenerate

    generate
        if (PORT_B_WORDS == 1) begin : gen_portb_narrow
            always @(posedge clk) begin
                if (b_en) begin
                    if (b_we)
                        mem[b_addr] <= b_wdata;
                    b_rdata <= mem[b_addr];
                end
            end
        end else begin : gen_portb_wide
            integer bw;
            always @(posedge clk) begin
                if (b_en && b_we)
                    mem[b_addr] <= b_wdata;
            end
            always @(posedge clk) begin
                if (b_en) begin
                    for (bw = 0; bw < PORT_B_WORDS; bw = bw + 1)
                        if ({1'b0, b_addr} + bw[ADDR_W:0] < DEPTH[ADDR_W:0])
                            b_rdata[DATA_W*bw +: DATA_W] <= mem[b_addr + bw[ADDR_W-1:0]];
                        else
                            b_rdata[DATA_W*bw +: DATA_W] <= {DATA_W{1'b0}};
                end
            end
        end
    endgenerate
`endif

endmodule
