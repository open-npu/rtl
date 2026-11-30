// Open-NPU RTL — Elastic Multi-Bank IFM/OFM Activation Scratchpad Pool
// SPDX-License-Identifier: Apache-2.0
//
// Pools NUM_BANKS physical dual-port wide SRAM macros (default 5 x 16 KB =
// 80 KB, BANK_DEPTH = 4096 32-bit words each) into two dynamically sized,
// strictly disjoint logical partitions:
//   - Partition 0 (p0): physical banks [0 .. p0_banks - 1]
//   - Partition 1 (p1): physical banks [p0_banks .. NUM_BANKS - 1]
//
// Per-layer software selects p0_banks in [1 .. NUM_BANKS - 1] (default 2 ->
// 32 KB IFM + 48 KB OFM, matching legacy fixed macros; 1 -> 16K+64K for
// channel-expansion/upsample; 3 -> 48K+32K or 4 -> 64K+16K for stride-2,
// pooling, projection, and elementwise-add layers).
//
// Cross-bank straddle handling:
//   Both Port A (up to 4-word 128-bit DMA writes) and Port B (16-word 512-bit
//   reads and byte-masked wide writes) transparently split accesses that
//   straddle a 4096-word bank boundary across physical banks k and k+1 within
//   the same partition in a single clock cycle with zero stall cycles.

`include "npu_defines.vh"

module npu_act_pool #(
    parameter BANK_DEPTH = 4096,
    parameter NUM_BANKS  = 5,
    parameter ADDR_W     = $clog2(NUM_BANKS * BANK_DEPTH),
    parameter BEAT_W     = `SRAM_B_WIDTH,
    parameter PORT_A_W   = 32
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // Dynamic partition split: p0 owns [0 .. p0_banks-1], p1 owns the rest
    input  wire [3:0]               p0_banks,

    // ─── Partition 0 (Logical phys0) ───
    input  wire                     p0_a_en,
    input  wire [(PORT_A_W/32)-1:0] p0_a_we,
    input  wire [ADDR_W-1:0]        p0_a_addr,
    input  wire [PORT_A_W-1:0]      p0_a_wdata,
    output wire [31:0]              p0_a_rdata,

    input  wire                     p0_b_en,
    input  wire                     p0_b_we,
    input  wire [ADDR_W-1:0]        p0_b_addr,
    input  wire [31:0]              p0_b_wdata,
    input  wire [BEAT_W/8-1:0]      p0_b_wmask,
    input  wire [BEAT_W-1:0]        p0_b_wdata_wide,
    output wire [BEAT_W-1:0]        p0_b_rdata,

    // ─── Partition 1 (Logical phys1) ───
    input  wire                     p1_a_en,
    input  wire [(PORT_A_W/32)-1:0] p1_a_we,
    input  wire [ADDR_W-1:0]        p1_a_addr,
    input  wire [PORT_A_W-1:0]      p1_a_wdata,
    output wire [31:0]              p1_a_rdata,

    input  wire                     p1_b_en,
    input  wire                     p1_b_we,
    input  wire [ADDR_W-1:0]        p1_b_addr,
    input  wire [31:0]              p1_b_wdata,
    input  wire [BEAT_W/8-1:0]      p1_b_wmask,
    input  wire [BEAT_W-1:0]        p1_b_wdata_wide,
    output wire [BEAT_W-1:0]        p1_b_rdata
);

    localparam BANK_OFF_W   = $clog2(BANK_DEPTH); // 12 for 4096 words
    localparam LBANK_W      = ADDR_W - BANK_OFF_W;
    localparam PORT_A_WORDS = PORT_A_W / 32;
    localparam BEAT_WORDS   = BEAT_W / 32;        // 16 for 512-bit Port B
    localparam BEAT_BYTES   = BEAT_W / 8;         // 64

    wire [3:0] p1_banks = NUM_BANKS[3:0] - p0_banks;

    // ─── Partition 0 Port A address decode & straddle ───
    wire [BANK_OFF_W-1:0] p0_a_off      = p0_a_addr[BANK_OFF_W-1:0];
    wire [3:0]            p0_a_lbank    = {{(4-LBANK_W){1'b0}}, p0_a_addr[ADDR_W-1:BANK_OFF_W]};
    wire                  p0_a_valid    = (p0_a_lbank < p0_banks);
    wire                  p0_a_nxt_ok   = ((p0_a_lbank + 4'd1) < p0_banks);
    wire [3:0]            p0_a_phys     = p0_a_lbank;
    wire [3:0]            p0_a_phys_nxt = p0_a_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p0_a_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p0_a_off};
    wire                  p0_a_straddle = (PORT_A_WORDS > 1)
                                       && p0_a_en && (|p0_a_we) && p0_a_valid && p0_a_nxt_ok
                                       && ({1'b0, p0_a_off} + PORT_A_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [2:0]            p0_a_head_n   = p0_a_rem[2:0];
    wire [(PORT_A_W/32)-1:0] p0_a_we_tail = p0_a_we >> p0_a_head_n;
    wire [PORT_A_W-1:0]      p0_a_wd_tail = p0_a_wdata >> {p0_a_head_n, 5'd0};

    // ─── Partition 1 Port A address decode & straddle ───
    wire [BANK_OFF_W-1:0] p1_a_off      = p1_a_addr[BANK_OFF_W-1:0];
    wire [3:0]            p1_a_lbank    = {{(4-LBANK_W){1'b0}}, p1_a_addr[ADDR_W-1:BANK_OFF_W]};
    wire                  p1_a_valid    = (p1_a_lbank < p1_banks);
    wire                  p1_a_nxt_ok   = ((p1_a_lbank + 4'd1) < p1_banks);
    wire [3:0]            p1_a_phys     = p0_banks + p1_a_lbank;
    wire [3:0]            p1_a_phys_nxt = p0_banks + p1_a_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p1_a_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p1_a_off};
    wire                  p1_a_straddle = (PORT_A_WORDS > 1)
                                       && p1_a_en && (|p1_a_we) && p1_a_valid && p1_a_nxt_ok
                                       && ({1'b0, p1_a_off} + PORT_A_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [2:0]            p1_a_head_n   = p1_a_rem[2:0];
    wire [(PORT_A_W/32)-1:0] p1_a_we_tail = p1_a_we >> p1_a_head_n;
    wire [PORT_A_W-1:0]      p1_a_wd_tail = p1_a_wdata >> {p1_a_head_n, 5'd0};

    // ─── Partition 0 Port B address decode & straddle ───
    wire [BANK_OFF_W-1:0] p0_b_off      = p0_b_addr[BANK_OFF_W-1:0];
    wire [3:0]            p0_b_lbank    = {{(4-LBANK_W){1'b0}}, p0_b_addr[ADDR_W-1:BANK_OFF_W]};
    wire                  p0_b_valid    = (p0_b_lbank < p0_banks);
    wire                  p0_b_nxt_ok   = ((p0_b_lbank + 4'd1) < p0_banks);
    wire [3:0]            p0_b_phys     = p0_b_lbank;
    wire [3:0]            p0_b_phys_nxt = p0_b_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p0_b_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p0_b_off};
    wire                  p0_b_wide_op  = (!p0_b_we) || (p0_b_wmask != {BEAT_BYTES{1'b0}});
    wire                  p0_b_straddle = p0_b_en && p0_b_wide_op && p0_b_valid && p0_b_nxt_ok
                                       && ({1'b0, p0_b_off} + BEAT_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [3:0]            p0_b_head_n   = p0_b_rem[3:0]; // 1..15 when straddling
    wire [5:0]            p0_b_head_by  = {p0_b_head_n, 2'd0};
    wire [8:0]            p0_b_head_bi  = {p0_b_head_n, 5'd0};
    wire [BEAT_BYTES-1:0] p0_b_wm_head  = p0_b_straddle
                                        ? (p0_b_wmask & ((64'h1 << p0_b_head_by) - 64'd1))
                                        : p0_b_wmask;
    wire [BEAT_BYTES-1:0] p0_b_wm_tail  = p0_b_wmask >> p0_b_head_by;
    wire [BEAT_W-1:0]     p0_b_wd_tail  = p0_b_wdata_wide >> p0_b_head_bi;

    // ─── Partition 1 Port B address decode & straddle ───
    wire [BANK_OFF_W-1:0] p1_b_off      = p1_b_addr[BANK_OFF_W-1:0];
    wire [3:0]            p1_b_lbank    = {{(4-LBANK_W){1'b0}}, p1_b_addr[ADDR_W-1:BANK_OFF_W]};
    wire                  p1_b_valid    = (p1_b_lbank < p1_banks);
    wire                  p1_b_nxt_ok   = ((p1_b_lbank + 4'd1) < p1_banks);
    wire [3:0]            p1_b_phys     = p0_banks + p1_b_lbank;
    wire [3:0]            p1_b_phys_nxt = p0_banks + p1_b_lbank + 4'd1;
    wire [BANK_OFF_W:0]   p1_b_rem      = BANK_DEPTH[BANK_OFF_W:0] - {1'b0, p1_b_off};
    wire                  p1_b_wide_op  = (!p1_b_we) || (p1_b_wmask != {BEAT_BYTES{1'b0}});
    wire                  p1_b_straddle = p1_b_en && p1_b_wide_op && p1_b_valid && p1_b_nxt_ok
                                       && ({1'b0, p1_b_off} + BEAT_WORDS[BANK_OFF_W:0]
                                           > BANK_DEPTH[BANK_OFF_W:0]);
    wire [3:0]            p1_b_head_n   = p1_b_rem[3:0];
    wire [5:0]            p1_b_head_by  = {p1_b_head_n, 2'd0};
    wire [8:0]            p1_b_head_bi  = {p1_b_head_n, 5'd0};
    wire [BEAT_BYTES-1:0] p1_b_wm_head  = p1_b_straddle
                                        ? (p1_b_wmask & ((64'h1 << p1_b_head_by) - 64'd1))
                                        : p1_b_wmask;
    wire [BEAT_BYTES-1:0] p1_b_wm_tail  = p1_b_wmask >> p1_b_head_by;
    wire [BEAT_W-1:0]     p1_b_wd_tail  = p1_b_wdata_wide >> p1_b_head_bi;

    // ─── Per-bank physical signals ───
    wire [31:0]         bank_a_rdata [0:NUM_BANKS-1];
    wire [BEAT_W-1:0]   bank_b_rdata [0:NUM_BANKS-1];

    genvar bk;
    generate
        for (bk = 0; bk < NUM_BANKS; bk = bk + 1) begin : gen_bank
            localparam [3:0] BK_IDX = bk[3:0];

            wire bk_in_p0 = (BK_IDX < p0_banks);

            // Port A routing (disjoint p0 vs p1 ownership)
            wire a_is_p0_pri = bk_in_p0  && p0_a_en && p0_a_valid && (p0_a_phys == BK_IDX);
            wire a_is_p0_sec = bk_in_p0  && p0_a_straddle && (p0_a_phys_nxt == BK_IDX);
            wire a_is_p1_pri = !bk_in_p0 && p1_a_en && p1_a_valid && (p1_a_phys == BK_IDX);
            wire a_is_p1_sec = !bk_in_p0 && p1_a_straddle && (p1_a_phys_nxt == BK_IDX);

            wire                     bk_a_en    = a_is_p0_pri || a_is_p0_sec || a_is_p1_pri || a_is_p1_sec;
            wire [(PORT_A_W/32)-1:0] bk_a_we    = a_is_p0_pri ? p0_a_we
                                                : a_is_p0_sec ? p0_a_we_tail
                                                : a_is_p1_pri ? p1_a_we
                                                : a_is_p1_sec ? p1_a_we_tail
                                                : {(PORT_A_W/32){1'b0}};
            wire [BANK_OFF_W-1:0]    bk_a_addr  = a_is_p0_pri ? p0_a_off
                                                : a_is_p1_pri ? p1_a_off
                                                : {BANK_OFF_W{1'b0}};
            wire [PORT_A_W-1:0]      bk_a_wdata = a_is_p0_pri ? p0_a_wdata
                                                : a_is_p0_sec ? p0_a_wd_tail
                                                : a_is_p1_pri ? p1_a_wdata
                                                : p1_a_wd_tail;

            // Port B routing (disjoint p0 vs p1 ownership)
            wire b_is_p0_pri = bk_in_p0  && p0_b_en && p0_b_valid && (p0_b_phys == BK_IDX);
            wire b_is_p0_sec = bk_in_p0  && p0_b_straddle && (p0_b_phys_nxt == BK_IDX);
            wire b_is_p1_pri = !bk_in_p0 && p1_b_en && p1_b_valid && (p1_b_phys == BK_IDX);
            wire b_is_p1_sec = !bk_in_p0 && p1_b_straddle && (p1_b_phys_nxt == BK_IDX);

            wire                  bk_b_en     = b_is_p0_pri || b_is_p0_sec || b_is_p1_pri || b_is_p1_sec;
            wire                  bk_b_we     = b_is_p0_pri ? p0_b_we
                                              : b_is_p1_pri ? p1_b_we
                                              : 1'b0;
            wire [BANK_OFF_W-1:0] bk_b_addr   = b_is_p0_pri ? p0_b_off
                                              : b_is_p1_pri ? p1_b_off
                                              : {BANK_OFF_W{1'b0}};
            wire [31:0]           bk_b_wdata  = bk_in_p0 ? p0_b_wdata : p1_b_wdata;
            wire [BEAT_BYTES-1:0] bk_b_wmask  = b_is_p0_pri ? p0_b_wm_head
                                              : b_is_p0_sec ? p0_b_wm_tail
                                              : b_is_p1_pri ? p1_b_wm_head
                                              : b_is_p1_sec ? p1_b_wm_tail
                                              : {BEAT_BYTES{1'b0}};
            wire [BEAT_W-1:0]     bk_b_wdwide = b_is_p0_pri ? p0_b_wdata_wide
                                              : b_is_p0_sec ? p0_b_wd_tail
                                              : b_is_p1_pri ? p1_b_wdata_wide
                                              : p1_b_wd_tail;

            npu_sram_wide #(
                .DEPTH    (BANK_DEPTH),
                .BEAT_W   (BEAT_W),
                .PORT_A_W (PORT_A_W)
            ) u_bank (
                .clk          (clk),
                .a_en         (bk_a_en),
                .a_we         (bk_a_we),
                .a_addr       (bk_a_addr),
                .a_wdata      (bk_a_wdata),
                .a_rdata      (bank_a_rdata[bk]),
                .b_en         (bk_b_en),
                .b_we         (bk_b_we),
                .b_addr       (bk_b_addr),
                .b_wdata      (bk_b_wdata),
                .b_wmask      (bk_b_wmask),
                .b_wdata_wide (bk_b_wdwide),
                .b_rdata      (bank_b_rdata[bk])
            );
        end
    endgenerate

    // ─── 1-cycle synchronous read mux tracking (matches npu_sram_wide) ───
    reg        r_p0_a_valid, r_p1_a_valid;
    reg [3:0]  r_p0_a_phys,  r_p1_a_phys;

    reg        r_p0_b_valid,    r_p1_b_valid;
    reg [3:0]  r_p0_b_phys,     r_p1_b_phys;
    reg [3:0]  r_p0_b_phys_nxt, r_p1_b_phys_nxt;
    reg        r_p0_b_straddle, r_p1_b_straddle;
    reg [3:0]  r_p0_b_head_n,   r_p1_b_head_n;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_p0_a_valid    <= 1'b0;
            r_p0_a_phys     <= 4'd0;
            r_p1_a_valid    <= 1'b0;
            r_p1_a_phys     <= 4'd0;
            r_p0_b_valid    <= 1'b0;
            r_p0_b_phys     <= 4'd0;
            r_p0_b_phys_nxt <= 4'd0;
            r_p0_b_straddle <= 1'b0;
            r_p0_b_head_n   <= 4'd0;
            r_p1_b_valid    <= 1'b0;
            r_p1_b_phys     <= 4'd0;
            r_p1_b_phys_nxt <= 4'd0;
            r_p1_b_straddle <= 1'b0;
            r_p1_b_head_n   <= 4'd0;
        end else begin
            if (p0_a_en) begin
                r_p0_a_valid <= p0_a_valid;
                r_p0_a_phys  <= p0_a_phys;
            end
            if (p1_a_en) begin
                r_p1_a_valid <= p1_a_valid;
                r_p1_a_phys  <= p1_a_phys;
            end
            if (p0_b_en) begin
                r_p0_b_valid    <= p0_b_valid;
                r_p0_b_phys     <= p0_b_phys;
                r_p0_b_phys_nxt <= p0_b_phys_nxt;
                r_p0_b_straddle <= p0_b_straddle;
                r_p0_b_head_n   <= p0_b_head_n;
            end
            if (p1_b_en) begin
                r_p1_b_valid    <= p1_b_valid;
                r_p1_b_phys     <= p1_b_phys;
                r_p1_b_phys_nxt <= p1_b_phys_nxt;
                r_p1_b_straddle <= p1_b_straddle;
                r_p1_b_head_n   <= p1_b_head_n;
            end
        end
    end

    // Helper muxes across physical banks
    reg [31:0]       p0_a_rmux, p1_a_rmux;
    reg [BEAT_W-1:0] p0_b_pri_rmux, p0_b_sec_rmux;
    reg [BEAT_W-1:0] p1_b_pri_rmux, p1_b_sec_rmux;

    integer mi;
    always @(*) begin
        p0_a_rmux     = 32'd0;
        p1_a_rmux     = 32'd0;
        p0_b_pri_rmux = {BEAT_W{1'b0}};
        p0_b_sec_rmux = {BEAT_W{1'b0}};
        p1_b_pri_rmux = {BEAT_W{1'b0}};
        p1_b_sec_rmux = {BEAT_W{1'b0}};
        for (mi = 0; mi < NUM_BANKS; mi = mi + 1) begin
            if (r_p0_a_phys     == mi[3:0]) p0_a_rmux     = bank_a_rdata[mi];
            if (r_p1_a_phys     == mi[3:0]) p1_a_rmux     = bank_a_rdata[mi];
            if (r_p0_b_phys     == mi[3:0]) p0_b_pri_rmux = bank_b_rdata[mi];
            if (r_p0_b_phys_nxt == mi[3:0]) p0_b_sec_rmux = bank_b_rdata[mi];
            if (r_p1_b_phys     == mi[3:0]) p1_b_pri_rmux = bank_b_rdata[mi];
            if (r_p1_b_phys_nxt == mi[3:0]) p1_b_sec_rmux = bank_b_rdata[mi];
        end
    end

    assign p0_a_rdata = r_p0_a_valid ? p0_a_rmux : 32'd0;
    assign p1_a_rdata = r_p1_a_valid ? p1_a_rmux : 32'd0;

    // Word-level merge on straddled 512-bit Port B read
    reg [BEAT_W-1:0] p0_b_merged, p1_b_merged;
    wire [BEAT_W-1:0] p0_b_sec_shifted = p0_b_sec_rmux << {r_p0_b_head_n, 5'd0};
    wire [BEAT_W-1:0] p1_b_sec_shifted = p1_b_sec_rmux << {r_p1_b_head_n, 5'd0};

    integer wi;
    always @(*) begin
        for (wi = 0; wi < BEAT_WORDS; wi = wi + 1) begin
            if (!r_p0_b_valid)
                p0_b_merged[32*wi +: 32] = 32'd0;
            else if (r_p0_b_straddle && (wi[3:0] >= r_p0_b_head_n))
                p0_b_merged[32*wi +: 32] = p0_b_sec_shifted[32*wi +: 32];
            else
                p0_b_merged[32*wi +: 32] = p0_b_pri_rmux[32*wi +: 32];

            if (!r_p1_b_valid)
                p1_b_merged[32*wi +: 32] = 32'd0;
            else if (r_p1_b_straddle && (wi[3:0] >= r_p1_b_head_n))
                p1_b_merged[32*wi +: 32] = p1_b_sec_shifted[32*wi +: 32];
            else
                p1_b_merged[32*wi +: 32] = p1_b_pri_rmux[32*wi +: 32];
        end
    end

    assign p0_b_rdata = p0_b_merged;
    assign p1_b_rdata = p1_b_merged;

endmodule
