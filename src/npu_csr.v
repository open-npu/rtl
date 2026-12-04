// Open-NPU RTL — CSR Register File (Wishbone Slave)
// SPDX-License-Identifier: Apache-2.0
//
// Wishbone B4 single-cycle slave implementing the full register map:
//   Group 0 (0x000-0x03F): Control & Status
//   Group 1 (0x040-0x0FF): Layer parameters
//   Group 2 (0x100-0x17F): DMA configuration
//   Group 3 (0x180-0x1FF): Post-processing configuration
//   Group 4 (0x200-0x3FF): LUT data (256 entries)
//
// Access types: RW, RO, W1C, self-clearing

`include "npu_defines.vh"

module npu_csr #(
    parameter ADDR_W    = 12,   // Internal address width (4KB space)
    parameter DATA_W    = 32,   // Data bus width
    parameter ARRAY_SZ  = `ARRAY_SIZE,
    parameter SPAD_KB_P = `SPAD_KB,
    parameter PARAM_DEPTH_P = `PARAM_DEPTH_W,
    // Version info (V1.0.0)
    parameter VERSION_MAJOR = 8'd1,
    parameter VERSION_MINOR = 8'd0,
    parameter VERSION_PATCH = 8'd0,
    // Hardware config
    parameter HAS_INT16     = 1,
    parameter HAS_LUT       = 0,
    parameter HAS_IPU       = 0,
    parameter DMA_BUS_W_P   = `DMA_BUS_WIDTH,
    parameter DMA_PROTO_P   = `DMA_BUS_PROTO
)(
    input  wire                 clk,
    input  wire                 rst_n,

    // ─── Wishbone Slave Interface ───
    input  wire                 wb_cyc_i,
    input  wire                 wb_stb_i,
    input  wire                 wb_we_i,
    input  wire [ADDR_W-1:0]   wb_adr_i,
    input  wire [DATA_W-1:0]   wb_dat_i,
    input  wire [3:0]          wb_sel_i,
    output reg  [DATA_W-1:0]   wb_dat_o,
    output reg                  wb_ack_o,

    // ─── Hardware Status Inputs (from other modules) ───
    input  wire                 hw_busy,        // NPU compute busy
    input  wire                 hw_dma_busy,    // DMA busy
    input  wire                 hw_done,        // Layer done pulse (1 clk)
    input  wire                 hw_error,       // Error pulse (1 clk)
    input  wire                 hw_dma_done,    // DMA done pulse (1 clk)
    input  wire [3:0]          hw_error_code,  // Error code from hardware
    input  wire [7:0]          hw_curr_layer,  // Current layer number
    input  wire [31:0]         hw_perf_cnt,    // Cycle counter
    input  wire [31:0]         hw_mac_cnt,     // MAC counter
    input  wire [31:0]         hw_perf_dma_cnt,
    input  wire [31:0]         hw_perf_compute_cnt,
    input  wire [31:0]         hw_perf_overlap_cnt,
    input  wire [31:0]         hw_perf_st_mac_cnt,     // 0x1A0: row/dw MAC issue
    input  wire [31:0]         hw_perf_st_wait_cnt,    // 0x1A4: waiting on gather / weights / DB
    input  wire [31:0]         hw_perf_st_wb_cnt,      // 0x1A8: PPU + writeback
    input  wire [31:0]         hw_perf_st_pool_cnt,    // 0x1AC: pooling datapath
    input  wire [31:0]         hw_perf_st_add_cnt,     // 0x1B0: elementwise add
    input  wire [31:0]         hw_perf_st_rsz_cnt,     // 0x1B4: resize
    input  wire [31:0]         hw_perf_st_cfg_cnt,     // 0x1B8: setup / layer and tile boundaries
    input  wire [31:0]         hw_perf_st_oth_cnt,     // 0x1BC: everything else
    input  wire [31:0]         hw_perf_wait_act_cnt,   // 0x1C0: waiting on activation data
    input  wire [31:0]         hw_perf_wait_wgt_cnt,   // 0x1C4: waiting on weights
    input  wire [31:0]         hw_perf_wait_db_cnt,    // 0x1C8: waiting on tile handshake
    input  wire [31:0]         hw_perf_mac_idle_cnt,   // 0x1CC: MAC state, no MAC issued
    input  wire [31:0]         hw_perf_wait_store_cnt, // 0x1D0: ... of which DDR writeback
    input  wire                hw_next_param_ready,
    input  wire                hw_super_slot_en,
    input  wire [1:0]          hw_super_slot,

    // ─── Control Outputs (to other modules) ───
    output wire                 ctrl_start,     // START pulse
    output wire                 ctrl_abort,     // ABORT pulse
    output wire                 ctrl_soft_rst,  // Soft reset pulse
    output wire                 ctrl_auto_next, // AUTO_NEXT mode
    output wire                 ctrl_super_req, // Super-block request
    output wire                 ctrl_super_has_add, // 4-slot super-block includes trailing Eltwise Add
    output wire                 ctrl_super_stream_param, // Stream per-stage params into PARAM[0]
    output wire [1:0]           ctrl_super_slot,
    output wire                 ctrl_super_slot_valid,

    // ─── Layer Count Output ───
    output wire [7:0]           reg_layer_count, // Total layer count for auto-next

    // ─── Interrupt Output ───
    output wire                 irq_o,

    // ─── Layer Parameter Outputs ───
    output wire [DATA_W-1:0]   reg_layer_mode,
    output wire [DATA_W-1:0]   reg_in_dim_hw,
    output wire [DATA_W-1:0]   reg_in_dim_c,
    output wire [DATA_W-1:0]   reg_out_dim_hw,
    output wire [DATA_W-1:0]   reg_out_dim_c,
    output wire [DATA_W-1:0]   reg_kernel_size,
    output wire [DATA_W-1:0]   reg_stride,
    output wire [DATA_W-1:0]   reg_padding,
    output wire [DATA_W-1:0]   reg_pool_cfg,
    output wire [DATA_W-1:0]   reg_resize_cfg,
    output wire [DATA_W-1:0]   reg_deconv_cfg,
    output wire [DATA_W-1:0]   reg_concat_cfg,
    output wire [DATA_W-1:0]   reg_tile_cfg,
    output wire [DATA_W-1:0]   reg_tile_count,
    output wire [DATA_W-1:0]   reg_sram_base,

    // ─── DMA Config Outputs ───
    output wire [DATA_W-1:0]   reg_dma_in_addr,
    output wire [DATA_W-1:0]   reg_dma_out_addr,
    output wire [DATA_W-1:0]   reg_dma_wgt_addr,
    output wire [DATA_W-1:0]   reg_dma_param_addr,
    output wire [DATA_W-1:0]   reg_dma_in_stride,
    output wire [DATA_W-1:0]   reg_dma_out_stride,
    output wire [DATA_W-1:0]   reg_dma_ctrl,
    output wire [DATA_W-1:0]   reg_dma_add_b_addr,
    output wire [DATA_W-1:0]   reg_dma_add_param_addr,
    output wire [DATA_W-1:0]   reg_dma_in_size,
    output wire [DATA_W-1:0]   reg_dma_wgt_size,
    output wire [DATA_W-1:0]   reg_dma_out_size,
    output wire [DATA_W-1:0]   reg_dma_tile_in_size,
    output wire [DATA_W-1:0]   reg_dma_tile_out_size,
    output wire [DATA_W-1:0]   reg_dma_store_mode,
    output wire [DATA_W-1:0]   reg_dma_row_cfg,
    output wire [DATA_W-1:0]   reg_dma_wgt_per_oc,
    output wire [DATA_W-1:0]   reg_wgt_layout,
    output wire [DATA_W-1:0]   reg_tile_in_hw,
    output wire [DATA_W-1:0]   reg_next_param_addr,
    output wire [DATA_W-1:0]   reg_next_param_cfg,
    output wire [DATA_W-1:0]   reg_param_bank_ctrl,
    output wire [DATA_W-1:0]   reg_wgt_sram_base,
    output wire [DATA_W-1:0]   reg_param_sram_base,

    // ─── Post-Processing Config Outputs ───
    output wire [DATA_W-1:0]   reg_post_ctrl,
    output wire [DATA_W-1:0]   reg_post_param_addr,
    output wire [DATA_W-1:0]   reg_post_param_count,
    output wire [DATA_W-1:0]   reg_post_clamp,
    output wire [DATA_W-1:0]   reg_post_act_cfg,
    output wire [DATA_W-1:0]   reg_post_add_param_addr,
    output wire [DATA_W-1:0]   reg_post_add_input_addr,
    output wire [DATA_W-1:0]   reg_post_add_stride,

    // ─── Offline Precomputed Geometry / Stride / Scale Outputs ───
    output wire [DATA_W-1:0]   reg_kernel_eff,
    output wire [DATA_W-1:0]   reg_kernel_vol,
    output wire [DATA_W-1:0]   reg_k_depth,
    output wire [DATA_W-1:0]   reg_in_hw_elems,
    output wire [DATA_W-1:0]   reg_in_total_words,
    output wire [DATA_W-1:0]   reg_tile_tail_hw,
    output wire [DATA_W-1:0]   reg_tile_vol_00,
    output wire [DATA_W-1:0]   reg_tile_vol_01,
    output wire [DATA_W-1:0]   reg_tile_vol_10,
    output wire [DATA_W-1:0]   reg_tile_vol_11,
    output wire [DATA_W-1:0]   reg_ctrl_load_cfg,
    output wire [DATA_W-1:0]   reg_ctrl_2d_xfer_0,
    output wire [DATA_W-1:0]   reg_ctrl_2d_xfer_1,
    output wire [DATA_W-1:0]   reg_ctrl_in_stride_b,
    output wire [DATA_W-1:0]   reg_ctrl_out_stride_b,
    output wire [DATA_W-1:0]   reg_ctrl_in_first_y,
    output wire [DATA_W-1:0]   reg_ctrl_in_step_y,
    output wire [DATA_W-1:0]   reg_ctrl_in_first_x,
    output wire [DATA_W-1:0]   reg_ctrl_in_step_x,
    output wire [DATA_W-1:0]   reg_ctrl_out_step_y,
    output wire [DATA_W-1:0]   reg_ctrl_out_step_x,
    output wire [DATA_W-1:0]   reg_ctrl_out_row_w,
    output wire [DATA_W-1:0]   reg_ctrl_out_xfer_0,
    output wire [DATA_W-1:0]   reg_ctrl_out_xfer_1,
    output wire [DATA_W-1:0]   reg_ctrl_last_wgt_w,
    output wire [DATA_W-1:0]   reg_ctrl_gm_xfer,
    output wire [DATA_W-1:0]   reg_pool_recip,
    output wire [DATA_W-1:0]   reg_rsz_scale_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_scale_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_scale_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_scale_w_hi,
    output wire [DATA_W-1:0]   reg_rsz_tstep_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_tstep_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_tstep_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_tstep_w_hi,
    output wire [DATA_W-1:0]   reg_rsz_cstep_h_lo,
    output wire [DATA_W-1:0]   reg_rsz_cstep_h_hi,
    output wire [DATA_W-1:0]   reg_rsz_cstep_w_lo,
    output wire [DATA_W-1:0]   reg_rsz_cstep_w_hi,
    output wire [DATA_W-1:0]   reg_super_in_xfer_0,
    output wire [DATA_W-1:0]   reg_super_in_xfer_1,
    output wire [DATA_W-1:0]   reg_super_in_row_w,
    output wire [DATA_W-1:0]   reg_super_in_col_w,

    // ─── Hardware Command Queue Interface ───
    input  wire                cmdq_csr_we,
    input  wire [ADDR_W-1:0]   cmdq_csr_addr,
    input  wire [DATA_W-1:0]   cmdq_csr_wdata,
    input  wire                cmdq_busy,
    input  wire                cmdq_done,
    input  wire                cmdq_error,
    input  wire                cmdq_done_pulse,
    input  wire [15:0]         cmdq_steps_done,
    input  wire                cmdq_addr_upd_en,
    input  wire [DATA_W-1:0]   cmdq_addr_upd,
    output wire                cmdq_start,
    output wire                cmdq_step_en,
    output wire                cmdq_state_rst,
    output wire [DATA_W-1:0]   reg_cmdq_addr
);

    // ─── Internal address decoding ───
    wire valid_access = wb_cyc_i & wb_stb_i;
    wire [ADDR_W-1:0] addr = wb_adr_i;
    wire wb_req_ready = valid_access && !wb_ack_o && !(cmdq_csr_we && wb_we_i);
    wire wr_fire      = cmdq_csr_we || (wb_req_ready && wb_we_i);
    wire [ADDR_W-1:0] wr_addr = cmdq_csr_we ? cmdq_csr_addr  : addr;
    wire [DATA_W-1:0] wr_data = cmdq_csr_we ? cmdq_csr_wdata : wb_dat_i;

    // ─── Group 0: Control & Status Registers ───
    reg [DATA_W-1:0] r_ctrl;           // 0x000 — self-clearing bits
    reg [DATA_W-1:0] r_layer_count;   // 0x030 — total layer count for auto-next
    reg [DATA_W-1:0] r_irq_en;        // 0x008
    reg [DATA_W-1:0] r_irq_status;    // 0x00C — W1C

    // ─── Group 1: Layer Parameters ───
    reg [DATA_W-1:0] r_layer_mode;    // 0x040
    reg [DATA_W-1:0] r_in_dim_hw;     // 0x044
    reg [DATA_W-1:0] r_in_dim_c;      // 0x048
    reg [DATA_W-1:0] r_out_dim_hw;    // 0x04C
    reg [DATA_W-1:0] r_out_dim_c;     // 0x050
    reg [DATA_W-1:0] r_kernel_size;   // 0x054
    reg [DATA_W-1:0] r_stride;        // 0x058
    reg [DATA_W-1:0] r_padding;       // 0x05C
    reg [DATA_W-1:0] r_pool_cfg;      // 0x060
    reg [DATA_W-1:0] r_resize_cfg;    // 0x064
    reg [DATA_W-1:0] r_deconv_cfg;    // 0x068
    reg [DATA_W-1:0] r_concat_cfg;    // 0x06C
    reg [DATA_W-1:0] r_tile_cfg;      // 0x070
    reg [DATA_W-1:0] r_tile_count;    // 0x074
    reg [DATA_W-1:0] r_sram_base;    // 0x078 — act_base[12:0], out_base[28:16]

    // ─── Group 2: DMA Configuration ───
    reg [DATA_W-1:0] r_dma_in_addr;   // 0x100
    reg [DATA_W-1:0] r_dma_out_addr;  // 0x104
    reg [DATA_W-1:0] r_dma_wgt_addr;  // 0x108
    reg [DATA_W-1:0] r_dma_param_addr;// 0x10C (dual-mapped w/ 0x184)
    reg [DATA_W-1:0] r_dma_in_stride; // 0x110
    reg [DATA_W-1:0] r_dma_out_stride;// 0x114
    reg [DATA_W-1:0] r_tile_in_hw;    // 0x13C: [31:16]=tile_in_h, [15:0]=tile_in_w
    reg [DATA_W-1:0] r_dma_ctrl;      // 0x118
    reg [DATA_W-1:0] r_dma_add_b_addr;// 0x120 (dual-mapped w/ 0x198)
    reg [DATA_W-1:0] r_dma_add_param; // 0x124 (dual-mapped w/ 0x194)
    reg [DATA_W-1:0] r_dma_in_size;   // 0x128
    reg [DATA_W-1:0] r_dma_wgt_size;  // 0x12C
    reg [DATA_W-1:0] r_dma_out_size;  // 0x130
    reg [DATA_W-1:0] r_dma_tile_in_size; // 0x134 — per-tile input size (bytes), for DB_EN tiled layers
    reg [DATA_W-1:0] r_dma_tile_out_size; // 0x138 — per-tile output size (bytes), for per-tile store
    reg [DATA_W-1:0] r_dma_store_mode;  // 0x140 — bit[0]=PER_TILE_STORE_EN
    reg [DATA_W-1:0] r_dma_row_cfg;     // 0x144 — [31:16]=row_count, [15:0]=row_len (2D DMA)
    reg [DATA_W-1:0] r_dma_wgt_per_oc; // 0x148 — per-oc_group weight words (for large models)
    reg [DATA_W-1:0] r_wgt_layout;     // 0x14C — bit[0]: 0=OC-major, 1=K-major (64-lane row)
    reg [DATA_W-1:0] r_next_param_addr;// 0x150 — next layer param DDR address
    reg [DATA_W-1:0] r_next_param_cfg;// 0x154 — bit31 enable, [15:0] words
    reg [DATA_W-1:0] r_param_bank_ctrl;// 0x158 — current bank/preloaded/next bank
    // 0x160 SUPER_CTRL: bit0=request, [2:1]=START slot, [9:8]=window slot.
    // The request is deliberately rejected by npu_ctrl until the controller-
    // owned three-layer FSM exists.  Keeping the storage and mux isolated
    // behind bit0 lets firmware and verification land without changing any
    // legacy descriptor path.
    reg [DATA_W-1:0] r_super_ctrl;
    reg [1:0]        r_super_active_slot;
    reg              r_super_frozen;
    reg [DATA_W-1:0] r_cmdq_addr;     // 0x1E4
    reg [DATA_W-1:0] r_cmdq_ctrl;     // 0x1E8 ([0]=start pulse, [1]=step_en, [2]=state_rst pulse)
    // Freeze on the bus acceptance edge, not one cycle later when r_ctrl[0]
    // becomes visible as ctrl_start. This closes the first legal Wishbone
    // write slot after START against descriptor/window selection mutation.
    wire super_start_accept = wr_fire
                            && (wr_addr == 12'h000) && wr_data[0]
                            && r_super_ctrl[0];
    // 0x400-0x4FF: selected descriptor window (44 implemented words, 4 slots).
    // Slots 0..2 hold Conv1x1 -> DW3x3 -> Conv1x1; slot 3 holds optional residual Add.
    // Split into four 1D slot banks so synthesis uses a 4:1 slot mux instead
    // of multiplying the slot index by non-power-of-two stride 44 on every port.
    reg [DATA_W-1:0] r_super_desc0 [0:43];
    reg [DATA_W-1:0] r_super_desc1 [0:43];
    reg [DATA_W-1:0] r_super_desc2 [0:43];
    reg [DATA_W-1:0] r_super_desc3 [0:43];

    // ─── Group 3: Post-Processing Configuration ───
    reg [DATA_W-1:0] r_post_ctrl;     // 0x180
    // r_dma_param_addr serves as POST_PARAM_ADDR (0x184) — dual-mapped
    reg [DATA_W-1:0] r_post_param_count; // 0x188
    reg [DATA_W-1:0] r_post_clamp;    // 0x18C
    reg [DATA_W-1:0] r_post_act_cfg;  // 0x190
    // r_dma_add_param serves as POST_ADD_PARAM_ADDR (0x194) — dual-mapped
    // r_dma_add_b_addr serves as POST_ADD_INPUT_ADDR (0x198) — dual-mapped
    reg [DATA_W-1:0] r_post_add_stride; // 0x19C

    // ─── Offline Precomputed Geometry / Stride / Scale Registers ───
    reg [DATA_W-1:0] r_kernel_eff;      // 0x07C: [31:16]=kw_eff, [15:0]=kh_eff
    reg [DATA_W-1:0] r_kernel_vol;      // 0x080: [31:16]=pad_left_words, [15:0]=ntap
    reg [DATA_W-1:0] r_k_depth;         // 0x084: kh * kw * in_c
    reg [DATA_W-1:0] r_in_hw_elems;     // 0x088: in_h * in_w
    reg [DATA_W-1:0] r_in_total_words;  // 0x08C: (in_h * in_w * in_c * eb) >> 2
    reg [DATA_W-1:0] r_tile_tail_hw;    // 0x090: [31:16]=last_tile_w, [15:0]=last_tile_h
    reg [DATA_W-1:0] r_tile_vol_00;     // 0x094: interior tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_01;     // 0x098: right-edge tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_10;     // 0x09C: bottom-edge tile pixels / elements
    reg [DATA_W-1:0] r_tile_vol_11;     // 0x0A0: bottom-right tile pixels / elements
    reg [DATA_W-1:0] r_ctrl_load_cfg;   // 0x0A4: [31:16]=pad_top_sram_words, [15:0]=load_row_words
    reg [DATA_W-1:0] r_ctrl_2d_xfer_0;  // 0x0A8: [31:16]=xfer_top_mid, [15:0]=xfer_top_left
    reg [DATA_W-1:0] r_ctrl_2d_xfer_1;  // 0x0AC: [31:16]=xfer_mid_mid, [15:0]=xfer_mid_left
    reg [DATA_W-1:0] r_ctrl_in_stride_b;// 0x0B0: in_w * in_c * eb
    reg [DATA_W-1:0] r_ctrl_out_stride_b;// 0x0B4: out_w * out_c * eb
    reg [DATA_W-1:0] r_ctrl_in_first_y; // 0x0B8: byte offset for ty==1 in 2D load
    reg [DATA_W-1:0] r_ctrl_in_step_y;  // 0x0BC: byte step for ty->ty+1 (ty>=1)
    reg [DATA_W-1:0] r_ctrl_in_first_x; // 0x0C0: byte offset for tx==1 in 2D load
    reg [DATA_W-1:0] r_ctrl_in_step_x;  // 0x0C4: byte step for tx->tx+1 (tx>=1)
    reg [DATA_W-1:0] r_ctrl_out_step_y; // 0x0C8: tile_h * nhwc_out_row_bytes
    reg [DATA_W-1:0] r_ctrl_out_step_x; // 0x0CC: tile_w * out_c * eb
    reg [DATA_W-1:0] r_ctrl_out_row_w;  // 0x0D0: [31:16]=last_out_row_words, [15:0]=pad_out_row_words
    reg [DATA_W-1:0] r_ctrl_out_xfer_0; // 0x0D4: [31:16]=out_words_01, [15:0]=out_words_00
    reg [DATA_W-1:0] r_ctrl_out_xfer_1; // 0x0D8: [31:16]=out_words_11, [15:0]=out_words_10
    reg [DATA_W-1:0] r_ctrl_last_wgt_w; // 0x0DC: final OC-group dense weight words
    reg [DATA_W-1:0] r_ctrl_gm_xfer;    // 0x0E0: [31:16]=gm_last_xfer_1, [15:0]=gm_last_xfer_0
    reg [DATA_W-1:0] r_pool_recip;      // 0x0E4: Q32 reciprocal for AvgPool window
    reg [DATA_W-1:0] r_rsz_scale_h_lo;  // 0x0E8
    reg [DATA_W-1:0] r_rsz_scale_h_hi;  // 0x0EC
    reg [DATA_W-1:0] r_rsz_scale_w_lo;  // 0x0F0
    reg [DATA_W-1:0] r_rsz_scale_w_hi;  // 0x0F4
    reg [DATA_W-1:0] r_rsz_tstep_h_lo;  // 0x0F8
    reg [DATA_W-1:0] r_rsz_tstep_h_hi;  // 0x0FC
    reg [DATA_W-1:0] r_rsz_tstep_w_lo;  // 0x168
    reg [DATA_W-1:0] r_rsz_tstep_w_hi;  // 0x16C
    reg [DATA_W-1:0] r_rsz_cstep_h_lo;  // 0x170
    reg [DATA_W-1:0] r_rsz_cstep_h_hi;  // 0x174
    reg [DATA_W-1:0] r_rsz_cstep_w_lo;  // 0x178
    reg [DATA_W-1:0] r_rsz_cstep_w_hi;  // 0x17C
    reg [DATA_W-1:0] r_super_in_xfer_0; // 0x1D4
    reg [DATA_W-1:0] r_super_in_xfer_1; // 0x1D8
    reg [DATA_W-1:0] r_super_in_row_w;  // 0x1DC
    reg [DATA_W-1:0] r_super_in_col_w;  // 0x1E0

    // ─── Read-Only Hardware Config ───
    wire [DATA_W-1:0] hw_version = {8'd0, VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH};

    // Compute log2 of DW_CHANNELS
    // DW_CHANNELS = ARRAY_SZ, so log2 depends on ARRAY_SZ
    function [3:0] clog2_val;
        input [7:0] v;
        integer i;
        begin
            clog2_val = 0;
            for (i = 0; i < 8; i = i + 1)
                if (v > (1 << i))
                    clog2_val = i[3:0] + 1;
        end
    endfunction

    wire [3:0] dw_ch_log2 = clog2_val(ARRAY_SZ[7:0]);
    wire [1:0] dma_bw_enc = (DMA_BUS_W_P == 128) ? 2'd2 :
                            (DMA_BUS_W_P == 64)  ? 2'd1 : 2'd0;
    wire [DATA_W-1:0] hw_config = {
        2'd0,                            // [31:30] reserved
        DMA_PROTO_P[0],                  // [29]    0=Wishbone-B4, 1=AXI4
        dma_bw_enc,                      // [28:27] 0=32b, 1=64b, 2=128b
        HAS_IPU[0],                      // [26]
        HAS_LUT[0],                      // [25]
        HAS_INT16[0],                    // [24]
        SPAD_KB_P[7:0],                  // [23:16] SPAD_SIZE_KB
        dw_ch_log2,                      // [15:12]
        4'd1,                            // [11:8] one 64-lane MAC row
        8'd64                            // [7:0] dense MAC lanes (legacy ARRAY_SIZE field)
    };

    // Serial and vendor (hardcoded for open-source)
    wire [DATA_W-1:0] hw_serial_lo = 32'h0000_0001;
    wire [DATA_W-1:0] hw_serial_hi = 32'h0000_0000;
    wire [DATA_W-1:0] hw_vendor_id = {16'h0001, 16'h4F4E}; // Product=0x0001, Vendor="ON"

    // ─── DMA Status (directly from hw inputs) ───
    wire [DATA_W-1:0] dma_status = {16'd0, 8'd0, 5'd0, hw_dma_busy, hw_dma_busy, hw_dma_busy};
    localparam [15:0] PARAM_HALF_WORDS = PARAM_DEPTH_P / 2;

    // ─── IRQ generation ───
    // Set on pulse, clear on W1C write. During autonomous CMDQ execution,
    // suppress intermediate per-layer IRQ_DONE pulses and raise IRQ_DONE +
    // IRQ_CMDQ_DONE together when the command stream finishes (or yields).
    wire irq_done_set  = (hw_done && !cmdq_busy) || cmdq_done_pulse;
    wire irq_error_set = hw_error;
    wire irq_dma_set   = hw_dma_done;
    wire irq_cmdq_set  = cmdq_done_pulse;

    // IRQ output = any enabled & pending
    assign irq_o = |(r_irq_status & r_irq_en);

    // ─── Control outputs ───
    // Self-clearing: read as 0, pulse for 1 cycle on write
    assign ctrl_start     = r_ctrl[0];
    assign ctrl_abort     = r_ctrl[1];
    assign ctrl_soft_rst  = r_ctrl[2];
    assign ctrl_auto_next = r_ctrl[3];
    assign cmdq_start     = r_cmdq_ctrl[0];
    assign cmdq_step_en   = r_cmdq_ctrl[1];
    assign cmdq_state_rst = r_cmdq_ctrl[2];
    assign reg_cmdq_addr  = r_cmdq_addr;
    assign ctrl_super_req = r_super_ctrl[0];
    assign ctrl_super_has_add = r_super_ctrl[3];
    assign ctrl_super_stream_param = r_super_ctrl[4];
    assign ctrl_super_slot = (r_super_frozen && hw_super_slot_en)
                           ? hw_super_slot
                           : (r_super_frozen ? r_super_active_slot
                                             : r_super_ctrl[2:1]);
    assign ctrl_super_slot_valid = r_super_ctrl[3] ? 1'b1 : (ctrl_super_slot < 2'd3);
    assign reg_layer_count = r_layer_count[7:0];

    // ─── Register outputs ───
    wire super_mux = ctrl_super_req && ctrl_super_slot_valid;
    wire [DATA_W-1:0] super_desc_active [0:43];
    genvar sg_i;
    generate
        for (sg_i = 0; sg_i < 44; sg_i = sg_i + 1) begin : g_super_slot_mux
            assign super_desc_active[sg_i] =
                (ctrl_super_slot == 2'd0) ? r_super_desc0[sg_i] :
                (ctrl_super_slot == 2'd1) ? r_super_desc1[sg_i] :
                (ctrl_super_slot == 2'd2) ? r_super_desc2[sg_i] :
                                            r_super_desc3[sg_i];
        end
    endgenerate
    assign reg_layer_mode       = super_mux ? super_desc_active[0]  : r_layer_mode;
    assign reg_in_dim_hw        = super_mux ? super_desc_active[1]  : r_in_dim_hw;
    assign reg_in_dim_c         = super_mux ? super_desc_active[2]  : r_in_dim_c;
    assign reg_out_dim_hw       = super_mux ? super_desc_active[3]  : r_out_dim_hw;
    assign reg_out_dim_c        = super_mux ? super_desc_active[4]  : r_out_dim_c;
    assign reg_kernel_size      = super_mux ? super_desc_active[5]  : r_kernel_size;
    assign reg_stride           = super_mux ? super_desc_active[6]  : r_stride;
    assign reg_padding          = super_mux ? super_desc_active[7]  : r_padding;
    assign reg_pool_cfg         = super_mux ? super_desc_active[8]  : r_pool_cfg;
    assign reg_resize_cfg       = super_mux ? super_desc_active[9]  : r_resize_cfg;
    assign reg_deconv_cfg       = super_mux ? super_desc_active[10] : r_deconv_cfg;
    assign reg_concat_cfg       = super_mux ? super_desc_active[11] : r_concat_cfg;
    assign reg_tile_cfg         = super_mux ? super_desc_active[12] : r_tile_cfg;
    assign reg_tile_count       = super_mux ? super_desc_active[13] : r_tile_count;
    assign reg_sram_base        = super_mux ? super_desc_active[14] : r_sram_base;
    assign reg_dma_in_addr      = super_mux ? super_desc_active[15] : r_dma_in_addr;
    assign reg_dma_out_addr     = super_mux ? super_desc_active[16] : r_dma_out_addr;
    assign reg_dma_wgt_addr     = super_mux ? super_desc_active[17] : r_dma_wgt_addr;
    assign reg_dma_param_addr   = super_mux ? super_desc_active[18] : r_dma_param_addr;
    assign reg_dma_in_stride    = super_mux ? super_desc_active[19] : r_dma_in_stride;
    assign reg_dma_out_stride   = super_mux ? super_desc_active[20] : r_dma_out_stride;
    assign reg_dma_ctrl         = super_mux ? super_desc_active[21] : r_dma_ctrl;
    assign reg_dma_add_b_addr   = super_mux ? super_desc_active[22] : r_dma_add_b_addr;
    assign reg_dma_add_param_addr = super_mux ? super_desc_active[23] : r_dma_add_param;
    assign reg_dma_in_size      = super_mux ? super_desc_active[24] : r_dma_in_size;
    assign reg_dma_wgt_size     = super_mux ? super_desc_active[25] : r_dma_wgt_size;
    assign reg_dma_out_size     = super_mux ? super_desc_active[26] : r_dma_out_size;
    assign reg_dma_tile_in_size = super_mux ? super_desc_active[27] : r_dma_tile_in_size;
    assign reg_dma_tile_out_size = super_mux ? super_desc_active[28] : r_dma_tile_out_size;
    assign reg_dma_store_mode   = super_mux ? super_desc_active[29] : r_dma_store_mode;
    assign reg_dma_row_cfg      = super_mux ? super_desc_active[30] : r_dma_row_cfg;
    assign reg_dma_wgt_per_oc   = super_mux ? super_desc_active[31] : r_dma_wgt_per_oc;
    assign reg_wgt_layout       = super_mux ? super_desc_active[32] : r_wgt_layout;
    assign reg_tile_in_hw       = super_mux ? super_desc_active[33] : r_tile_in_hw;
    assign reg_next_param_addr  = super_mux ? super_desc_active[34] : r_next_param_addr;
    assign reg_next_param_cfg   = super_mux ? super_desc_active[35] : r_next_param_cfg;
    assign reg_param_bank_ctrl  = super_mux ? super_desc_active[36] : r_param_bank_ctrl;
    assign reg_post_ctrl        = super_mux ? super_desc_active[37] : r_post_ctrl;
    assign reg_post_param_addr  = reg_dma_param_addr; // dual-mapped
    assign reg_post_param_count = super_mux ? super_desc_active[38] : r_post_param_count;
    assign reg_post_clamp       = super_mux ? super_desc_active[39] : r_post_clamp;
    assign reg_post_act_cfg     = super_mux ? super_desc_active[40] : r_post_act_cfg;
    assign reg_post_add_param_addr = reg_dma_add_param_addr; // dual-mapped
    assign reg_post_add_input_addr = reg_dma_add_b_addr; // dual-mapped
    assign reg_post_add_stride  = super_mux ? super_desc_active[41] : r_post_add_stride;
    assign reg_wgt_sram_base    = super_mux ? super_desc_active[42] : 32'd0;
    assign reg_param_sram_base  = super_mux ? super_desc_active[43] : 32'd0;

    // Super-block slot-specific kernel geometry (Conv1x1 / DW3x3 / Conv1x1 / Add)
    // derived purely by shifts/add without expanding the 44-word slot arrays.
    wire [31:0] super_dw_k_depth = (reg_in_dim_c << 3) + reg_in_dim_c;
    assign reg_kernel_eff     = super_mux
                              ? ((ctrl_super_slot == 2'd1) ? {16'd3, 16'd3}
                               : (ctrl_super_slot == 2'd3) ? 32'd0 : {16'd1, 16'd1})
                              : r_kernel_eff;
    assign reg_kernel_vol     = super_mux
                              ? ((ctrl_super_slot == 2'd1) ? {16'd0, 16'd9}
                               : (ctrl_super_slot == 2'd3) ? 32'd0 : {16'd0, 16'd1})
                              : r_kernel_vol;
    assign reg_k_depth        = super_mux
                              ? ((ctrl_super_slot == 2'd1) ? super_dw_k_depth
                               : (ctrl_super_slot == 2'd3) ? 32'd0 : reg_in_dim_c)
                              : r_k_depth;
    assign reg_in_hw_elems    = r_in_hw_elems;
    assign reg_in_total_words = super_mux ? (reg_dma_in_size >> 2) : r_in_total_words;
    assign reg_tile_tail_hw   = r_tile_tail_hw;
    wire [31:0] sp_th_w  = {16'd0, reg_tile_cfg[15:0]};
    wire [31:0] sp_tw_w  = {16'd0, reg_tile_cfg[31:16]};
    wire [31:0] sp_lth_w = {16'd0, r_tile_tail_hw[15:0]};
    wire [31:0] sp_ltw_w = {16'd0, r_tile_tail_hw[31:16]};
    assign reg_tile_vol_00    = (super_mux && ctrl_super_slot == 2'd3)
                              ? {14'd0, r_ctrl_out_xfer_0[15:0], 2'b00}
                              : (super_mux && ctrl_super_slot == 2'd0)
                              ? (r_tile_vol_00 + ((sp_th_w + sp_tw_w) << 1) + 32'd4)
                              : r_tile_vol_00;
    assign reg_tile_vol_01    = (super_mux && ctrl_super_slot == 2'd3)
                              ? {14'd0, r_ctrl_out_xfer_0[31:16], 2'b00}
                              : (super_mux && ctrl_super_slot == 2'd0)
                              ? (r_tile_vol_01 + ((sp_th_w + sp_ltw_w) << 1) + 32'd4)
                              : r_tile_vol_01;
    assign reg_tile_vol_10    = (super_mux && ctrl_super_slot == 2'd3)
                              ? {14'd0, r_ctrl_out_xfer_1[15:0], 2'b00}
                              : (super_mux && ctrl_super_slot == 2'd0)
                              ? (r_tile_vol_10 + ((sp_lth_w + sp_tw_w) << 1) + 32'd4)
                              : r_tile_vol_10;
    assign reg_tile_vol_11    = (super_mux && ctrl_super_slot == 2'd3)
                              ? {14'd0, r_ctrl_out_xfer_1[31:16], 2'b00}
                              : (super_mux && ctrl_super_slot == 2'd0)
                              ? (r_tile_vol_11 + ((sp_lth_w + sp_ltw_w) << 1) + 32'd4)
                              : r_tile_vol_11;
    assign reg_ctrl_load_cfg     = r_ctrl_load_cfg;
    assign reg_ctrl_2d_xfer_0    = r_ctrl_2d_xfer_0;
    assign reg_ctrl_2d_xfer_1    = r_ctrl_2d_xfer_1;
    assign reg_ctrl_in_stride_b  = r_ctrl_in_stride_b;
    assign reg_ctrl_out_stride_b = r_ctrl_out_stride_b;
    assign reg_ctrl_in_first_y   = r_ctrl_in_first_y;
    assign reg_ctrl_in_step_y    = r_ctrl_in_step_y;
    assign reg_ctrl_in_first_x   = r_ctrl_in_first_x;
    assign reg_ctrl_in_step_x    = r_ctrl_in_step_x;
    assign reg_ctrl_out_step_y   = r_ctrl_out_step_y;
    assign reg_ctrl_out_step_x   = r_ctrl_out_step_x;
    assign reg_ctrl_out_row_w    = r_ctrl_out_row_w;
    assign reg_ctrl_out_xfer_0   = r_ctrl_out_xfer_0;
    assign reg_ctrl_out_xfer_1   = r_ctrl_out_xfer_1;
    assign reg_ctrl_last_wgt_w   = r_ctrl_last_wgt_w;
    assign reg_ctrl_gm_xfer      = r_ctrl_gm_xfer;
    assign reg_pool_recip        = r_pool_recip;
    assign reg_rsz_scale_h_lo    = r_rsz_scale_h_lo;
    assign reg_rsz_scale_h_hi    = r_rsz_scale_h_hi;
    assign reg_rsz_scale_w_lo    = r_rsz_scale_w_lo;
    assign reg_rsz_scale_w_hi    = r_rsz_scale_w_hi;
    assign reg_rsz_tstep_h_lo    = r_rsz_tstep_h_lo;
    assign reg_rsz_tstep_h_hi    = r_rsz_tstep_h_hi;
    assign reg_rsz_tstep_w_lo    = r_rsz_tstep_w_lo;
    assign reg_rsz_tstep_w_hi    = r_rsz_tstep_w_hi;
    assign reg_rsz_cstep_h_lo    = r_rsz_cstep_h_lo;
    assign reg_rsz_cstep_h_hi    = r_rsz_cstep_h_hi;
    assign reg_rsz_cstep_w_lo    = r_rsz_cstep_w_lo;
    assign reg_rsz_cstep_w_hi    = r_rsz_cstep_w_hi;
    assign reg_super_in_xfer_0   = r_super_in_xfer_0;
    assign reg_super_in_xfer_1   = r_super_in_xfer_1;
    assign reg_super_in_row_w    = r_super_in_row_w;
    assign reg_super_in_col_w    = r_super_in_col_w;

    // ─── Status register (assembled from hw inputs) ───
    wire [DATA_W-1:0] status_reg = {16'd0, hw_curr_layer, 3'd0, cmdq_busy,
                                     (hw_done && !cmdq_busy) || cmdq_done,
                                     hw_error || cmdq_error,
                                     hw_dma_busy,
                                     hw_busy || cmdq_busy};
    wire [DATA_W-1:0] cmdq_status_reg = {cmdq_steps_done, 13'd0,
                                          cmdq_error, cmdq_done, cmdq_busy};

    integer super_j;

    // ─── Main register write/read logic ───
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_ack_o     <= 1'b0;
            wb_dat_o     <= 32'd0;
            r_ctrl       <= 32'd0;
            r_layer_count<= 32'd0;
            r_irq_en     <= 32'd0;
            r_irq_status <= 32'd0;
            r_layer_mode <= 32'd0;
            r_in_dim_hw  <= 32'd0;
            r_in_dim_c   <= 32'd0;
            r_out_dim_hw <= 32'd0;
            r_out_dim_c  <= 32'd0;
            r_kernel_size<= 32'd0;
            r_stride     <= 32'd0;
            r_padding    <= 32'd0;
            r_pool_cfg   <= 32'd0;
            r_resize_cfg <= 32'd0;
            r_deconv_cfg <= 32'd0;
            r_concat_cfg <= 32'd0;
            r_tile_cfg   <= 32'd0;
            r_tile_count <= 32'd0;
            r_sram_base  <= 32'd0;
            r_dma_in_addr   <= 32'd0;
            r_dma_out_addr  <= 32'd0;
            r_dma_wgt_addr  <= 32'd0;
            r_dma_param_addr<= 32'd0;
            r_dma_in_stride <= 32'd0;
            r_dma_out_stride<= 32'd0;
            r_dma_ctrl      <= 32'd0;
            r_dma_add_b_addr<= 32'd0;
            r_dma_add_param <= 32'd0;
            r_dma_in_size   <= 32'd0;
            r_dma_wgt_size  <= 32'd0;
            r_dma_out_size  <= 32'd0;
            r_dma_tile_in_size <= 32'd0;
            r_dma_tile_out_size<= 32'd0;
            r_dma_store_mode   <= 32'd0;
            r_dma_row_cfg      <= 32'd0;
            r_dma_wgt_per_oc   <= 32'd0;
            r_wgt_layout       <= 32'd0;
            r_next_param_addr  <= 32'd0;
            r_next_param_cfg   <= 32'd0;
            r_param_bank_ctrl  <= 32'd0;
            r_super_ctrl       <= 32'd0;
            r_super_active_slot<= 2'd0;
            r_super_frozen     <= 1'b0;
            r_tile_in_hw       <= 32'd0;
            r_post_ctrl     <= 32'd0;
            r_post_param_count <= 32'd0;
            r_post_clamp    <= 32'd0;
            r_post_act_cfg  <= 32'd0;
            r_post_add_stride <= 32'd0;
            r_kernel_eff       <= 32'd0;
            r_kernel_vol       <= 32'd0;
            r_k_depth          <= 32'd0;
            r_in_hw_elems      <= 32'd0;
            r_in_total_words   <= 32'd0;
            r_tile_tail_hw     <= 32'd0;
            r_tile_vol_00      <= 32'd0;
            r_tile_vol_01      <= 32'd0;
            r_tile_vol_10      <= 32'd0;
            r_tile_vol_11      <= 32'd0;
            r_ctrl_load_cfg    <= 32'd0;
            r_ctrl_2d_xfer_0   <= 32'd0;
            r_ctrl_2d_xfer_1   <= 32'd0;
            r_ctrl_in_stride_b <= 32'd0;
            r_ctrl_out_stride_b<= 32'd0;
            r_ctrl_in_first_y  <= 32'd0;
            r_ctrl_in_step_y   <= 32'd0;
            r_ctrl_in_first_x  <= 32'd0;
            r_ctrl_in_step_x   <= 32'd0;
            r_ctrl_out_step_y  <= 32'd0;
            r_ctrl_out_step_x  <= 32'd0;
            r_ctrl_out_row_w   <= 32'd0;
            r_ctrl_out_xfer_0  <= 32'd0;
            r_ctrl_out_xfer_1  <= 32'd0;
            r_ctrl_last_wgt_w  <= 32'd0;
            r_ctrl_gm_xfer     <= 32'd0;
            r_pool_recip       <= 32'd0;
            r_rsz_scale_h_lo   <= 32'd0;
            r_rsz_scale_h_hi   <= 32'd0;
            r_rsz_scale_w_lo   <= 32'd0;
            r_rsz_scale_w_hi   <= 32'd0;
            r_rsz_tstep_h_lo   <= 32'd0;
            r_rsz_tstep_h_hi   <= 32'd0;
            r_rsz_tstep_w_lo   <= 32'd0;
            r_rsz_tstep_w_hi   <= 32'd0;
            r_rsz_cstep_h_lo   <= 32'd0;
            r_rsz_cstep_h_hi   <= 32'd0;
            r_rsz_cstep_w_lo   <= 32'd0;
            r_rsz_cstep_w_hi   <= 32'd0;
            r_super_in_xfer_0  <= 32'd0;
            r_super_in_xfer_1  <= 32'd0;
            r_super_in_row_w   <= 32'd0;
            r_super_in_col_w   <= 32'd0;
            r_cmdq_addr        <= 32'd0;
            r_cmdq_ctrl        <= 32'd0;
            for (super_j = 0; super_j < 44; super_j = super_j + 1) begin
                r_super_desc0[super_j] <= 32'd0;
                r_super_desc1[super_j] <= 32'd0;
                r_super_desc2[super_j] <= 32'd0;
                r_super_desc3[super_j] <= 32'd0;
            end
        end else begin
            // ─── Self-clearing control bits (pulse for 1 cycle) ───
            r_ctrl[0]      <= 1'b0;  // START auto-clear
            r_ctrl[1]      <= 1'b0;  // ABORT auto-clear
            r_ctrl[2]      <= 1'b0;  // SOFT_RST auto-clear
            r_cmdq_ctrl[0] <= 1'b0;  // CMDQ_START auto-clear
            r_cmdq_ctrl[2] <= 1'b0;  // CMDQ_STATE_RST auto-clear
            if (cmdq_addr_upd_en)
                r_cmdq_addr <= cmdq_addr_upd;
            // DONE/ERROR/SOFT_RST releases a completed transaction. A newly
            // accepted START has higher priority if both occur on one edge.
            if (hw_done || hw_error || ctrl_soft_rst)
                r_super_frozen <= 1'b0;
            if (super_start_accept) begin
                r_super_active_slot <= r_super_ctrl[2:1];
                r_super_frozen <= 1'b1;
            end

            // ─── IRQ status set from hardware pulses ───
            if (irq_done_set)  r_irq_status[0] <= 1'b1;
            if (irq_error_set) r_irq_status[1] <= 1'b1;
            if (irq_dma_set)   r_irq_status[2] <= 1'b1;
            if (irq_cmdq_set)  r_irq_status[3] <= 1'b1;

            // ─── CSR Write Path (1-cycle internal CMDQ OR Wishbone slave) ───
            if (wr_fire) begin
                    casez (wr_addr)
                        // Group 0: Control & Status
                        12'h000: r_ctrl    <= wr_data;  // bits [0:2] self-clear next cycle
                        12'h008: r_irq_en  <= wr_data;
                        12'h030: r_layer_count <= wr_data;
                        12'h00C: r_irq_status <= r_irq_status & ~wr_data; // W1C

                        // Group 1: Layer Parameters
                        12'h040: r_layer_mode <= wr_data;
                        12'h044: r_in_dim_hw  <= wr_data;
                        12'h048: begin
                            r_in_dim_c   <= wr_data;
                            `ifdef NPU_SIM_DEBUG
                            $display("[CSR_IN_C] write 0x%08x", wr_data);
                            `endif
                        end
                        12'h04C: r_out_dim_hw <= wr_data;
                        12'h050: r_out_dim_c  <= wr_data;
                        12'h054: r_kernel_size<= wr_data;
                        12'h058: r_stride     <= wr_data;
                        12'h05C: r_padding    <= wr_data;
                        12'h060: r_pool_cfg   <= wr_data;
                        12'h064: r_resize_cfg <= wr_data;
                        12'h068: r_deconv_cfg <= wr_data;
                        12'h06C: r_concat_cfg <= wr_data;
                        12'h070: r_tile_cfg   <= wr_data;
                        12'h074: r_tile_count <= wr_data;
                        12'h078: r_sram_base  <= wr_data;
                        12'h07C: r_kernel_eff       <= wr_data;
                        12'h080: r_kernel_vol       <= wr_data;
                        12'h084: r_k_depth          <= wr_data;
                        12'h088: r_in_hw_elems      <= wr_data;
                        12'h08C: r_in_total_words   <= wr_data;
                        12'h090: r_tile_tail_hw     <= wr_data;
                        12'h094: r_tile_vol_00      <= wr_data;
                        12'h098: r_tile_vol_01      <= wr_data;
                        12'h09C: r_tile_vol_10      <= wr_data;
                        12'h0A0: r_tile_vol_11      <= wr_data;
                        12'h0A4: r_ctrl_load_cfg    <= wr_data;
                        12'h0A8: r_ctrl_2d_xfer_0   <= wr_data;
                        12'h0AC: r_ctrl_2d_xfer_1   <= wr_data;
                        12'h0B0: r_ctrl_in_stride_b <= wr_data;
                        12'h0B4: r_ctrl_out_stride_b<= wr_data;
                        12'h0B8: r_ctrl_in_first_y  <= wr_data;
                        12'h0BC: r_ctrl_in_step_y   <= wr_data;
                        12'h0C0: r_ctrl_in_first_x  <= wr_data;
                        12'h0C4: r_ctrl_in_step_x   <= wr_data;
                        12'h0C8: r_ctrl_out_step_y  <= wr_data;
                        12'h0CC: r_ctrl_out_step_x  <= wr_data;
                        12'h0D0: r_ctrl_out_row_w   <= wr_data;
                        12'h0D4: r_ctrl_out_xfer_0  <= wr_data;
                        12'h0D8: r_ctrl_out_xfer_1  <= wr_data;
                        12'h0DC: r_ctrl_last_wgt_w  <= wr_data;
                        12'h0E0: r_ctrl_gm_xfer     <= wr_data;
                        12'h0E4: r_pool_recip       <= wr_data;
                        12'h0E8: r_rsz_scale_h_lo   <= wr_data;
                        12'h0EC: r_rsz_scale_h_hi   <= wr_data;
                        12'h0F0: r_rsz_scale_w_lo   <= wr_data;
                        12'h0F4: r_rsz_scale_w_hi   <= wr_data;
                        12'h0F8: r_rsz_tstep_h_lo   <= wr_data;
                        12'h0FC: r_rsz_tstep_h_hi   <= wr_data;

                        // Group 2: DMA Configuration
                        12'h100: r_dma_in_addr   <= wr_data;
                        12'h104: r_dma_out_addr  <= wr_data;
                        12'h108: r_dma_wgt_addr  <= wr_data;
                        12'h10C: r_dma_param_addr<= wr_data; // dual-map w/ 0x184
                        12'h110: begin
                            r_dma_in_stride <= wr_data;
                            `ifdef NPU_SIM_DEBUG
                            $display("[CSR_IN_STRIDE] write 0x%08x", wr_data);
                            `endif
                        end
                        12'h114: r_dma_out_stride<= wr_data;
                        12'h118: r_dma_ctrl      <= wr_data;
                        12'h120: r_dma_add_b_addr<= wr_data; // dual-map w/ 0x198
                        12'h124: r_dma_add_param <= wr_data; // dual-map w/ 0x194
                        12'h128: r_dma_in_size   <= wr_data;
                        12'h12C: r_dma_wgt_size  <= wr_data;
                        12'h130: r_dma_out_size  <= wr_data;
                        12'h134: r_dma_tile_in_size <= wr_data;
                        12'h138: r_dma_tile_out_size<= wr_data;
                        12'h140: r_dma_store_mode   <= wr_data;
                        12'h144: r_dma_row_cfg      <= wr_data;
                        12'h148: r_dma_wgt_per_oc   <= wr_data;
                        12'h14C: r_wgt_layout       <= wr_data;
                        12'h150: r_next_param_addr  <= wr_data;
                        12'h154: r_next_param_cfg   <= wr_data;
                        12'h158: r_param_bank_ctrl  <= wr_data;
                        12'h160: if (!r_super_frozen) r_super_ctrl <= wr_data;
                        12'h13C: r_tile_in_hw       <= wr_data;
                        12'h168: r_rsz_tstep_w_lo   <= wr_data;
                        12'h16C: r_rsz_tstep_w_hi   <= wr_data;
                        12'h170: r_rsz_cstep_h_lo   <= wr_data;
                        12'h174: r_rsz_cstep_h_hi   <= wr_data;
                        12'h178: r_rsz_cstep_w_lo   <= wr_data;
                        12'h17C: r_rsz_cstep_w_hi   <= wr_data;
                        12'h1D4: r_super_in_xfer_0  <= wr_data;
                        12'h1D8: r_super_in_xfer_1  <= wr_data;
                        12'h1DC: r_super_in_row_w   <= wr_data;
                        12'h1E0: r_super_in_col_w   <= wr_data;
                        12'h1E4: if (!cmdq_csr_we) r_cmdq_addr <= wr_data;
                        12'h1E8: if (!cmdq_csr_we) r_cmdq_ctrl <= wr_data;

                        // Group 3: Post-Processing Configuration
                        12'h180: r_post_ctrl        <= wr_data;
                        12'h184: r_dma_param_addr   <= wr_data; // dual-map
                        12'h188: r_post_param_count <= wr_data;
                        12'h18C: r_post_clamp       <= wr_data;
                        12'h190: r_post_act_cfg     <= wr_data;
                        12'h194: r_dma_add_param    <= wr_data; // dual-map
                        12'h198: r_dma_add_b_addr   <= wr_data; // dual-map
                        12'h19C: r_post_add_stride  <= wr_data;

                        // Super descriptor window (slots 0..2 always writable;
                        // slot 3 writable when bit 3 enables residual Add).
                        12'b0100_????_????:
                            if (!r_super_frozen
                                && (r_super_ctrl[3] || r_super_ctrl[9:8] < 2'd3)
                                && wr_addr[7:2] < 6'd44) begin
                                case (r_super_ctrl[9:8])
                                    2'd0: r_super_desc0[wr_addr[7:2]] <= wr_data;
                                    2'd1: r_super_desc1[wr_addr[7:2]] <= wr_data;
                                    2'd2: r_super_desc2[wr_addr[7:2]] <= wr_data;
                                    2'd3: r_super_desc3[wr_addr[7:2]] <= wr_data;
                                endcase
                            end

                        default: ; // ignore writes to RO/reserved
                    endcase
            end

            // ─── Wishbone bus ACK & READ handling ───
            if (wb_req_ready) begin
                wb_ack_o <= 1'b1;

                if (!wb_we_i) begin
                    // ════════════ READ ════════════
                    casez (addr)
                        // Group 0: Control & Status
                        12'h000: wb_dat_o <= {28'd0, r_ctrl[3], 3'd0}; // START/ABORT/RST read as 0
                        12'h004: wb_dat_o <= status_reg;
                        12'h008: wb_dat_o <= r_irq_en;
                        12'h00C: wb_dat_o <= r_irq_status;
                        12'h010: wb_dat_o <= {28'd0, hw_error_code};
                        12'h014: wb_dat_o <= hw_version;
                        12'h018: wb_dat_o <= hw_config;
                        12'h01C: wb_dat_o <= hw_perf_cnt;
                        12'h020: wb_dat_o <= hw_mac_cnt;
                        12'h024: wb_dat_o <= hw_serial_lo;
                        12'h028: wb_dat_o <= hw_serial_hi;
                        12'h02C: wb_dat_o <= hw_vendor_id;
                        12'h030: wb_dat_o <= r_layer_count;
                        12'h034: wb_dat_o <= hw_perf_dma_cnt;
                        12'h038: wb_dat_o <= hw_perf_compute_cnt;
                        12'h03C: wb_dat_o <= hw_perf_overlap_cnt;
                        // 0x1A0-0x1BC: compute FSM cycle histogram. Summing
                        // these over a layer gives the in-layer breakdown
                        // between MAC issue and the data-supply / writeback
                        // machinery around it.
                        12'h1A0: wb_dat_o <= hw_perf_st_mac_cnt;
                        12'h1A4: wb_dat_o <= hw_perf_st_wait_cnt;
                        12'h1A8: wb_dat_o <= hw_perf_st_wb_cnt;
                        12'h1AC: wb_dat_o <= hw_perf_st_pool_cnt;
                        12'h1B0: wb_dat_o <= hw_perf_st_add_cnt;
                        12'h1B4: wb_dat_o <= hw_perf_st_rsz_cnt;
                        12'h1B8: wb_dat_o <= hw_perf_st_cfg_cnt;
                        12'h1BC: wb_dat_o <= hw_perf_st_oth_cnt;
                        // 0x1C0-0x1CC: split of the "wait" bucket, plus the
                        // count of MAC-state cycles that issued no MAC.
                        12'h1C0: wb_dat_o <= hw_perf_wait_act_cnt;
                        12'h1C4: wb_dat_o <= hw_perf_wait_wgt_cnt;
                        12'h1C8: wb_dat_o <= hw_perf_wait_db_cnt;
                        12'h1CC: wb_dat_o <= hw_perf_mac_idle_cnt;
                        12'h1D0: wb_dat_o <= hw_perf_wait_store_cnt;

                        // Group 1: Layer Parameters
                        12'h040: wb_dat_o <= r_layer_mode;
                        12'h044: wb_dat_o <= r_in_dim_hw;
                        12'h048: wb_dat_o <= r_in_dim_c;
                        12'h04C: wb_dat_o <= r_out_dim_hw;
                        12'h050: wb_dat_o <= r_out_dim_c;
                        12'h054: wb_dat_o <= r_kernel_size;
                        12'h058: wb_dat_o <= r_stride;
                        12'h05C: wb_dat_o <= r_padding;
                        12'h060: wb_dat_o <= r_pool_cfg;
                        12'h064: wb_dat_o <= r_resize_cfg;
                        12'h068: wb_dat_o <= r_deconv_cfg;
                        12'h06C: wb_dat_o <= r_concat_cfg;
                        12'h070: wb_dat_o <= r_tile_cfg;
                        12'h074: wb_dat_o <= r_tile_count;
                        12'h078: wb_dat_o <= r_sram_base;
                        12'h07C: wb_dat_o <= r_kernel_eff;
                        12'h080: wb_dat_o <= r_kernel_vol;
                        12'h084: wb_dat_o <= r_k_depth;
                        12'h088: wb_dat_o <= r_in_hw_elems;
                        12'h08C: wb_dat_o <= r_in_total_words;
                        12'h090: wb_dat_o <= r_tile_tail_hw;
                        12'h094: wb_dat_o <= r_tile_vol_00;
                        12'h098: wb_dat_o <= r_tile_vol_01;
                        12'h09C: wb_dat_o <= r_tile_vol_10;
                        12'h0A0: wb_dat_o <= r_tile_vol_11;
                        12'h0A4: wb_dat_o <= r_ctrl_load_cfg;
                        12'h0A8: wb_dat_o <= r_ctrl_2d_xfer_0;
                        12'h0AC: wb_dat_o <= r_ctrl_2d_xfer_1;
                        12'h0B0: wb_dat_o <= r_ctrl_in_stride_b;
                        12'h0B4: wb_dat_o <= r_ctrl_out_stride_b;
                        12'h0B8: wb_dat_o <= r_ctrl_in_first_y;
                        12'h0BC: wb_dat_o <= r_ctrl_in_step_y;
                        12'h0C0: wb_dat_o <= r_ctrl_in_first_x;
                        12'h0C4: wb_dat_o <= r_ctrl_in_step_x;
                        12'h0C8: wb_dat_o <= r_ctrl_out_step_y;
                        12'h0CC: wb_dat_o <= r_ctrl_out_step_x;
                        12'h0D0: wb_dat_o <= r_ctrl_out_row_w;
                        12'h0D4: wb_dat_o <= r_ctrl_out_xfer_0;
                        12'h0D8: wb_dat_o <= r_ctrl_out_xfer_1;
                        12'h0DC: wb_dat_o <= r_ctrl_last_wgt_w;
                        12'h0E0: wb_dat_o <= r_ctrl_gm_xfer;
                        12'h0E4: wb_dat_o <= r_pool_recip;
                        12'h0E8: wb_dat_o <= r_rsz_scale_h_lo;
                        12'h0EC: wb_dat_o <= r_rsz_scale_h_hi;
                        12'h0F0: wb_dat_o <= r_rsz_scale_w_lo;
                        12'h0F4: wb_dat_o <= r_rsz_scale_w_hi;
                        12'h0F8: wb_dat_o <= r_rsz_tstep_h_lo;
                        12'h0FC: wb_dat_o <= r_rsz_tstep_h_hi;

                        // Group 2: DMA Configuration
                        12'h100: wb_dat_o <= r_dma_in_addr;
                        12'h104: wb_dat_o <= r_dma_out_addr;
                        12'h108: wb_dat_o <= r_dma_wgt_addr;
                        12'h10C: wb_dat_o <= r_dma_param_addr;
                        12'h110: wb_dat_o <= r_dma_in_stride;
                        12'h114: wb_dat_o <= r_dma_out_stride;
                        12'h118: wb_dat_o <= r_dma_ctrl;
                        12'h11C: wb_dat_o <= dma_status;
                        12'h120: wb_dat_o <= r_dma_add_b_addr;
                        12'h124: wb_dat_o <= r_dma_add_param;
                        12'h128: wb_dat_o <= r_dma_in_size;
                        12'h12C: wb_dat_o <= r_dma_wgt_size;
                        12'h130: wb_dat_o <= r_dma_out_size;
                        12'h134: wb_dat_o <= r_dma_tile_in_size;
                        12'h138: wb_dat_o <= r_dma_tile_out_size;
                        12'h140: wb_dat_o <= r_dma_store_mode;
                        12'h144: wb_dat_o <= r_dma_row_cfg;
                        12'h148: wb_dat_o <= r_dma_wgt_per_oc;
                        12'h14C: wb_dat_o <= r_wgt_layout;
                        12'h150: wb_dat_o <= r_next_param_addr;
                        12'h154: wb_dat_o <= r_next_param_cfg;
                        12'h158: wb_dat_o <= r_param_bank_ctrl;
                        12'h15C: wb_dat_o <= {PARAM_HALF_WORDS, 15'd0,
                                              hw_next_param_ready};
                        12'h160: wb_dat_o <= r_super_ctrl;
                        // bit0=implemented capability (0 for this isolated
                        // foundation), bit1=frozen, [3:2]=active slot.
                        12'h164: wb_dat_o <= {28'd0, ctrl_super_slot,
                                              r_super_frozen, 1'b0};
                        12'h13C: wb_dat_o <= r_tile_in_hw;
                        12'h168: wb_dat_o <= r_rsz_tstep_w_lo;
                        12'h16C: wb_dat_o <= r_rsz_tstep_w_hi;
                        12'h170: wb_dat_o <= r_rsz_cstep_h_lo;
                        12'h174: wb_dat_o <= r_rsz_cstep_h_hi;
                        12'h178: wb_dat_o <= r_rsz_cstep_w_lo;
                        12'h17C: wb_dat_o <= r_rsz_cstep_w_hi;
                        12'h1D4: wb_dat_o <= r_super_in_xfer_0;
                        12'h1D8: wb_dat_o <= r_super_in_xfer_1;
                        12'h1DC: wb_dat_o <= r_super_in_row_w;
                        12'h1E0: wb_dat_o <= r_super_in_col_w;
                        12'h1E4: wb_dat_o <= r_cmdq_addr;
                        12'h1E8: wb_dat_o <= {30'd0, r_cmdq_ctrl[1], 1'b0};
                        12'h1EC: wb_dat_o <= cmdq_status_reg;

                        // Group 3: Post-Processing Configuration
                        12'h180: wb_dat_o <= r_post_ctrl;
                        12'h184: wb_dat_o <= r_dma_param_addr; // dual-map
                        12'h188: wb_dat_o <= r_post_param_count;
                        12'h18C: wb_dat_o <= r_post_clamp;
                        12'h190: wb_dat_o <= r_post_act_cfg;
                        12'h194: wb_dat_o <= r_dma_add_param;  // dual-map
                        12'h198: wb_dat_o <= r_dma_add_b_addr; // dual-map
                        12'h19C: wb_dat_o <= r_post_add_stride;

                        12'b0100_????_????:
                            if ((r_super_ctrl[3] || r_super_ctrl[9:8] < 2'd3)
                                && addr[7:2] < 6'd44) begin
                                case (r_super_ctrl[9:8])
                                    2'd0: wb_dat_o <= r_super_desc0[addr[7:2]];
                                    2'd1: wb_dat_o <= r_super_desc1[addr[7:2]];
                                    2'd2: wb_dat_o <= r_super_desc2[addr[7:2]];
                                    2'd3: wb_dat_o <= r_super_desc3[addr[7:2]];
                                endcase
                            end else
                                wb_dat_o <= 32'd0;

                        default: wb_dat_o <= 32'd0;
                    endcase
                end
            end else begin
                wb_ack_o <= 1'b0;
            end
        end
    end

endmodule
