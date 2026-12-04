// Open-NPU RTL — NPU Controller / Sequencer
// SPDX-License-Identifier: Apache-2.0
//
// Main FSM that orchestrates a single layer computation:
//   1. Receive START from CSR
//   2. Load weights via DMA (ext → weight SRAM)
//   3. Load input activations via DMA (ext → act SRAM) [skip if fused mid/end]
//   4. Load per-channel params via DMA (ext → param SRAM)
//   5. Trigger compute engine (handles MAC row/DW + PPU + writeback internally)
//   6. Store output via DMA (act SRAM → ext) [skip if fused start/mid]
//   7. Signal DONE
//
// V2: Fusion-aware — respects sched_ctrl bits to skip DMA phases.
//     DB_EN-aware — overlaps DMA prefetch with compute via ping-pong.
// The compute engine (npu_compute) handles PPU internally, so no
// separate PPU phase is needed in this controller.

`include "npu_defines.vh"

module npu_ctrl #(
    parameter integer IFM_DEPTH   = `IFM_DEPTH,
    parameter integer OFM_DEPTH   = `OFM_DEPTH,
    parameter integer WGT_DEPTH   = `WGT_DEPTH_W,
    parameter integer PARAM_DEPTH = `PARAM_DEPTH_W
)(
    input  wire         clk,
    input  wire         rst_n,

    // ─── CSR Interface ───
    input  wire         ctrl_start,      // START pulse from CSR
    input  wire         ctrl_abort,      // ABORT pulse from CSR
    input  wire         ctrl_soft_rst,   // Soft reset from CSR
    input  wire         ctrl_super_req,  // Explicit super-block request
    input  wire         ctrl_super_has_add, // 4-slot super-block includes trailing Add
    input  wire         ctrl_super_stream_param, // Stream per-stage params on demand
    input  wire [1:0]   ctrl_super_slot,
    input  wire         ctrl_super_slot_valid,
    output reg          super_slot_en,
    output reg  [1:0]   super_slot_select,
    output reg          hw_busy,         // Busy status to CSR
    output reg          hw_done,         // Done pulse to CSR
    output reg          hw_error,        // Error pulse to CSR
    output reg  [3:0]   hw_error_code,   // Error code to CSR
    output reg  [7:0]   hw_curr_layer,   // Current layer number

    // ─── DMA Control Interface (Read DMA, or shared when st_dma_en=0) ───
    output reg          dma_start,       // Start DMA transfer
    output reg          dma_dir,         // 0=load, 1=store
    output reg  [31:0]  dma_ext_addr,    // External address
    output reg  [15:0]  dma_sram_addr,   // SRAM address
    output reg  [15:0]  dma_xfer_len,    // Transfer length (words)
    input  wire         dma_busy,        // DMA busy
    input  wire         dma_done,        // DMA done pulse

    // ─── Dedicated Store DMA Interface (active when st_dma_en=1) ───
    input  wire         st_dma_en,
    output reg          st_dma_start,
    output reg  [31:0]  st_dma_ext_addr,
    output reg  [15:0]  st_dma_sram_addr,
    output reg  [15:0]  st_dma_xfer_len,
    output reg  [15:0]  st_dma_row_len,
    output reg  [15:0]  st_dma_row_count,
    output reg  [15:0]  st_dma_src_row_len,
    output reg  [31:0]  st_dma_out_stride,
    input  wire         st_dma_busy,
    input  wire         st_dma_done,
    output wire         st_dma_active,

    // ─── Compute Control ───
    output reg          compute_start,   // Start compute engine
    output reg          compute_single_tile_en,
    output reg  [15:0]  compute_external_tile_y,
    output reg  [15:0]  compute_external_tile_x,
    output reg  [15:0]  compute_external_tile_h,
    output reg  [15:0]  compute_external_tile_w,
    output reg          compute_external_origin_en,
    output reg signed [16:0] compute_external_origin_h,
    output reg signed [16:0] compute_external_origin_w,
    output reg  [15:0]  compute_external_out_y,
    output reg  [15:0]  compute_external_out_x,
    output reg  [15:0]  compute_external_tile_in_w,
    output reg          compute_halo_expand_en,
    input  wire         compute_done,    // Compute done
    input  wire         oc_group_done,   // Compute finished an oc_group (request weight reload)
    input  wire [15:0]  oc_group_idx,    // Current oc_group index from compute
    input  wire [15:0]  wgt_k_start,     // First K index for a sliced row-group reload
    output reg          wgt_reload_done, // Weight reload for next oc_group complete
    output wire         group_major_en,  // OC-group outer loop is safe and enabled
    output wire         ks_pp_en,        // Half-buffer K-slice ping-pong active

    // ─── DMA Bank Select (explicit, replaces address compare in npu_top) ───
    output reg  [1:0]   dma_sram_sel,    // 0=weight, 1=IFM, 2=param, 3=OFM
    output reg          act_role_swap,   // 1 = IFM/OFM physical banks swapped (fused reuse)

    // ─── Layer Configuration (from CSR register file) ───
    input  wire [31:0]  cfg_dma_in_addr,
    input  wire [31:0]  cfg_dma_out_addr,
    input  wire [31:0]  cfg_dma_wgt_addr,
    input  wire [31:0]  cfg_dma_param_addr,
    input  wire [31:0]  cfg_dma_in_size,     // in bytes
    input  wire [31:0]  cfg_dma_wgt_size,    // in bytes
    input  wire [31:0]  cfg_wgt_sram_base,  // local weight SRAM word base
    input  wire [31:0]  cfg_param_sram_base,// local parameter SRAM word base
    input  wire [31:0]  cfg_dma_wgt_per_oc, // per-oc_group weight words (0=all at once)
    input  wire         cfg_wgt_layout,     // 0=legacy OC-major, 1=K-major (64-lane row)
    input  wire [31:0]  cfg_dma_out_size,    // in bytes
    input  wire [31:0]  cfg_tile_in_size,    // per-tile input size (bytes), 0=use full in_size
    input  wire [15:0]  cfg_param_count,     // number of output channels
    input  wire [31:0]  cfg_dma_ctrl,        // sched_ctrl: [0]=DB_EN, [1]=FUSE_START, [2]=FUSE_MID, [3]=FUSE_END
    input  wire [31:0]  cfg_dma_in_stride,   // external address stride for load (bytes)
    input  wire [31:0]  cfg_dma_out_stride,  // external address stride for store (bytes)
    input  wire [31:0]  cfg_layer_mode,      // OP type + data type
    input  wire [15:0]  cfg_out_base,        // Output base address in SRAM (word addr)
    input  wire [31:0]  cfg_dma_add_b_addr,  // DDR address of Add Branch B data
    input  wire         cfg_param_preloaded, // current params already in selected bank
    input  wire         cfg_param_bank,      // current parameter ping/pong bank
    input  wire         cfg_next_param_en,
    input  wire [31:0]  cfg_next_param_addr,
    input  wire [15:0]  cfg_next_param_words,
    input  wire         cfg_next_param_bank,
    output reg          next_param_ready,
    output wire [15:0]  compute_param_base,
    output wire [15:0]  compute_wgt_base,

    // ─── Per-tile Store Configuration (2D DMA for NHWC layout) ───
    input  wire [31:0]  cfg_dma_store_mode,    // 0x140: bit[0]=PER_TILE_STORE_EN
    input  wire [31:0]  cfg_dma_tile_out_size, // 0x138: per-tile output size (bytes)
    input  wire [15:0]  cfg_out_w,             // output width (for NHWC row stride)
    input  wire [15:0]  cfg_out_c,             // output channels (for NHWC row stride)
    input  wire [15:0]  cfg_out_h,             // output height (Resize tile origin scaling)
    input  wire [15:0]  cfg_in_w,              // input width (for 2D load row stride)
    input  wire [15:0]  cfg_in_h,              // input height (Resize tile origin scaling / row clamp)
    input  wire [15:0]  cfg_in_c,              // input channels (for 2D load row len)
    input  wire [7:0]   cfg_stride_h,          // stride height (for tile_in_h calc)
    input  wire [7:0]   cfg_stride_w,          // stride width (for tile_in_w calc)
    input  wire [7:0]   cfg_kernel_h,          // kernel height (for tile_in_h calc)
    input  wire [7:0]   cfg_kernel_w,          // kernel width (for tile_in_w calc)
    input  wire [7:0]   cfg_dilation_h,        // dilation height (>=1)
    input  wire [7:0]   cfg_dilation_w,        // dilation width (>=1)
    input  wire [7:0]   cfg_pad_top,           // padding top (for 2D load offset)
    input  wire [7:0]   cfg_pad_left,          // padding left (for 2D load offset)
    input  wire [31:0]  cfg_pool_cfg,          // pool config [19:16]=sw [15:12]=sh [11:8]=w [7:4]=h
    input  wire [15:0]  cfg_tile_h,            // tile height (for tile sequencing)
    input  wire [15:0]  cfg_tile_w,            // tile width (for tile sequencing)
    input  wire [15:0]  cfg_tile_num_h,        // tile count H (for last-tile detection)
    input  wire [15:0]  cfg_tile_num_w,        // tile count W (for tile sequencing)
    input  wire         cfg_int16,             // 1=INT16 (elem_bytes=2), 0=INT8 (elem_bytes=1)
    input  wire [15:0]  tile_out_h_actual,     // Actual (border-clipped) tile height from compute
    input  wire [15:0]  tile_out_w_actual,     // Actual (border-clipped) tile width from compute
    output reg  [15:0]  dma_row_len,           // 2D DMA: words per row written to DDR (0=1D mode)
    output reg  [15:0]  dma_row_count,         // 2D DMA: row count (0=1D mode)
    output reg  [15:0]  dma_src_row_len,       // 2D DMA: words per row read from SRAM (0=same as row_len)
    output reg  [31:0]  dma_out_stride,        // 2D DMA: row stride (bytes) for store

    // ─── Double-Buffer Interface ───
    output reg          ping_pong_flag,      // 0=compute reads lower half, 1=upper half
    output reg          db_prefetch_done,    // Prefetch complete; compute may start next tile
    output wire         ctrl_store_phase,    // 1 = controller is storing the finished tile
    input  wire         tile_done,           // Compute finished a non-final tile
    input  wire [15:0]  cfg_act_bank_offset, // IFM half, words
    input  wire [15:0]  cfg_ofm_bank_offset, // OFM half, words
    input  wire [31:0]  cfg_wgt_depth,       // Dynamic weight partition depth (words; 0 = WGT_DEPTH)

    // ─── Auto-Restart Interface ───
    input  wire         ctrl_auto_next,      // AUTO_NEXT latch from CSR
    input  wire [7:0]   cfg_layer_count,     // Total layer count for auto-next

    // ─── Offline Precomputed Geometry / Stride / Scale Inputs ───
    input  wire [31:0]  cfg_tile_in_hw,      // [31:16]=tile_in_h, [15:0]=tile_in_w
    input  wire [31:0]  cfg_kernel_eff,      // [31:16]=kw_eff, [15:0]=kh_eff
    input  wire [31:0]  cfg_kernel_vol,      // [31:16]=pad_left_words, [15:0]=ntap
    input  wire [31:0]  cfg_k_depth,         // kh * kw * in_c
    input  wire [31:0]  cfg_in_hw_elems,     // in_h * in_w
    input  wire [31:0]  cfg_tile_tail_hw,    // [31:16]=last_tile_w, [15:0]=last_tile_h
    input  wire [31:0]  cfg_ctrl_load_cfg,   // [31:16]=pad_top_sram_words, [15:0]=load_row_words
    input  wire [31:0]  cfg_ctrl_2d_xfer_0,  // [31:16]=xfer_top_mid, [15:0]=xfer_top_left
    input  wire [31:0]  cfg_ctrl_2d_xfer_1,  // [31:16]=xfer_mid_mid, [15:0]=xfer_mid_left
    input  wire [31:0]  cfg_ctrl_in_stride_b,// in_w * in_c * eb
    input  wire [31:0]  cfg_ctrl_out_stride_b,// out_w * out_c * eb
    input  wire [31:0]  cfg_ctrl_in_first_y, // byte offset for ty==1 in 2D load
    input  wire [31:0]  cfg_ctrl_in_step_y,  // byte step for ty->ty+1 (ty>=1)
    input  wire [31:0]  cfg_ctrl_in_first_x, // byte offset for tx==1 in 2D load
    input  wire [31:0]  cfg_ctrl_in_step_x,  // byte step for tx->tx+1 (tx>=1)
    input  wire [31:0]  cfg_ctrl_out_step_y, // tile_h * nhwc_out_row_bytes
    input  wire [31:0]  cfg_ctrl_out_step_x, // tile_w * out_c * eb
    input  wire [31:0]  cfg_ctrl_out_row_w,  // [31:16]=last_out_row_words, [15:0]=pad_out_row_words
    input  wire [31:0]  cfg_ctrl_out_xfer_0, // [31:16]=out_words_01, [15:0]=out_words_00
    input  wire [31:0]  cfg_ctrl_out_xfer_1, // [31:16]=out_words_11, [15:0]=out_words_10
    input  wire [31:0]  cfg_ctrl_last_wgt_w, // final OC-group dense weight words
    input  wire [31:0]  cfg_ctrl_gm_xfer,    // [31:16]=gm_last_xfer_1, [15:0]=gm_last_xfer_0
    input  wire [31:0]  cfg_pool_recip,      // offline Q32 AvgPool reciprocal (0=legacy)
    input  wire [63:0]  cfg_rsz_cstep_h,     // tile_h * in_h * rcp_out_h (Q40)
    input  wire [63:0]  cfg_rsz_cstep_w,     // tile_w * in_w * rcp_out_w (Q40)
    input  wire [31:0]  cfg_super_in_xfer_0, // [31:16]=th*lw*ch_w, [15:0]=th*tw*ch_w
    input  wire [31:0]  cfg_super_in_xfer_1, // [31:16]=lh*lw*ch_w, [15:0]=lh*tw*ch_w
    input  wire [31:0]  cfg_super_in_row_w,  // [31:16]=lw*ch_w, [15:0]=tw*ch_w
    input  wire [31:0]  cfg_super_in_col_w   // [31:16]=lh*ch_w, [15:0]=th*ch_w
);

    // ─── FSM States ───
    localparam S_IDLE         = 6'd0;
    localparam S_LOAD_WGT     = 6'd1;   // DMA: load weights
    localparam S_WAIT_WGT     = 6'd2;
    localparam S_LOAD_ACT     = 6'd3;   // DMA: load activations
    localparam S_WAIT_ACT     = 6'd4;
    localparam S_LOAD_PARAM   = 6'd5;   // DMA: load PPU parameters
    localparam S_WAIT_PARAM   = 6'd6;
    localparam S_COMPUTE      = 6'd7;   // Run compute engine
    localparam S_WAIT_COMP    = 6'd8;
    localparam S_STORE_OUT    = 6'd9;   // DMA: store output
    localparam S_WAIT_STORE   = 6'd10;
    localparam S_DONE         = 6'd11;
    localparam S_ERROR        = 6'd12;
    localparam S_LOAD_ADD_B   = 6'd13;  // DMA: load Add Branch B
    localparam S_WAIT_ADD_B   = 6'd14;
    localparam S_WAIT_PREFETCH= 6'd15;  // DB_EN: wait for prefetch DMA to complete
    localparam S_TILE_STORE   = 6'd16;  // Per-tile store: fire 2D DMA store for current tile
    localparam S_TILE_STORE_WAIT = 6'd17; // Per-tile store: wait for DMA done
    localparam S_RELOAD_WGT     = 6'd18; // Per-oc_group: reload weights
    localparam S_WAIT_RELOAD_WGT= 6'd19;
    localparam S_RELOAD_PARAM   = 6'd20; // Per-oc_group: reload PPU params (for out_c > param SRAM capacity)
    localparam S_WAIT_RELOAD_PARAM=6'd21;
    localparam S_DWS_RELOAD_WGT     = 6'd22; // DW stream: reload 16-ch weight block
    localparam S_DWS_RELOAD_WGT_WAIT= 6'd23;
    localparam S_DWS_RELOAD_ACT     = 6'd24; // DW stream: reload 16-ch act slice (2D)
    localparam S_DWS_RELOAD_ACT_WAIT= 6'd25;
    localparam S_DWS_RELOAD_ACK     = 6'd26; // DW stream: wait oc_group_done deassert
    localparam S_RELOAD_ACK         = 6'd27; // per-OC reload: wait oc_group_done deassert
    localparam S_GROUP_LOAD_ACT     = 6'd28; // group-major: reload tile(0,0) activation
    localparam S_GROUP_LOAD_ACT_WAIT= 6'd29;
    localparam S_WAIT_NEXT_PARAM    = 6'd30;
    localparam S_SUPER_SLOT_WAIT     = 6'd31;
    localparam S_SUPER_VALIDATE      = 6'd32;
    localparam S_SUPER_LOAD_WGT      = 6'd33;
    localparam S_SUPER_WAIT_WGT      = 6'd34;
    localparam S_SUPER_LOAD_PARAM    = 6'd35;
    localparam S_SUPER_WAIT_PARAM    = 6'd36;
    localparam S_SUPER_TILE_SETUP    = 6'd37;
    localparam S_SUPER_TILE_SLOT0    = 6'd38;
    localparam S_SUPER_LOAD_ACT      = 6'd39;
    localparam S_SUPER_WAIT_ACT      = 6'd40;
    localparam S_SUPER_START_COMP    = 6'd41;
    localparam S_SUPER_WAIT_COMP     = 6'd42;
    localparam S_SUPER_STAGE_WAIT    = 6'd43;
    localparam S_SUPER_STORE         = 6'd44;
    localparam S_SUPER_WAIT_STORE    = 6'd45;
    localparam S_SUPER_NEXT_TILE     = 6'd46;
    localparam S_SUPER_STAGE_PARAM   = 6'd47;
    localparam S_SUPER_STAGE_WAIT_PARAM = 6'd48;
    localparam S_SUPER_LOAD_RES      = 6'd49;
    localparam S_SUPER_WAIT_RES      = 6'd50;

    localparam ST_IDLE = 2'd0;
    localparam ST_FIRE = 2'd1;
    localparam ST_WAIT = 2'd2;

    reg [5:0] state;
    reg       aborted;  // Latched abort flag — prevents auto-restart in S_DONE
    reg [1:0] super_load_slot;
    reg [1:0] super_stage;
    reg [31:0] super_wgt_base0, super_wgt_end0;
    reg [31:0] super_wgt_base1, super_wgt_end1;
    reg [31:0] super_wgt_base2, super_wgt_end2;
    reg [31:0] super_param_base0, super_param_end0;
    reg [31:0] super_param_base1, super_param_end1;
    reg [31:0] super_param_base2, super_param_end2;
    reg [15:0] super_full_h, super_full_w;
    reg [15:0] super_in_c, super_mid_c, super_out_c;
    reg [15:0] super_tile_h, super_tile_w;
    reg [15:0] super_tiles_h, super_tiles_w;
    wire [1:0] super_last_slot = ctrl_super_has_add ? 2'd3 : 2'd2;

    // Per-channel param size: 4 words (16 bytes) per channel
    wire [15:0] param_words = (cfg_layer_mode[3:0] == 4'd4
                               || cfg_layer_mode[3:0] == 4'd7
                               || cfg_layer_mode[3:0] == 4'd8)
                              ? cfg_param_count        // Add/Concat/Mul: direct word count
                              : cfg_param_count * 4;  // Conv2D: 4 words per channel

    // Param SRAM capacity = PARAM_DEPTH = SPAD_KB*16 words. Params are read
    // 4 words/channel, so only (SPAD_KB*16/4) channels fit at once. When a
    // layer's channel count exceeds this (e.g. model_e L30 FC out_c=1000 > 768),
    // the params must be reloaded per oc_group (like per-OC weight reload).
    wire param_needs_reload = ({17'd0, param_words} > PARAM_DEPTH);
    localparam [15:0] PARAM_HALF = PARAM_DEPTH / 2;
    reg  param_ping_pong;
    wire param_pp_en;
    wire [31:0] effective_param_base = cfg_param_sram_base
                                     + ((param_pp_en ? param_ping_pong : cfg_param_bank)
                                        ? {16'd0, PARAM_HALF} : 32'd0);
    assign compute_param_base = effective_param_base[15:0];
    wire next_param_eligible = cfg_next_param_en
                             && (cfg_next_param_words != 0)
                             && (cfg_next_param_words <= PARAM_HALF)
                             && (param_words <= PARAM_HALF)
                             && (cfg_dma_wgt_per_oc == 32'd0)
                             && (cfg_next_param_bank != cfg_param_bank)
                             && (cfg_tile_h == 0)
                             && (cfg_tile_w == 0);

    // Element byte scaling helper: x * (cfg_int16 ? 2 : 1) without inferring $mul
    function [31:0] sh_esz32;
        input [31:0] v;
        input        is16;
        begin
            sh_esz32 = is16 ? {v[30:0], 1'b0} : v;
        end
    endfunction

    // Weight words = wgt_size / 4 (32-bit to handle large models)
    wire [31:0] eff_wgt_depth = (cfg_wgt_depth != 32'd0) ? cfg_wgt_depth : WGT_DEPTH;
    wire [15:0] eff_wgt_half  = eff_wgt_depth[16:1];
    wire [31:0] wgt_words = cfg_dma_wgt_size >> 2;
    wire        wgt_k_slice = cfg_wgt_layout && cfg_dma_wgt_per_oc[31]
                            && (cfg_layer_mode[3:0] == 4'd0
                                || cfg_layer_mode[3:0] == 4'd2
                                || cfg_layer_mode[3:0] == 4'd6);
    wire        wgt_half_cap = cfg_dma_wgt_per_oc[30] && !cfg_dma_wgt_per_oc[31];
    wire [31:0] wgt_group_stride = wgt_k_slice
                                 ? {1'b0, cfg_dma_wgt_per_oc[30:0]}
                                 : {2'b0, cfg_dma_wgt_per_oc[29:0]};
    // 7-bit shift-add helper (replaces 32x7 combinational $mul for <=64-ch OC groups)
    function [31:0] mul32x7;
        input [31:0] a;
        input [6:0]  b;
        begin
            mul32x7 = (b[0] ? a        : 32'd0)
                    + (b[1] ? (a << 1) : 32'd0)
                    + (b[2] ? (a << 2) : 32'd0)
                    + (b[3] ? (a << 3) : 32'd0)
                    + (b[4] ? (a << 4) : 32'd0)
                    + (b[5] ? (a << 5) : 32'd0)
                    + (b[6] ? (a << 6) : 32'd0);
        end
    endfunction

    wire [15:0] dw_k_elems16  = cfg_kernel_vol[15:0];
    wire [31:0] dw_k_elems    = {16'd0, dw_k_elems16};
    wire [31:0] dense_k_elems = cfg_k_depth;
    wire [31:0] dense_k_bytes = sh_esz32(dense_k_elems, cfg_int16);
    wire [31:0] wgt_capacity_bytes = wgt_half_cap ? (eff_wgt_depth << 1) : (eff_wgt_depth << 2);
    wire [6:0] row_dense_grp =
        ((dense_k_bytes << 6) <= wgt_capacity_bytes) ? 7'd64 :
        ((dense_k_bytes << 5) <= wgt_capacity_bytes) ? 7'd32 :
        ((dense_k_bytes << 4) <= wgt_capacity_bytes) ? 7'd16 :
        ((dense_k_bytes << 3) <= wgt_capacity_bytes) ? 7'd8  :
        ((dense_k_bytes << 2) <= wgt_capacity_bytes) ? 7'd4  :
        ((dense_k_bytes << 1) <= wgt_capacity_bytes) ? 7'd2  :
        ( dense_k_bytes       <= wgt_capacity_bytes) ? 7'd1  : 7'd0;
    wire [2:0] row_dense_sh =
        ((dense_k_bytes << 6) <= wgt_capacity_bytes) ? 3'd6 :
        ((dense_k_bytes << 5) <= wgt_capacity_bytes) ? 3'd5 :
        ((dense_k_bytes << 4) <= wgt_capacity_bytes) ? 3'd4 :
        ((dense_k_bytes << 3) <= wgt_capacity_bytes) ? 3'd3 :
        ((dense_k_bytes << 2) <= wgt_capacity_bytes) ? 3'd2 :
        ((dense_k_bytes << 1) <= wgt_capacity_bytes) ? 3'd1 : 3'd0;
    wire [6:0] row_ctrl_group = ((cfg_layer_mode[3:0] == 4'd1) || wgt_k_slice)
                              ? 7'd64 : row_dense_grp;
    wire [2:0] row_ctrl_sh    = ((cfg_layer_mode[3:0] == 4'd1) || wgt_k_slice)
                              ? 3'd6 : row_dense_sh;
    wire [31:0] row_group_bytes    = sh_esz32({25'd0, row_ctrl_group}, cfg_int16);
    wire [31:0] in_pixel_bytes     = sh_esz32({16'd0, cfg_in_c}, cfg_int16);
    wire [31:0] output_pixel_bytes = sh_esz32({16'd0, cfg_out_c}, cfg_int16);
    // Bit 1 requests group-major traversal. Restrict it to the dense row path
    // and word-aligned channel slices: the 32-bit DMA must never need a
    // read-modify-write at a pixel boundary. K-sliced groups have an inner
    // reload protocol and intentionally retain the normal tile-major order.
    assign group_major_en = cfg_dma_store_mode[1]
                          && cfg_dma_store_mode[0]
                          && (cfg_layer_mode[3:0] == 4'd0)
                          && (cfg_tile_h != 16'd0)
                          && (cfg_dma_wgt_per_oc != 0)
                          && !wgt_k_slice
                          && (row_ctrl_group != 0)
                          && (row_group_bytes[1:0] == 2'd0)
                          && (output_pixel_bytes[1:0] == 2'd0);

    // Input words = in_size / 4
    wire [15:0] in_words = cfg_dma_in_size[17:2];

    // Both ping/pong and single-buffer PTS reload one spatial tile at a time.
    wire [15:0] tile_in_words = ((cfg_tile_h != 16'd0)
                                 && (cfg_tile_in_size[17:2] != 0))
                                ? cfg_tile_in_size[17:2]
                                : in_words;

    // Output words = out_size / 4
    wire [15:0] out_words = cfg_dma_out_size[17:2];

    // IFM and OFM come from the elastic multi-bank pool; cfg_act_bank_offset
    // and cfg_ofm_bank_offset carry half of Partition 0 and Partition 1 depths
    // in 32-bit words, so {half, 1'b0} gives each partition's active depth.
    wire [31:0] p0_depth_w = {15'd0, cfg_act_bank_offset, 1'b0};
    wire [31:0] p1_depth_w = {15'd0, cfg_ofm_bank_offset, 1'b0};
    wire        swap_next = skip_act_load ? ~act_role_swap : 1'b0;
    wire [15:0] ifm_half_now = act_role_swap ? cfg_ofm_bank_offset : cfg_act_bank_offset;
    wire [15:0] ofm_half_now = act_role_swap ? cfg_act_bank_offset : cfg_ofm_bank_offset;
    wire [15:0] ifm_half_chk = swap_next ? cfg_ofm_bank_offset : cfg_act_bank_offset;
    wire [15:0] ofm_half_chk = swap_next ? cfg_act_bank_offset : cfg_ofm_bank_offset;
    wire [31:0] ifm_cap = db_en ? {16'd0, ifm_half_chk}
                                : (swap_next ? p1_depth_w : p0_depth_w);
    wire [31:0] ofm_cap = db_en ? {16'd0, ofm_half_chk}
                                : (swap_next ? p0_depth_w : p1_depth_w);
    wire [15:0] full_ks_cap = cfg_int16 ? eff_wgt_depth[20:5]
                                        : eff_wgt_depth[19:4];
    wire [15:0] half_ks_cap = {1'b0, full_ks_cap[15:1]};
    wire [15:0] row_ks_cap  = ks_pp_en ? half_ks_cap : full_ks_cap;
    wire [31:0] row_k_rem = dense_k_elems - {16'd0, wgt_k_start};
    wire [15:0] row_ks_len = (row_k_rem > {16'd0, row_ks_cap})
                           ? row_ks_cap : row_k_rem[15:0];
    wire [15:0] row_group_base_ch = (row_ctrl_group == 7'd0) ? 16'd0
                                  : (oc_group_idx << row_ctrl_sh);
    wire [15:0] row_group_nch =
        (cfg_out_c > row_group_base_ch + {9'd0, row_ctrl_group})
                                                  ? {9'd0, row_ctrl_group}
                                                  : (cfg_out_c - row_group_base_ch);
    wire [15:0] init_dense_nch = (cfg_out_c < {9'd0, row_ctrl_group})
                               ? cfg_out_c : {9'd0, row_ctrl_group};
    // Shared K-slice / dense-group word multiplier across disjoint FSM states:
    // S_IDLE/S_LOAD_WGT (initial group), S_RELOAD_WGT (reload group), S_WAIT_COMP (prefetch group).
    reg  [15:0] cur_oc_grp;
    reg  [15:0] cur_ks0;
    wire [15:0] next_oc_grp = cur_oc_grp + 16'd1;
    wire [31:0] cur_oc_base_ch32  = (row_ctrl_group == 7'd0) ? 32'd0
                                  : ({16'd0, cur_oc_grp} << row_ctrl_sh);
    wire [31:0] next_oc_base_ch32 = (row_ctrl_group == 7'd0) ? 32'd0
                                  : ({16'd0, next_oc_grp} << row_ctrl_sh);
    wire [15:0] cur_wgt_nch =
        ({16'd0, cfg_out_c} > cur_oc_base_ch32 + {25'd0, row_ctrl_group})
            ? {9'd0, row_ctrl_group}
            : (cfg_out_c - cur_oc_base_ch32[15:0]);
    wire [15:0] next_wgt_nch =
        ({16'd0, cfg_out_c} > next_oc_base_ch32 + {25'd0, row_ctrl_group})
            ? {9'd0, row_ctrl_group}
            : (cfg_out_c - next_oc_base_ch32[15:0]);
    wire [31:0] init_ks_elems      = (dense_k_elems > {16'd0, row_ks_cap})
                                   ? {16'd0, row_ks_cap} : dense_k_elems;
    wire [31:0] cur_ks_next32      = {16'd0, cur_ks0} + {16'd0, row_ks_cap};
    wire        ks_has_more_in_grp = ks_pp_en && (cur_ks_next32 < dense_k_elems);
    wire        grp_has_more_in_tile = (next_oc_base_ch32 < {16'd0, cfg_out_c});
    wire [31:0] pf_ks_rem = dense_k_elems - cur_ks_next32;
    wire [15:0] pf_ks_len = ks_has_more_in_grp
                          ? ((pf_ks_rem > {16'd0, row_ks_cap}) ? row_ks_cap : pf_ks_rem[15:0])
                          : init_ks_elems[15:0];
    wire [15:0] pf_wgt_nch = ks_has_more_in_grp   ? cur_wgt_nch
                           : grp_has_more_in_tile ? next_wgt_nch
                           : init_dense_nch;
    wire [15:0] sel_dense_nch = (state == S_RELOAD_WGT) ? row_group_nch
                              : ((state == S_IDLE) || (state == S_LOAD_WGT)) ? init_dense_nch
                              : pf_wgt_nch;
    wire [31:0] sel_dense_k   = wgt_k_slice
                              ? ((state == S_RELOAD_WGT) ? {16'd0, row_ks_len}
                               : ((state == S_IDLE) || (state == S_LOAD_WGT)) ? init_ks_elems
                               : {16'd0, pf_ks_len})
                              : dense_k_elems;
    wire [31:0] shared_dense_wgt_words =
        sh_esz32(mul32x7(sel_dense_k, sel_dense_nch[6:0]), cfg_int16) >> 2;
    wire [31:0] row_slice_words = shared_dense_wgt_words;
    wire [31:0] row_group_words = shared_dense_wgt_words;
    // ─── Fusion control bits & op-type decode ───
    wire fuse_start = cfg_dma_ctrl[1];
    wire fuse_mid   = cfg_dma_ctrl[2];
    wire fuse_end   = cfg_dma_ctrl[3];
    wire skip_act_load = (fuse_mid | fuse_end) & (cfg_tile_h == 16'd0);
    wire skip_store    = (fuse_start | fuse_mid) & (cfg_tile_h == 16'd0);
    wire is_add_op     = (cfg_layer_mode[3:0] == 4'd4);
    wire is_concat_op  = (cfg_layer_mode[3:0] == 4'd7);
    wire is_mul_op     = (cfg_layer_mode[3:0] == 4'd8);
    wire is_dual_in    = is_add_op || (is_mul_op && (cfg_dma_wgt_size == 32'd0));

    // ─── DW / Global-Pool slice-streaming detect ───
    localparam integer ASZ_SH = $clog2(`ARRAY_SIZE);
    wire [31:0] in_hw_elems      = cfg_in_hw_elems;
    wire        dw_stream        = (cfg_layer_mode[3:0] == 4'd1) && (cfg_tile_h == 16'd0)
                                && ({8'd0, cfg_kernel_h} == cfg_in_h)
                                && ({8'd0, cfg_kernel_w} == cfg_in_w)
                                && (cfg_out_h == 16'd1) && (cfg_out_w == 16'd1)
                                && ((cfg_dma_in_size >> 2) > IFM_DEPTH);
    wire        pool_stream      = (cfg_layer_mode[3:0] == 4'd3) && cfg_pool_cfg[20]
                                && (cfg_tile_h == 16'd0)
                                && ((cfg_dma_in_size >> 2) > IFM_DEPTH);
    wire        pool_vec_aligned = cfg_int16
                                 ? ((cfg_out_c >= 16'd32) && (cfg_out_c[4:0] == 5'd0))
                                 : ((cfg_out_c >= 16'd64) && (cfg_out_c[5:0] == 6'd0));
    wire        pool_vec_stream  = pool_stream && pool_vec_aligned
                                 && (cfg_in_h <= 16'd16) && (cfg_in_w <= 16'd16);
    wire        slice_stream     = dw_stream | pool_stream;
    wire [15:0] dws_row_len      = pool_vec_stream ? 16'd16
                                 : (cfg_int16 ? (`ARRAY_SIZE >> 1) : (`ARRAY_SIZE >> 2));
    wire [15:0] dws_row_count    = in_hw_elems[15:0];
    wire [31:0] dws_stride       = in_pixel_bytes;
    wire [31:0] dws_act_words32  = pool_vec_stream ? (in_hw_elems << 4)
                                 : (cfg_int16 ? (in_hw_elems << (ASZ_SH - 1))
                                              : (in_hw_elems << (ASZ_SH - 2)));
    wire [31:0] dws_wgt_words32  = sh_esz32(dw_k_elems << (ASZ_SH - 2), cfg_int16);
    wire [15:0] dws_wgt_words    = dws_wgt_words32[15:0];

    wire [31:0] initial_wgt_words = dw_stream ? {16'd0, dws_wgt_words}
                                : wgt_k_slice
                                  ? (sh_esz32(init_ks_elems << 6, cfg_int16) >> 2)
                                : ((cfg_dma_wgt_per_oc != 0)
                                   ? ((cfg_wgt_layout
                                       && (cfg_layer_mode[3:0] == 4'd0
                                           || cfg_layer_mode[3:0] == 4'd2
                                           || cfg_layer_mode[3:0] == 4'd6))
                                      ? shared_dense_wgt_words
                                      : wgt_group_stride)
                                   : wgt_words);
    // Dense row groups are 64/32/16/8/... channels depending on what fits
    // WGT SRAM. Vectorized global-pool streaming reloads 64ch INT8 / 32ch INT16.
    wire        row_param_grp = cfg_wgt_layout && !dw_stream
                             && ((cfg_layer_mode[3:0] == 4'd0)
                                 || (cfg_layer_mode[3:0] == 4'd2)
                                 || (cfg_layer_mode[3:0] == 4'd6)
                                 || ((cfg_layer_mode[3:0] == 4'd1)
                                     && (dw_k_elems != 32'd0)));
    wire [15:0] param_grp_words = row_param_grp
                                ? ({9'd0, row_ctrl_group} << 2)
                                : pool_vec_stream
                                ? (cfg_int16 ? 16'd128 : 16'd256)
                                : (`ARRAY_SIZE * 4);
    wire [31:0] initial_param_words = param_needs_reload ? {16'd0, param_grp_words}
                                                         : {16'd0, param_words};
    wire [15:0] padded_tile_out_row_words = (cfg_ctrl_out_row_w[15:0] != 16'd0)
                                          ? cfg_ctrl_out_row_w[15:0]
                                          : cfg_dma_tile_out_size[17:2];
    wire [31:0] output_tile_words = (cfg_ctrl_out_xfer_0[15:0] != 16'd0)
                                  ? {16'd0, cfg_ctrl_out_xfer_0[15:0]}
                                  : {16'd0, cfg_dma_tile_out_size[17:2]};
    wire [31:0] active_input_words = (cfg_tile_h != 0)
                                   ? {16'd0, tile_in_words}
                                   : (cfg_dma_in_size >> 2);
    wire [31:0] active_output_words = (cfg_tile_h != 0)
                                    ? output_tile_words
                                    : (cfg_dma_out_size >> 2);
    wire [31:0] output_sram_base = is_dual_in ? 32'd0
                                 : slice_stream ? `DW_STREAM_OUT_BASE
                                 : {16'd0, cfg_out_base};
    // Dense conv, deconv, and FC run on the 64-lane row and need a K-major group.
    // Conv/Deconv require one spatial tap to fit an activation strip (in_c <= 1024).
    // FC may be longer: the row slices it.
    wire        conv_on_row   = cfg_wgt_layout
                             && (cfg_layer_mode[3:0] == 4'd0)
                             && ({16'd0, cfg_in_c} <= 16'd1024)
                             && (row_dense_grp != 7'd0)
                             && (kd_elems32 != 32'd0);
    wire        deconv_on_row = cfg_wgt_layout
                             && (cfg_layer_mode[3:0] == 4'd6)
                             && ({16'd0, cfg_in_c} <= 16'd1024)
                             && (row_dense_grp != 7'd0)
                             && (kd_elems32 != 32'd0);
    wire        fc_on_row     = cfg_wgt_layout
                             && (cfg_layer_mode[3:0] == 4'd2)
                             && (row_dense_grp != 7'd0)
                             && (kd_elems32 != 32'd0);
    wire        no_engine     = ((cfg_layer_mode[3:0] == 4'd6) && !deconv_on_row)
                             || ((cfg_layer_mode[3:0] == 4'd2) && !fc_on_row)
                             || ((cfg_layer_mode[3:0] == 4'd0) && !conv_on_row);
    // Guard helpers (evaluated at S_IDLE, see E4-E7 below)
    wire [31:0] kd_elems32  = dense_k_elems;
    wire [31:0] pool_cnt32  = in_hw_elems;
    wire        avg_gpool_bad_cnt = (cfg_layer_mode[3:0] == 4'd3)
                                 && cfg_pool_cfg[0] && !cfg_pool_cfg[1] && cfg_pool_cfg[20]
                                 && (cfg_pool_recip == 32'd0)
                                 && !((pool_cnt32 <= 32'd16) || (pool_cnt32 == 32'd25)
                                   || (pool_cnt32 == 32'd36) || (pool_cnt32 == 32'd49)
                                   || (pool_cnt32 == 32'd64));

    // Concat phase-2 out-region preload geometry. The preload source is the
    // previous concat phase's DDR output — a full out_c-wide NHWC tensor —
    // NOT this layer's in_c-wide input, so it needs output-geometry DMA
    // parameters (row pitch/stride in out_c, per-tile offset in out_c).
    wire [31:0] nhwc_row_stride     = (cfg_dma_out_stride != 32'd0)
                                    ? cfg_dma_out_stride : cfg_ctrl_out_stride_b;
    wire [31:0] concat_b_row_stride = nhwc_row_stride;
    wire [15:0] concat_b_row_len    = padded_tile_out_row_words;
    wire [15:0] concat_b_xfer_words = (cfg_tile_h != 16'd0)
                                      ? output_tile_words[15:0]
                                      : out_words;

    // ─── Double-buffer control ───
    wire db_en = cfg_dma_ctrl[0];
    wire per_tile_store_en = cfg_dma_store_mode[0];  // Per-tile store to NHWC DDR layout

    // Add and Concat park branch B in the IFM region alongside branch A, so
    // under DB_EN both tensors have to fit the same half. Counting only the
    // A transfer let a 19x20x32 Add tile (3040 words A + 3040 words B) pass
    // the 3072-word half check and overwrite the other half, which is where
    // the next tile's prefetch had just landed.
    wire [31:0] add_b_words = is_concat_op ? {16'd0, concat_b_xfer_words}
                                           : {16'd0, tile_in_words};
    wire [31:0] ifm_need_words = active_input_words
                               + ((is_dual_in
                                   || (is_concat_op && cfg_dma_add_b_addr != 0))
                                  ? add_b_words : 32'd0);

    reg        prefetch_active;     // Prefetch DMA is in flight
    reg        prefetch_pending;    // Flag flip pending after prefetch completes
    reg        prefetch_ready;      // Next tile is already resident in ~ping_pong_flag
    reg        prefetch_b_step;     // Add branch-B half of background prefetch in flight
    reg        tile_done_latched;   // Compute finished tile while bg DMA still in flight
    reg        pts_td_latched;      // PTS tile_done waiting for prior bg store/wgt pf
    reg        comp_done_latched;   // Final tile finished while previous bg store in flight
    reg        bg_store_active;     // Current tile store overlaps next-tile compute

    // Weight + Param SRAM ping-pong background prefetch state
    reg        wgt_ping_pong;
    reg        wgt_pf_active;
    reg        wgt_pf_ready;
    reg        wgt_pf_param_step;
    reg        wgt_pf_new_grp;
    reg [15:0] wgt_pf_grp_idx;
    reg [31:0] wgt_pf_grp_off_b;
    reg [15:0] wgt_pf_ks0;

    // Dedicated Store DMA sub-FSM state
    reg [1:0]  st_state;
    reg        st_bank;
    reg        st_group_major;
    reg        sb_wait_st_done;
    reg [31:0] st_ddr_offset;
    reg [31:0] st_nhwc_row_stride;
    reg [31:0] st_group_offset;
    reg [15:0] st_row_len;
    reg [15:0] st_row_count;
    reg [15:0] st_pixel_w;
    reg [15:0] st_src_stride;
    reg [15:0] st_spatial_row;
    wire       st_busy = (st_state != ST_IDLE);
    assign     st_dma_active = st_busy;
    reg [31:0] next_tile_ddr_addr;  // Running DDR address for next tile's input
    reg [31:0] cur_tile_ddr_offset; // Current tile's DDR offset from base
    reg [15:0] next_sram_offset;    // SRAM offset for prefetch target bank
    reg        add_b_reload;        // 1=Add B reload after compute_done (→ S_STORE_OUT)
    reg        store_bank;          // Bank to store from (final tile's ping_pong)
    reg        last_tile_store;     // 1=S_TILE_STORE is for final tile (→ S_DONE, no prefetch)
    reg        next_param_active;
    reg [31:0] r_tile_ddr_offset;   // Precomputed tile DDR offset (registered)
    reg [31:0] r_nhwc_row_stride;   // Precomputed NHWC row stride (registered)
    reg [15:0] r_tile_row_len;      // Precomputed tile row length (registered)
    reg [15:0] r_tile_row_count;    // Precomputed tile row count (registered)
    reg [15:0] r_tile_pixel_w;      // Clipped tile width for group-channel scatter
    reg [15:0] r_store_src_stride;  // SRAM words between adjacent NHWC pixels
    reg [31:0] r_store_group_offset;// Byte offset of completed OC group in a pixel
    reg [15:0] store_spatial_row;   // Spatial row currently being scattered
    reg [15:0] st_xfer_words;       // Latched DMA xfer_len for ST_FIRE
    reg [15:0] r_tile_xfer_words;   // Latched DMA xfer_len for S_TILE_STORE
    reg [31:0] st_ddr_row_acc;      // Running DDR row byte offset in ST_FIRE/ST_WAIT
    reg [15:0] st_sram_row_acc;     // Running SRAM row word offset in ST_FIRE/ST_WAIT
    reg [15:0] st_sram_row_step;    // SRAM words per spatial row in group-major ST_FIRE
    reg [31:0] store_ddr_row_acc;   // Running DDR row byte offset in S_TILE_STORE
    reg [15:0] store_sram_row_acc;  // Running SRAM row word offset in S_TILE_STORE
    reg [15:0] r_sram_row_step;     // SRAM words per spatial row in group-major S_TILE_STORE
    reg [31:0] cur_wgt_grp_off_b;   // Running byte offset of cur_oc_grp
    reg [31:0] dws_wgt_off_b;       // Running byte offset for S_DWS_RELOAD_WGT
    reg [31:0] super_in_stride_r;   // Frozen slot-0 full input row stride (bytes)

    // ─── Per-tile raster step-accumulators (replace 2D tile coordinate multiplies) ───
    reg [15:0] tile_y_seq, tile_x_seq;  // Current tile indices
    reg [15:0] cur_out_y, cur_out_x;    // tile_y_seq * tile_h, tile_x_seq * tile_w
    reg [31:0] cur_in_row_ddr, cur_in_col_ddr;   // Current tile 2D input DDR row/col offsets
    reg [31:0] cur_out_row_ddr, cur_out_col_ddr; // Current tile 2D output DDR row/col offsets
    reg [55:0] cur_rsz_q40_h, cur_rsz_q40_w;     // Current tile Q40 scaled Resize origins

    // Frozen slot-0 geometry. Expand owns a one-pixel halo on every side;
    // only the in-image rectangle is fetched from DDR.
    wire [15:0] super_out_y = cur_out_y;
    wire [15:0] super_out_x = cur_out_x;
    wire        super_is_last_y = (tile_y_seq + 16'd1 >= super_tiles_h);
    wire        super_is_last_x = (tile_x_seq + 16'd1 >= super_tiles_w);
    wire [15:0] super_final_h = ((super_full_h - super_out_y) < super_tile_h)
                              ? (super_full_h - super_out_y) : super_tile_h;
    wire [15:0] super_final_w = ((super_full_w - super_out_x) < super_tile_w)
                              ? (super_full_w - super_out_x) : super_tile_w;
    wire [15:0] super_expand_h = super_final_h + 16'd2;
    wire [15:0] super_expand_w = super_final_w + 16'd2;
    wire [15:0] super_valid_y0 = (super_out_y == 0)
                               ? 16'd0 : super_out_y - 16'd1;
    wire [16:0] super_valid_y1_wide = {1'b0, super_out_y}
                                    + {1'b0, super_final_h} + 17'd1;
    wire [15:0] super_valid_y1 = (super_valid_y1_wide > {1'b0, super_full_h})
                               ? super_full_h : super_valid_y1_wide[15:0];
    wire [15:0] super_valid_h = super_valid_y1 - super_valid_y0;
    wire [15:0] super_in_ch_words = super_in_c >> 2;
    wire [1:0]  super_dh = (super_tiles_h <= 16'd1) ? 2'd0
                         : ((tile_y_seq == 16'd0) || super_is_last_y) ? 2'd1 : 2'd2;
    wire [1:0]  super_dw = (super_tiles_w <= 16'd1) ? 2'd0
                         : ((tile_x_seq == 16'd0) || super_is_last_x) ? 2'd1 : 2'd2;
    wire [15:0] super_w_chw = super_is_last_x ? cfg_super_in_row_w[31:16] : cfg_super_in_row_w[15:0];
    wire [15:0] super_h_chw = super_is_last_y ? cfg_super_in_col_w[31:16] : cfg_super_in_col_w[15:0];
    wire [15:0] super_hw_chw = super_is_last_y
                             ? (super_is_last_x ? cfg_super_in_xfer_1[31:16] : cfg_super_in_xfer_1[15:0])
                             : (super_is_last_x ? cfg_super_in_xfer_0[31:16] : cfg_super_in_xfer_0[15:0]);
    wire [15:0] super_expand_row_words = super_w_chw + (super_in_ch_words << 1);
    wire [15:0] super_valid_row_words  = super_w_chw
                                       + ((super_dw == 2'd2) ? (super_in_ch_words << 1)
                                        : (super_dw == 2'd1) ? super_in_ch_words : 16'd0);
    wire [15:0] super_dh_term = (super_dh == 2'd2) ? (super_w_chw << 1)
                              : (super_dh == 2'd1) ? super_w_chw : 16'd0;
    wire [15:0] super_dw_term = (super_dw == 2'd2) ? (super_h_chw << 1)
                              : (super_dw == 2'd1) ? super_h_chw : 16'd0;
    wire [15:0] super_dhdw_term = ((super_dh == 2'd0) || (super_dw == 2'd0)) ? 16'd0
                                : ((super_dh == 2'd2) && (super_dw == 2'd2)) ? (super_in_ch_words << 2)
                                : ((super_dh == 2'd2) || (super_dw == 2'd2)) ? (super_in_ch_words << 1)
                                                                             : super_in_ch_words;
    wire [15:0] super_valid_xfer_words = super_hw_chw + super_dh_term + super_dw_term + super_dhdw_term;
    wire [15:0] super_input_sram_pad =
        ((super_out_y == 0) ? super_expand_row_words : 16'd0)
        + ((super_out_x == 0) ? super_in_ch_words : 16'd0);
    wire [31:0] super_full_in_stride  = super_in_stride_r;
    wire [31:0] super_full_out_stride = cfg_ctrl_out_stride_b;
    wire [15:0] super_res_row_words   = super_is_last_x ? cfg_ctrl_out_row_w[31:16] : cfg_ctrl_out_row_w[15:0];
    wire [15:0] super_res_xfer_words  = super_is_last_y
                                      ? (super_is_last_x ? cfg_ctrl_out_xfer_1[31:16] : cfg_ctrl_out_xfer_1[15:0])
                                      : (super_is_last_x ? cfg_ctrl_out_xfer_0[31:16] : cfg_ctrl_out_xfer_0[15:0]);
    wire [31:0] super_input_ddr_offset  = cur_in_row_ddr + cur_in_col_ddr;
    wire [31:0] super_output_ddr_offset = cur_out_row_ddr + cur_out_col_ddr;

    // 2D DMA load parameters from offline precomputed CSRs:
    wire is_resize = (cfg_layer_mode[3:0] == 4'd5);
    wire [15:0] tile_in_h_calc  = cfg_tile_in_hw[31:16];
    wire [31:0] load_row_len    = {16'd0, cfg_ctrl_load_cfg[15:0]};
    wire [15:0] pad_top_sram_w  = cfg_ctrl_load_cfg[31:16];
    wire [31:0] load_in_stride  = (cfg_dma_in_stride != 32'd0)
                                ? cfg_dma_in_stride : cfg_ctrl_in_stride_b;

    function [15:0] rsz_clamp_rows;
        input [15:0] rows_req;
        input [15:0] in_dim;
        input [15:0] origin;
        reg   [15:0] avail;
        begin
            avail = (origin < in_dim) ? (in_dim - origin) : 16'd1;
            rsz_clamp_rows = (avail < rows_req) ? avail : rows_req;
        end
    endfunction

    // 2D tile DDR address: start of tile (ty,tx) input in NHWC image
    wire use_2d_load = (cfg_tile_h != 16'd0) && (cfg_dma_in_stride != 32'd0);

    // Next tile (ty', tx') raster step-lookahead wires
    wire        wrap_tx_2d = (tile_x_seq + 16'd1 >= cfg_tile_num_w);
    wire [15:0] next_tx_2d = wrap_tx_2d ? 16'd0 : (tile_x_seq + 16'd1);
    wire [15:0] next_ty_2d = wrap_tx_2d ? (tile_y_seq + 16'd1) : tile_y_seq;
    wire        use_cur_2d_idx = (state == S_LOAD_ACT) || (state == S_GROUP_LOAD_ACT)
                              || (state == S_LOAD_ADD_B)
                              || ((state == S_WAIT_COMP) && dma_done && prefetch_active);
    wire [15:0] sel_ty_2d = use_cur_2d_idx ? tile_y_seq : next_ty_2d;
    wire [15:0] sel_tx_2d = use_cur_2d_idx ? tile_x_seq : next_tx_2d;

    wire [55:0] nxt_rsz_q40_w_w = wrap_tx_2d ? 56'd0 : (cur_rsz_q40_w + cfg_rsz_cstep_w[55:0]);
    wire [55:0] nxt_rsz_q40_h_w = wrap_tx_2d ? (cur_rsz_q40_h + cfg_rsz_cstep_h[55:0]) : cur_rsz_q40_h;
    wire [15:0] rsz_cur_ih_org  = cur_rsz_q40_h[55:40];
    wire [15:0] rsz_nxt_ih_org  = nxt_rsz_q40_h_w[55:40];
    wire [15:0] rsz_nxt_iw_org  = nxt_rsz_q40_w_w[55:40];
    wire [15:0] rsz_sel_ih_org  = use_cur_2d_idx ? rsz_cur_ih_org : rsz_nxt_ih_org;

    // 16-step shift-add unit for 2D Tiled Resize next-tile byte offsets & xfer_len
    // (replaces 40-bit restoring dividers and combinational stride multipliers).
    reg         rsz_m_arm;
    reg  [4:0]  rsz_m_cnt;
    reg  [15:0] rsz_m_ih, rsz_m_iw, rsz_m_rows, rsz_m_rlen;
    reg  [31:0] rsz_m_str, rsz_m_pxb;
    reg  [31:0] rsz_nxt_row_off_r, rsz_nxt_col_off_r;
    reg  [15:0] rsz_nxt_xfer_r;
    wire        rsz_m_busy = is_resize && use_2d_load && (rsz_m_arm || (rsz_m_cnt != 5'd0));
    wire [15:0] rsz_nxt_rows_w = rsz_clamp_rows(tile_in_h_calc, cfg_in_h, rsz_nxt_ih_org);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsz_m_cnt         <= 5'd0;
            rsz_m_ih          <= 16'd0;
            rsz_m_iw          <= 16'd0;
            rsz_m_rows        <= 16'd0;
            rsz_m_rlen        <= 16'd0;
            rsz_m_str         <= 32'd0;
            rsz_m_pxb         <= 32'd0;
            rsz_nxt_row_off_r <= 32'd0;
            rsz_nxt_col_off_r <= 32'd0;
            rsz_nxt_xfer_r    <= 16'd0;
        end else if (ctrl_soft_rst) begin
            rsz_m_cnt         <= 5'd0;
            rsz_nxt_row_off_r <= 32'd0;
            rsz_nxt_col_off_r <= 32'd0;
            rsz_nxt_xfer_r    <= 16'd0;
        end else if (rsz_m_arm) begin
            rsz_m_ih          <= rsz_nxt_ih_org;
            rsz_m_iw          <= rsz_nxt_iw_org;
            rsz_m_rows        <= rsz_nxt_rows_w;
            rsz_m_rlen        <= load_row_len[15:0];
            rsz_m_str         <= load_in_stride;
            rsz_m_pxb         <= in_pixel_bytes;
            rsz_nxt_row_off_r <= 32'd0;
            rsz_nxt_col_off_r <= 32'd0;
            rsz_nxt_xfer_r    <= 16'd0;
            rsz_m_cnt         <= 5'd16;
        end else if (rsz_m_cnt != 5'd0) begin
            if (rsz_m_ih[0])   rsz_nxt_row_off_r <= rsz_nxt_row_off_r + rsz_m_str;
            if (rsz_m_iw[0])   rsz_nxt_col_off_r <= rsz_nxt_col_off_r + rsz_m_pxb;
            if (rsz_m_rows[0]) rsz_nxt_xfer_r    <= rsz_nxt_xfer_r    + rsz_m_rlen;
            rsz_m_ih   <= {1'b0, rsz_m_ih[15:1]};
            rsz_m_iw   <= {1'b0, rsz_m_iw[15:1]};
            rsz_m_rows <= {1'b0, rsz_m_rows[15:1]};
            rsz_m_str  <= {rsz_m_str[30:0], 1'b0};
            rsz_m_pxb  <= {rsz_m_pxb[30:0], 1'b0};
            rsz_m_rlen <= {rsz_m_rlen[14:0], 1'b0};
            rsz_m_cnt  <= rsz_m_cnt - 5'd1;
        end
    end

    wire [31:0] nxt_in_col_ddr_w = wrap_tx_2d ? 32'd0
                                 : ((tile_x_seq == 16'd0) ? cfg_ctrl_in_first_x
                                                          : (cur_in_col_ddr + cfg_ctrl_in_step_x));
    wire [31:0] nxt_in_row_ddr_w = wrap_tx_2d
                                 ? ((tile_y_seq == 16'd0) ? cfg_ctrl_in_first_y
                                                          : (cur_in_row_ddr + cfg_ctrl_in_step_y))
                                 : cur_in_row_ddr;
    wire [31:0] next_row_addr_off    = is_resize ? rsz_nxt_row_off_r : nxt_in_row_ddr_w;
    wire [31:0] next_col_addr_off    = is_resize ? rsz_nxt_col_off_r : nxt_in_col_ddr_w;
    wire [31:0] next_tile_in_addr_2d = cfg_dma_in_addr + next_row_addr_off + next_col_addr_off;

    // Row extent per tile (Resize clamps to the rows that exist; shared via sel_ty_2d).
    wire [15:0] sel_row_count    = is_resize ?
        rsz_clamp_rows(tile_in_h_calc, cfg_in_h, rsz_sel_ih_org) : tile_in_h_calc;
    wire [15:0] load_row_count   = sel_row_count;
    wire [15:0] next_row_count   = sel_row_count;
    wire [15:0] rsz_sel_total_w  = use_cur_2d_idx ? cfg_ctrl_2d_xfer_0[15:0] : rsz_nxt_xfer_r;

    // Border tiles: 2D DMA lands in-bounds pixels at the packed-tile SRAM offset
    wire [15:0] pad_left_words_16 = cfg_kernel_vol[31:16];
    wire [15:0] sel_pad_top      = (use_2d_load && sel_ty_2d == 16'd0) ? {8'd0, cfg_pad_top} : 16'd0;
    wire [15:0] sel_pad_left     = (use_2d_load && sel_tx_2d == 16'd0) ? pad_left_words_16 : 16'd0;
    wire [15:0] sel_2d_row_len   = load_row_len[15:0] - sel_pad_left;
    wire [15:0] sel_2d_row_cnt   = sel_row_count - sel_pad_top;
    wire [15:0] sel_2d_sram_pad  = ((sel_ty_2d == 16'd0 && use_2d_load) ? pad_top_sram_w : 16'd0)
                                 + sel_pad_left;
    wire [15:0] std_2d_xfer      = (sel_ty_2d == 16'd0)
                                 ? ((sel_tx_2d == 16'd0) ? cfg_ctrl_2d_xfer_0[15:0] : cfg_ctrl_2d_xfer_0[31:16])
                                 : ((sel_tx_2d == 16'd0) ? cfg_ctrl_2d_xfer_1[15:0] : cfg_ctrl_2d_xfer_1[31:16]);
    wire [15:0] sel_2d_xfer      = is_resize ? rsz_sel_total_w : std_2d_xfer;
    wire [15:0] cur_2d_row_len   = sel_2d_row_len;
    wire [15:0] cur_2d_row_cnt   = sel_2d_row_cnt;
    wire [15:0] cur_2d_sram_pad  = sel_2d_sram_pad;
    wire [15:0] cur_2d_xfer      = sel_2d_xfer;
    wire [15:0] nxt_2d_row_len   = sel_2d_row_len;
    wire [15:0] nxt_2d_row_cnt   = sel_2d_row_cnt;
    wire [15:0] nxt_2d_sram_pad  = sel_2d_sram_pad;
    wire [15:0] nxt_2d_xfer      = sel_2d_xfer;
    wire [15:0] sel_xfer_words   = (is_resize && use_2d_load) ? rsz_sel_total_w : tile_in_words;
    wire [15:0] load_xfer_words  = sel_xfer_words;
    wire [15:0] next_xfer_words  = sel_xfer_words;

    // Per-tile output words and NHWC DDR offset from offline CSRs + raster accumulators
    wire        cur_is_last_y = (cfg_tile_num_h != 16'd0) && (tile_y_seq + 16'd1 >= cfg_tile_num_h);
    wire        cur_is_last_x = (cfg_tile_num_w != 16'd0) && (tile_x_seq + 16'd1 >= cfg_tile_num_w);
    wire [15:0] tile_out_words_padded = cfg_dma_tile_out_size[17:2];
    wire [15:0] actual_tile_out_row_words = cur_is_last_x ? cfg_ctrl_out_row_w[31:16]
                                                          : cfg_ctrl_out_row_w[15:0];
    wire [15:0] tile_row_count = (tile_out_h_actual != 0) ? tile_out_h_actual
                               : cur_is_last_y ? cfg_tile_tail_hw[15:0] : cfg_tile_h;
    wire [15:0] sel_out_words_w = cur_is_last_y
                                ? (cur_is_last_x ? cfg_ctrl_out_xfer_1[31:16] : cfg_ctrl_out_xfer_1[15:0])
                                : (cur_is_last_x ? cfg_ctrl_out_xfer_0[31:16] : cfg_ctrl_out_xfer_0[15:0]);
    wire [15:0] tile_out_words = (cfg_ctrl_out_xfer_0 != 32'd0) ? sel_out_words_w
                                                                : tile_out_words_padded;
    wire [31:0] tile_ddr_offset = cur_out_row_ddr + cur_out_col_ddr;
    // At a group boundary compute has already advanced oc_group_idx to the
    // requested group. The tile being stored belongs to the preceding group.
    wire [15:0] store_group_idx = (group_major_en && oc_group_done)
                                ? (oc_group_idx - 16'd1) : oc_group_idx;
    wire [15:0] store_group_base_ch = (row_ctrl_group == 7'd0) ? 16'd0
                                    : (store_group_idx << row_ctrl_sh);
    wire [15:0] store_group_nch =
        (cfg_out_c > store_group_base_ch + {9'd0, row_ctrl_group})
            ? {9'd0, row_ctrl_group}
            : (cfg_out_c - store_group_base_ch);
    wire [31:0] store_group_bytes     = sh_esz32({16'd0, store_group_nch}, cfg_int16);
    wire [31:0] store_group_off_bytes = sh_esz32({16'd0, store_group_base_ch}, cfg_int16);
    wire [15:0] cur_store_pw          = (tile_out_w_actual != 0) ? tile_out_w_actual
                                      : cur_is_last_x ? cfg_tile_tail_hw[31:16] : cfg_tile_w;
    wire [31:0] gm_xfer_words32       = sh_esz32(mul32x7({16'd0, cur_store_pw}, store_group_nch[6:0]), cfg_int16) >> 2;
    wire [15:0] prep_store_xfer_words = group_major_en ? gm_xfer_words32[15:0] : tile_out_words;
    wire [15:0] prep_tile_row_len     = (tile_out_w_actual != 0) ? actual_tile_out_row_words
                                                                 : tile_out_words;

    // True double-buffered background prefetch
    wire has_next_tile = (cfg_tile_h != 16'd0)
                      && ((tile_x_seq + 16'd1 < cfg_tile_num_w)
                          || (tile_y_seq + 16'd1 < cfg_tile_num_h));
    wire param_pp_ok = !param_needs_reload
                    || ((cfg_param_sram_base == 32'd0)
                        && !cfg_param_preloaded
                        && (param_grp_words <= PARAM_HALF));
    wire ks_one_px   = (cfg_tile_h != 16'd0)
                     ? ((cfg_tile_h == 16'd1) && (cfg_tile_w == 16'd1))
                     : ((cfg_out_h == 16'd1) && (cfg_out_w == 16'd1));
    assign ks_pp_en  = wgt_k_slice && ks_one_px && !slice_stream && param_pp_ok
                    && (cfg_wgt_sram_base == 32'd0)
                    && (half_ks_cap != 16'd0)
                    && ((dense_k_elems > {16'd0, full_ks_cap})
                        || ({9'd0, row_ctrl_group} < cfg_out_c))
                    && (st_dma_en || !per_tile_store_en);

    // Weight SRAM ping-pong (dense per-OC group OR half-buffer K-slice)
    wire dense_wgt_pp_en = (cfg_dma_wgt_per_oc != 32'd0)
                        && !wgt_k_slice && !slice_stream && param_pp_ok
                        && cfg_wgt_layout
                        && ((cfg_layer_mode[3:0] == 4'd0)
                            || (cfg_layer_mode[3:0] == 4'd2)
                            || (cfg_layer_mode[3:0] == 4'd6))
                        && (cfg_wgt_sram_base == 32'd0)
                        && (wgt_group_stride != 32'd0)
                        && (wgt_group_stride <= {16'd0, eff_wgt_half})
                        && ({9'd0, row_ctrl_group} < cfg_out_c)
                        && (st_dma_en || !per_tile_store_en);
    wire wgt_pp_en  = dense_wgt_pp_en | ks_pp_en;
    wire param_only_pp_en = (cfg_dma_wgt_per_oc == 32'd0)
                         && param_needs_reload
                         && row_param_grp
                         && !slice_stream
                         && param_pp_ok
                         && !group_major_en
                         && ({9'd0, row_ctrl_group} < cfg_out_c)
                         && (st_dma_en || !per_tile_store_en);
    assign param_pp_en = (wgt_pp_en && param_needs_reload) || param_only_pp_en;

    wire bg_prefetch_en = db_en && per_tile_store_en && !skip_act_load
                       && !slice_stream && !is_concat_op
                       && ((cfg_dma_wgt_per_oc == 32'd0) || group_major_en)
                       && (!param_needs_reload || param_pp_en);

    assign compute_wgt_base = wgt_pp_en ? (wgt_ping_pong ? eff_wgt_half : 16'd0)
                                        : cfg_wgt_sram_base[15:0];
    wire        wrap_next_tile_grp0 = !group_major_en && has_next_tile
                                   && per_tile_store_en && !bg_prefetch_en;
    wire        wrap_next_tile_prm0 = !group_major_en && has_next_tile
                                   && (db_en || per_tile_store_en);
    wire        has_next_wgt_grp = wgt_pp_en
                                && (ks_has_more_in_grp || grp_has_more_in_tile || wrap_next_tile_grp0);
    wire        has_next_prm_grp = param_only_pp_en
                                && (grp_has_more_in_tile || wrap_next_tile_prm0);
    wire [31:0] next_wgt_words   = shared_dense_wgt_words;
    wire [31:0] wgt_grp_stride_bytes = wgt_group_stride << 2;
    wire        pf_new_oc_grp = !ks_has_more_in_grp;
    wire [15:0] pf_oc_grp     = ks_has_more_in_grp   ? cur_oc_grp
                              : grp_has_more_in_tile ? next_oc_grp
                              : 16'd0;
    wire [31:0] pf_grp_off_b  = ks_has_more_in_grp   ? cur_wgt_grp_off_b
                              : grp_has_more_in_tile ? (cur_wgt_grp_off_b + wgt_grp_stride_bytes)
                              : 32'd0;
    wire [15:0] pf_ks0        = ks_has_more_in_grp ? cur_ks_next32[15:0] : 16'd0;
    wire [15:0] sel_ks_start  = (state == S_RELOAD_WGT) ? wgt_k_start : pf_ks0;
    wire [6:0]  sel_ks_nch    = (state == S_RELOAD_WGT) ? row_group_nch[6:0] : pf_wgt_nch[6:0];
    wire [31:0] shared_ks_off_bytes =
        sh_esz32(mul32x7({16'd0, sel_ks_start}, sel_ks_nch), cfg_int16);
    wire [15:0] sel_param_grp_idx = (state == S_RELOAD_PARAM) ? oc_group_idx
                                  : wgt_pf_active             ? wgt_pf_grp_idx
                                  : pf_oc_grp;
    wire [31:0] shared_param_grp_off_bytes =
        row_param_grp ? ((row_ctrl_group == 7'd0) ? 32'd0
                         : (({16'd0, sel_param_grp_idx} << 4) << row_ctrl_sh))
      : pool_stream   ? ({16'd0, sel_param_grp_idx} << 4)
                      : ({16'd0, sel_param_grp_idx} << (ASZ_SH + 4));
    wire        wgt_pf_need_param = param_pp_en && wgt_pf_new_grp && !wgt_pf_param_step;
    wire        wgt_pf_done_now   = wgt_pf_active && dma_done && !wgt_pf_need_param;
    wire        wgt_pf_tag_match  = (wgt_pf_grp_idx == oc_group_idx)
                                 && (!wgt_k_slice || (wgt_pf_ks0 == wgt_k_start));
    wire        wgt_pf_hit        = wgt_pp_en && wgt_pf_tag_match
                                 && (wgt_pf_ready || wgt_pf_done_now);
    wire        param_pf_hit      = param_only_pp_en && (wgt_pf_grp_idx == oc_group_idx)
                                 && (wgt_pf_ready || wgt_pf_done_now);
    wire [31:0] sel_wgt_grp_off_bytes = (state == S_RELOAD_WGT)
                                      ? ((oc_group_idx == 16'd0) ? 32'd0
                                       : (oc_group_idx == cur_oc_grp) ? cur_wgt_grp_off_b
                                       : (cur_wgt_grp_off_b + wgt_grp_stride_bytes))
                                      : pf_grp_off_b;
    // Shared store-DMA fire wires (accumulated row offsets + pre-latched xfer_len)
    wire        use_st_sub_fire    = (st_state == ST_FIRE);
    wire [31:0] sh_st_ddr_row_off  = use_st_sub_fire ? st_ddr_row_acc    : store_ddr_row_acc;
    wire [15:0] sh_st_sram_row_off = use_st_sub_fire ? st_sram_row_acc   : store_sram_row_acc;
    wire [15:0] sh_st_xfer_len     = use_st_sub_fire ? st_xfer_words     : r_tile_xfer_words;

    wire [15:0] walk_num_w = super_slot_en ? super_tiles_w : cfg_tile_num_w;
    wire [15:0] walk_th    = super_slot_en ? super_tile_h  : cfg_tile_h;
    wire [15:0] walk_tw    = super_slot_en ? super_tile_w  : cfg_tile_w;

    task reset_tile_walk;
        begin
            tile_y_seq      <= 16'd0;
            tile_x_seq      <= 16'd0;
            cur_out_y       <= 16'd0;
            cur_out_x       <= 16'd0;
            cur_in_row_ddr  <= 32'd0;
            cur_in_col_ddr  <= 32'd0;
            cur_out_row_ddr <= 32'd0;
            cur_out_col_ddr <= 32'd0;
            cur_rsz_q40_h   <= 56'd0;
            cur_rsz_q40_w   <= 56'd0;
        end
    endtask

    task advance_tile_walk;
        begin
            if (tile_x_seq + 16'd1 >= walk_num_w) begin
                tile_x_seq      <= 16'd0;
                tile_y_seq      <= tile_y_seq + 16'd1;
                cur_out_x       <= 16'd0;
                cur_out_y       <= cur_out_y + walk_th;
                cur_in_col_ddr  <= 32'd0;
                cur_in_row_ddr  <= (tile_y_seq == 16'd0)
                                 ? cfg_ctrl_in_first_y
                                 : (cur_in_row_ddr + cfg_ctrl_in_step_y);
                cur_out_col_ddr <= 32'd0;
                cur_out_row_ddr <= cur_out_row_ddr + cfg_ctrl_out_step_y;
                cur_rsz_q40_w   <= 56'd0;
                cur_rsz_q40_h   <= cur_rsz_q40_h + cfg_rsz_cstep_h[55:0];
            end else begin
                tile_x_seq      <= tile_x_seq + 16'd1;
                cur_out_x       <= cur_out_x + walk_tw;
                cur_in_col_ddr  <= (tile_x_seq == 16'd0)
                                 ? cfg_ctrl_in_first_x
                                 : (cur_in_col_ddr + cfg_ctrl_in_step_x);
                cur_out_col_ddr <= cur_out_col_ddr + cfg_ctrl_out_step_x;
                cur_rsz_q40_w   <= cur_rsz_q40_w + cfg_rsz_cstep_w[55:0];
            end
            if (is_resize && use_2d_load)
                rsz_m_arm <= 1'b1;
        end
    endtask

    // Shared by the async (!rst_n) and synchronous (ctrl_soft_rst) branches so
    // the two cannot drift apart.
    `define NPU_CTRL_RESET_STATE \
        state               <= S_IDLE; \
        hw_busy             <= 1'b0; \
        hw_done             <= 1'b0; \
        hw_error            <= 1'b0; \
        hw_error_code       <= 4'd0; \
        hw_curr_layer       <= 8'd0; \
        aborted             <= 1'b0; \
        dma_start           <= 1'b0; \
        dma_dir             <= 1'b0; \
        dma_ext_addr        <= 32'd0; \
        dma_sram_addr       <= 16'd0; \
        dma_xfer_len        <= 16'd0; \
        compute_start       <= 1'b0; \
        compute_single_tile_en <= 1'b0; \
        compute_external_tile_y <= 16'd0; \
        compute_external_tile_x <= 16'd0; \
        compute_external_tile_h <= 16'd0; \
        compute_external_tile_w <= 16'd0; \
        compute_external_origin_en <= 1'b0; \
        compute_external_origin_h <= 17'sd0; \
        compute_external_origin_w <= 17'sd0; \
        compute_external_out_y    <= 16'd0; \
        compute_external_out_x    <= 16'd0; \
        compute_external_tile_in_w <= 16'd0; \
        compute_halo_expand_en <= 1'b0; \
        super_slot_en       <= 1'b0; \
        super_slot_select   <= 2'd0; \
        super_load_slot     <= 2'd0; \
        super_stage         <= 2'd0; \
        super_wgt_base0     <= 32'd0; \
        super_wgt_end0      <= 32'd0; \
        super_wgt_base1     <= 32'd0; \
        super_wgt_end1      <= 32'd0; \
        super_wgt_base2     <= 32'd0; \
        super_wgt_end2      <= 32'd0; \
        super_param_base0   <= 32'd0; \
        super_param_end0    <= 32'd0; \
        super_param_base1   <= 32'd0; \
        super_param_end1    <= 32'd0; \
        super_param_base2   <= 32'd0; \
        super_param_end2    <= 32'd0; \
        super_full_h        <= 16'd0; \
        super_full_w        <= 16'd0; \
        super_in_c          <= 16'd0; \
        super_mid_c         <= 16'd0; \
        super_out_c         <= 16'd0; \
        super_tile_h        <= 16'd0; \
        super_tile_w        <= 16'd0; \
        super_tiles_h       <= 16'd0; \
        super_tiles_w       <= 16'd0; \
        wgt_reload_done     <= 1'b0; \
        dma_sram_sel        <= 2'd1; \
        act_role_swap       <= 1'b0; \
        ping_pong_flag      <= 1'b0; \
        prefetch_active     <= 1'b0; \
        prefetch_pending    <= 1'b0; \
        prefetch_ready      <= 1'b0; \
        prefetch_b_step     <= 1'b0; \
        tile_done_latched   <= 1'b0; \
        pts_td_latched      <= 1'b0; \
        comp_done_latched   <= 1'b0; \
        bg_store_active     <= 1'b0; \
        wgt_ping_pong       <= 1'b0; \
        param_ping_pong     <= 1'b0; \
        cur_oc_grp          <= 16'd0; \
        cur_ks0             <= 16'd0; \
        wgt_pf_active       <= 1'b0; \
        wgt_pf_ready        <= 1'b0; \
        wgt_pf_param_step   <= 1'b0; \
        wgt_pf_new_grp      <= 1'b0; \
        wgt_pf_grp_idx      <= 16'd0; \
        wgt_pf_grp_off_b    <= 32'd0; \
        wgt_pf_ks0          <= 16'd0; \
        st_state            <= ST_IDLE; \
        st_bank             <= 1'b0; \
        st_group_major      <= 1'b0; \
        sb_wait_st_done     <= 1'b0; \
        st_ddr_offset       <= 32'd0; \
        st_nhwc_row_stride  <= 32'd0; \
        st_group_offset     <= 32'd0; \
        st_row_len          <= 16'd0; \
        st_row_count        <= 16'd0; \
        st_pixel_w          <= 16'd0; \
        st_src_stride       <= 16'd0; \
        st_spatial_row      <= 16'd0; \
        st_dma_start        <= 1'b0; \
        st_dma_ext_addr     <= 32'd0; \
        st_dma_sram_addr    <= 16'd0; \
        st_dma_xfer_len     <= 16'd0; \
        st_dma_row_len      <= 16'd0; \
        st_dma_row_count    <= 16'd0; \
        st_dma_src_row_len  <= 16'd0; \
        st_dma_out_stride   <= 32'd0; \
        next_param_active   <= 1'b0; \
        next_param_ready    <= 1'b0; \
        db_prefetch_done    <= 1'b1; \
        next_tile_ddr_addr  <= 32'd0; \
        cur_tile_ddr_offset <= 32'd0; \
        add_b_reload        <= 1'b0; \
        next_sram_offset    <= 16'd0; \
        tile_y_seq          <= 16'd0; \
        tile_x_seq          <= 16'd0; \
        cur_out_y           <= 16'd0; \
        cur_out_x           <= 16'd0; \
        cur_in_row_ddr      <= 32'd0; \
        cur_in_col_ddr      <= 32'd0; \
        cur_out_row_ddr     <= 32'd0; \
        cur_out_col_ddr     <= 32'd0; \
        cur_rsz_q40_h       <= 56'd0; \
        cur_rsz_q40_w       <= 56'd0; \
        rsz_m_arm           <= 1'b0; \
        last_tile_store     <= 1'b0; \
        store_spatial_row   <= 16'd0; \
        st_xfer_words       <= 16'd0; \
        r_tile_xfer_words   <= 16'd0; \
        st_ddr_row_acc      <= 32'd0; \
        st_sram_row_acc     <= 16'd0; \
        st_sram_row_step    <= 16'd0; \
        store_ddr_row_acc   <= 32'd0; \
        store_sram_row_acc  <= 16'd0; \
        r_sram_row_step     <= 16'd0; \
        cur_wgt_grp_off_b   <= 32'd0; \
        dws_wgt_off_b       <= 32'd0; \
        super_in_stride_r   <= 32'd0; \
        r_tile_pixel_w      <= 16'd0; \
        r_store_src_stride  <= 16'd0; \
        r_store_group_offset<= 32'd0; \
        dma_row_len         <= 16'd0; \
        dma_row_count       <= 16'd0; \
        dma_src_row_len     <= 16'd0; \
        dma_out_stride      <= 32'd0;

    // ctrl_soft_rst is a CSR bit, not an async reset source, so it must be
    // tested in the clocked branch. Folding it into the `!rst_n` branch makes
    // the block unsynthesizable (Yosys: "Multiple edge sensitive events").
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            `NPU_CTRL_RESET_STATE
        end else if (ctrl_soft_rst) begin
            `NPU_CTRL_RESET_STATE
        end else begin
            // Default: clear single-cycle pulses
            hw_done       <= 1'b0;
            hw_error      <= 1'b0;
            dma_start     <= 1'b0;
            st_dma_start  <= 1'b0;
            compute_start <= 1'b0;
            wgt_reload_done <= 1'b0;
            rsz_m_arm     <= 1'b0;
            // Default: 1D DMA mode (2D only active in S_TILE_STORE)
            dma_row_len   <= 16'd0;
            dma_row_count <= 16'd0;
            // Default out_stride from CSR (used in 1D S_STORE_OUT; overridden in S_TILE_STORE)
            dma_out_stride <= cfg_dma_out_stride;

            // Dedicated Store DMA sub-FSM (drains finished tile in parallel)
            if (ctrl_abort) begin
                st_state          <= ST_IDLE;
                sb_wait_st_done   <= 1'b0;
                wgt_pf_active     <= 1'b0;
                wgt_pf_param_step <= 1'b0;
                wgt_pf_ready      <= 1'b0;
            end else begin
                if (dma_done && wgt_pf_active
                    && (state != S_WAIT_RELOAD_WGT)
                    && (state != S_WAIT_RELOAD_PARAM)) begin
                    if (wgt_pf_need_param) begin
                        // Weight prefetch completed; chain next OC group's param block
                        // into the alternate PARAM_HALF before marking wgt_pf_ready.
                        dma_start         <= 1'b1;
                        dma_dir           <= 1'b0;
                        dma_sram_sel      <= 2'd2;
                        dma_ext_addr      <= cfg_dma_param_addr + shared_param_grp_off_bytes;
                        dma_sram_addr     <= (~param_ping_pong) ? PARAM_HALF : 16'd0;
                        dma_xfer_len      <= param_grp_words;
                        dma_row_len       <= 16'd0;
                        dma_row_count     <= 16'd0;
                        dma_src_row_len   <= 16'd0;
                        dma_out_stride    <= 32'd0;
                        wgt_pf_param_step <= 1'b1;
                    end else begin
                        wgt_pf_active     <= 1'b0;
                        wgt_pf_param_step <= 1'b0;
                        wgt_pf_ready      <= 1'b1;
                    end
                end
                case (st_state)
                    ST_IDLE: ;
                    ST_FIRE: begin
                        st_dma_start    <= 1'b1;
                        st_dma_ext_addr <= cfg_dma_out_addr + st_ddr_offset
                                         + (st_group_major
                                            ? (st_group_offset + sh_st_ddr_row_off)
                                            : 32'd0);
                        if (is_dual_in)
                            st_dma_sram_addr <= (db_en && st_bank ? ofm_half_now : 16'd0);
                        else
                            st_dma_sram_addr <= cfg_out_base
                                + (db_en && st_bank ? ofm_half_now : 16'd0)
                                + (st_group_major
                                   ? (st_group_offset[17:2] + sh_st_sram_row_off)
                                   : 16'd0);
                        st_dma_xfer_len  <= sh_st_xfer_len;
                        st_dma_row_len   <= st_row_len;
                        st_dma_row_count <= st_group_major ? st_pixel_w : st_row_count;
                        st_dma_out_stride <= st_nhwc_row_stride;
                        if (st_group_major)
                            st_dma_src_row_len <= st_src_stride;
                        else if ((is_add_op || is_mul_op || is_concat_op) && cfg_tile_w != 0)
                            st_dma_src_row_len <= padded_tile_out_row_words;
                        else
                            st_dma_src_row_len <= 16'd0;
                        st_state <= ST_WAIT;
                    end
                    ST_WAIT: begin
                        if (st_dma_done) begin
                            if (st_group_major
                                && (st_spatial_row + 16'd1 < st_row_count)) begin
                                st_spatial_row  <= st_spatial_row + 16'd1;
                                st_ddr_row_acc  <= st_ddr_row_acc + nhwc_row_stride;
                                st_sram_row_acc <= st_sram_row_acc + st_sram_row_step;
                                st_state        <= ST_FIRE;
                            end else begin
                                st_state <= ST_IDLE;
                                if (sb_wait_st_done) begin
                                    sb_wait_st_done  <= 1'b0;
                                    db_prefetch_done <= 1'b1;
                                end
                            end
                        end
                    end
                    default: st_state <= ST_IDLE;
                endcase
            end

            // Latch abort while busy (prevents auto-restart in S_DONE)
            if (ctrl_abort && hw_busy)
                aborted <= 1'b1;

            // Super waits must never depend on a completion pulse after
            // ABORT: DMA/compute may suppress that pulse when cancelled.
            // Give abort priority over every S_SUPER_* state and drain via
            // the normal one-shot DONE path.
            if (ctrl_abort && hw_busy && super_slot_en) begin
                aborted <= 1'b1;
                compute_single_tile_en <= 1'b0;
                compute_external_origin_en <= 1'b0;
                compute_halo_expand_en <= 1'b0;
                act_role_swap <= 1'b0;
                state <= S_DONE;
            end else begin
              case (state)
                S_IDLE: begin
                    if (ctrl_start) begin
                        // ─── Unsupported-capacity guards (fail loudly instead of
                        // silently computing garbage) ───
                        if (ctrl_super_req && !ctrl_super_slot_valid) begin
                            hw_error_code <= 4'd12;
                            state <= S_ERROR;
                        end else if (ctrl_super_req) begin
                            if (ctrl_super_slot != 2'd0) begin
                                hw_error_code <= 4'd13;
                                state <= S_ERROR;
                            end else begin
                                hw_busy <= 1'b1;
                                super_slot_en <= 1'b1;
                                super_slot_select <= 2'd0;
                                super_load_slot <= 2'd0;
                                super_stage <= 2'd0;
                                reset_tile_walk();
                                act_role_swap <= 1'b0;
                                compute_single_tile_en <= 1'b0;
                                state <= S_SUPER_SLOT_WAIT;
                            end
                        // E3: channel slice must fit below the stream output
                        //     region (DW_STREAM_OUT_BASE)
                        end else if (slice_stream && (dws_act_words32 > ifm_cap)) begin
                            hw_error_code <= 4'd3;
                            state <= S_ERROR;
                        // E4: activation input transfer must fit its physical
                        //     SRAM region (one bank under DB_EN).
                        //     slice_stream only DMA-loads a 16-ch slice
                        //     (dws_act_words32, already checked by E3). The
                        //     full dma_in_size is what overflowed SRAM and is
                        //     why the layer is streamed (A L61 DW, E L29 GAP).
                        end else if (!slice_stream
                                     && ifm_need_words > ifm_cap) begin
                            hw_error_code <= 4'd4;
                            state <= S_ERROR;
                        // E5: output range must fit without address truncation.
                        //     Stream output lives at DW_STREAM_OUT_BASE in the
                        //     full OFM, not in a DB bank.
                        end else if (!slice_stream
                                     && (output_sram_base + active_output_words
                                         > ofm_cap)) begin
                            hw_error_code <= 4'd5;
                            state <= S_ERROR;
                        end else if (slice_stream
                                     && (output_sram_base + active_output_words
                                         > (swap_next ? p0_depth_w : p1_depth_w))) begin
                            hw_error_code <= 4'd5;
                            state <= S_ERROR;
                        // E6: Conv/FC/Deconv k_depth exceeds 16-bit k_depth register
                        end else if ((cfg_layer_mode[3:0] == 4'd0
                                      || cfg_layer_mode[3:0] == 4'd2
                                      || cfg_layer_mode[3:0] == 4'd6)
                                     && (kd_elems32 > 32'd65535)) begin
                            hw_error_code <= 4'd6;
                            state <= S_ERROR;
                        // E7: global AvgPool count not in the reciprocal LUT
                        //     (would silently use the 1/256 fallback)
                        end else if (avg_gpool_bad_cnt) begin
                            hw_error_code <= 4'd7;
                            state <= S_ERROR;
                        // E8/E9: initial weight/parameter DMA ranges must fit
                        //        their real SRAM depths.
                        end else if (cfg_wgt_sram_base
                                     + initial_wgt_words > eff_wgt_depth) begin
                            hw_error_code <= 4'd8;
                            state <= S_ERROR;
                        end else if (effective_param_base
                                     + initial_param_words > PARAM_DEPTH) begin
                            hw_error_code <= 4'd9;
                            state <= S_ERROR;
                        // E10: deconv, FC without a K-major group, and conv that
                        //      cannot use the row.
                        end else if (no_engine) begin
                            hw_error_code <= 4'd10;
                            state <= S_ERROR;
                        end else begin
                            super_slot_en <= 1'b0;
                            compute_single_tile_en <= 1'b0;
                            compute_external_origin_en <= 1'b0;
                            compute_halo_expand_en <= 1'b0;
                            hw_busy  <= 1'b1;
                            state    <= S_LOAD_WGT;
                            next_param_active <= 1'b0;
                            next_param_ready  <= 1'b0;
                            // Reset per-tile store sequencing
                            reset_tile_walk();
                        end
                    end
                end

                // ─── Phase 1: Load Weights ───
                S_LOAD_WGT: begin
                    wgt_ping_pong     <= 1'b0;
                    param_ping_pong   <= 1'b0;
                    cur_oc_grp        <= 16'd0;
                    cur_ks0           <= 16'd0;
                    cur_wgt_grp_off_b <= 32'd0;
                    dws_wgt_off_b     <= (dws_wgt_words32 << 2);
                    wgt_pf_active     <= 1'b0;
                    wgt_pf_param_step <= 1'b0;
                    wgt_pf_ready      <= 1'b0;
                    if (is_resize && use_2d_load)
                        rsz_m_arm     <= 1'b1;
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (wgt_words != 0) begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;  // load
                        dma_ext_addr  <= cfg_dma_wgt_addr;
                        dma_sram_addr <= cfg_wgt_sram_base[15:0];
                        // Per-oc_group: load only first group if wgt_per_oc != 0
                        // DW stream: load only group 0's 16-ch weight block
                        if (dw_stream)
                            dma_xfer_len <= dws_wgt_words;
                        else if (wgt_k_slice)
                            dma_xfer_len <= initial_wgt_words[15:0];
                        else
                            dma_xfer_len <= (cfg_dma_wgt_per_oc != 0)
                                          ? wgt_group_stride[15:0] : wgt_words;
                        dma_sram_sel  <= 2'd0;  // weight bank
                        // Clear 2D mode — weight is contiguous 1D transfer
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        dma_out_stride<= 32'd0;
                        state         <= S_WAIT_WGT;
                    end else begin
                        state <= S_LOAD_ACT;
                    end
                end

                S_WAIT_WGT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        state <= S_LOAD_ACT;
                    end
                end

                // ─── Phase 2: Load Activations ───
                S_LOAD_ACT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (skip_act_load || cfg_dma_in_size == 0) begin
                        // Fused mid/end: previous OFM becomes this layer's IFM.
                        // Swap before Add-B / concat preload so those DMAs hit
                        // the post-swap banks.
                        if (skip_act_load)
                            act_role_swap <= ~act_role_swap;
                        if (is_dual_in || is_concat_op) begin
                            cur_tile_ddr_offset <= 32'd0;
                            ping_pong_flag      <= 1'b0;
                            state <= S_LOAD_ADD_B;
                        end else
                            state <= S_LOAD_PARAM;
                    end else begin
                        act_role_swap <= 1'b0;  // fresh IFM load
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;
                        dma_sram_sel  <= 2'd1;  // IFM
                        dma_ext_addr  <= cfg_dma_in_addr;  // tile(0,0) = base
                        dma_sram_addr <= use_2d_load ? cur_2d_sram_pad : 16'd0;
                        if (slice_stream) begin
                            // Slice stream: 2D load of group 0's channel slice.
                            // Row = ARRAY_SIZE channels at one spatial position
                            // (contiguous in NHWC), row stride = in_c*esz bytes.
                            dma_xfer_len   <= dws_act_words32[15:0];
                            dma_row_len    <= dws_row_len;
                            dma_row_count  <= dws_row_count;
                            dma_out_stride <= dws_stride;
                            `ifdef NPU_SIM_DEBUG
                            $display("[DWS_LOAD_INIT] t=%0t slice0 rlen=%0d rcnt=%0d stride=%0d addr=0x%08x",
                                     $time, dws_row_len, dws_row_count, dws_stride, cfg_dma_in_addr);
                            `endif
                        end else begin
                        dma_xfer_len  <= use_2d_load ? cur_2d_xfer : load_xfer_words;
                        // 2D load when in_stride != 0 (NHWC chain mode)
                        if (use_2d_load) begin
                            `ifdef NPU_SIM_DEBUG
                            $display("[2D_LOAD_INIT] t=%0t use_2d=%0d in_stride=%0d rlen=%0d rcnt=%0d stride=%0d addr=0x%08x sram_pad=%0d",
                                     $time, use_2d_load, cfg_dma_in_stride, cur_2d_row_len, cur_2d_row_cnt, load_in_stride, cfg_dma_in_addr, cur_2d_sram_pad);
                            `endif
                            dma_row_len    <= cur_2d_row_len;
                            dma_row_count  <= cur_2d_row_cnt;
                            dma_out_stride <= load_in_stride;
                            dma_src_row_len<= load_row_len[15:0];
                        end else begin
                            dma_row_len   <= 16'd0;
                            dma_row_count <= 16'd0;
                            dma_out_stride<= 32'd0;
                        end
                        end  // !dw_stream
                        state         <= S_WAIT_ACT;
                    end
                end

                S_WAIT_ACT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        if (is_dual_in || is_concat_op) begin
                            cur_tile_ddr_offset <= 32'd0;  // Reset for Add B
                            ping_pong_flag <= 1'b0;  // Tile 0,0 uses bank 0
                            state <= S_LOAD_ADD_B;
                        end else
                            state <= S_LOAD_PARAM;
                    end
                end

                // ─── Phase 3: Load PPU Parameters ───
                S_LOAD_PARAM: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (param_words != 0 && !cfg_param_preloaded) begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;
                        dma_sram_sel  <= 2'd2;  // param
                        dma_ext_addr  <= cfg_dma_param_addr;
                        dma_sram_addr <= compute_param_base;
                        // Per-oc reload: load only the FIRST oc_group's params
                        // (ARRAY_SIZE*4 words); the rest reload per oc_group in
                        // S_RELOAD_PARAM (param SRAM holds only ~768 channels, so
                        // out_c>768 layers like model_e L30 FC must not load all).
                        dma_xfer_len  <= param_needs_reload ? param_grp_words : param_words;
                        // Clear 2D mode — param is contiguous 1D transfer
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        dma_out_stride<= 32'd0;
                        state         <= S_WAIT_PARAM;
                    end else begin
                        state <= S_COMPUTE;
                    end
                end

                S_WAIT_PARAM: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        state <= S_COMPUTE;
                    end
                end

                // ─── Phase 4: Compute (includes PPU + writeback) ───
                S_COMPUTE: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        compute_start <= 1'b1;
                        state         <= S_WAIT_COMP;
                        if (next_param_eligible) begin
                            dma_start        <= 1'b1;
                            dma_dir          <= 1'b0;
                            dma_sram_sel     <= 2'd2;
                            dma_ext_addr     <= cfg_next_param_addr;
                            dma_sram_addr    <= cfg_next_param_bank
                                              ? PARAM_HALF : 16'd0;
                            dma_xfer_len     <= cfg_next_param_words;
                            dma_row_len      <= 16'd0;
                            dma_row_count    <= 16'd0;
                            dma_out_stride   <= 32'd0;
                            next_param_active<= 1'b1;
                        end
                        // Reset oc_group counter for this compute run
                        // Initialize tiled scheduling for the first tile. PTS
                        // also needs this state in single-buffer mode.
                        // For fused MID/END layers, skip_act_load is asserted:
                        // input is already in SRAM, no DDR load or prefetch needed.
                        if (db_en || per_tile_store_en) begin
                            prefetch_ready    <= 1'b0;
                            prefetch_b_step   <= 1'b0;
                            tile_done_latched <= 1'b0;
                            pts_td_latched    <= 1'b0;
                            comp_done_latched <= 1'b0;
                            bg_store_active   <= 1'b0;
                            sb_wait_st_done   <= 1'b0;
                            if (!skip_act_load) begin
                                ping_pong_flag     <= 1'b0;  // Tile 0: reads Bank[0]
                                prefetch_active    <= 1'b0;
                                prefetch_pending   <= 1'b0;
                                cur_tile_ddr_offset <= 32'd0;  // Tile 0: offset 0
                                // Advance by one packed input tile.
                                next_tile_ddr_addr <= cfg_dma_in_addr
                                    + (cfg_tile_in_size != 0 ? cfg_tile_in_size : cfg_dma_in_size);
                                // Prefetch tile 1 to Bank[1] at offset 0
                                // No intra-bank word offset: compute always reads from offset 0
                                next_sram_offset   <= db_en ? ifm_half_now : 16'd0;
                            end else begin
                                // Fused: input is contiguous in SRAM, no prefetch
                                ping_pong_flag     <= 1'b0;
                                prefetch_active    <= 1'b0;
                                prefetch_pending   <= 1'b0;
                            end
                        end
                    end
                end

                S_WAIT_COMP: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        if (dma_done && next_param_active) begin
                            next_param_active <= 1'b0;
                            next_param_ready  <= 1'b1;
                        end
                        // ─── tile_done: non-final tile boundary ───
                        // Per-tile store path: store current tile output to DDR (NHWC) first,
                        // then prefetch next tile input (or switch immediately when background
                        // prefetch already landed tile k+1 into ~ping_pong_flag).
                        // Non-per-tile path (last-tile-only store): prefetch directly.
                        if (db_en && tile_done && !prefetch_active && skip_act_load) begin
                            // Fused mid/end with SRAM-resident input: do not
                            // prefetch, but still advance tile_x_seq and keep
                            // db_prefetch_done high. Otherwise compute sits in
                            // S_TILE_WAIT_DB forever waiting for an IRQ.
                            advance_tile_walk();
                            db_prefetch_done <= 1'b1;
                        end else if (bg_prefetch_en
                                     && (tile_done || tile_done_latched)
                                     && !prefetch_active && prefetch_ready
                                     && (st_dma_en ? !st_busy : !wgt_pf_active)) begin
                            // Next tile is already resident in ~ping_pong_flag.
                            // Latch finished tile k for background DDR writeback,
                            // flip ping_pong_flag and advance tile_x/y_seq to k+1,
                            // and release compute immediately so tile k+1 compute
                            // overlaps with tile k's DDR store.
                            tile_done_latched <= 1'b0;
                            if (st_dma_en) begin
                                st_bank         <= ping_pong_flag;
                                st_group_major  <= group_major_en;
                                st_spatial_row  <= 16'd0;
                                st_ddr_row_acc  <= 32'd0;
                                st_sram_row_acc <= 16'd0;
                                st_sram_row_step<= actual_tile_out_row_words;
                                st_xfer_words   <= prep_store_xfer_words;
                                st_ddr_offset   <= tile_ddr_offset;
                                st_row_count    <= tile_row_count;
                                st_pixel_w      <= cur_store_pw;
                                if (group_major_en) begin
                                    st_nhwc_row_stride <= output_pixel_bytes;
                                    st_row_len         <= store_group_bytes[17:2];
                                    st_src_stride      <= output_pixel_bytes[17:2];
                                    st_group_offset    <= store_group_off_bytes;
                                end else begin
                                    st_nhwc_row_stride <= nhwc_row_stride;
                                    st_src_stride      <= 16'd0;
                                    st_group_offset    <= 32'd0;
                                    st_row_len         <= prep_tile_row_len;
                                end
                                st_state <= ST_FIRE;
                            end else begin
                                store_bank <= ping_pong_flag;
                                last_tile_store    <= 1'b0;
                                store_spatial_row  <= 16'd0;
                                store_ddr_row_acc  <= 32'd0;
                                store_sram_row_acc <= 16'd0;
                                r_sram_row_step    <= actual_tile_out_row_words;
                                r_tile_xfer_words  <= prep_store_xfer_words;
                                r_tile_ddr_offset  <= tile_ddr_offset;
                                r_tile_row_count   <= tile_row_count;
                                r_tile_pixel_w     <= cur_store_pw;
                                if (group_major_en) begin
                                    r_nhwc_row_stride <= output_pixel_bytes;
                                    r_tile_row_len <= store_group_bytes[17:2];
                                    r_store_src_stride <= output_pixel_bytes[17:2];
                                    r_store_group_offset <= store_group_off_bytes;
                                end else begin
                                    r_nhwc_row_stride <= nhwc_row_stride;
                                    r_store_src_stride <= 16'd0;
                                    r_store_group_offset <= 32'd0;
                                    r_tile_row_len <= prep_tile_row_len;
                                end
                                bg_store_active <= 1'b1;
                                state           <= S_TILE_STORE;
                            end
                            advance_tile_walk();
                            ping_pong_flag   <= ~ping_pong_flag;
                            db_prefetch_done <= 1'b1;
                            prefetch_ready   <= 1'b0;
                        end else if (bg_prefetch_en && has_next_tile && tile_done) begin
                            // Compute finished tile k before tile k+1 finished
                            // prefetching (or while prior bg store drains).
                            db_prefetch_done  <= 1'b0;
                            tile_done_latched <= 1'b1;
                        end else if ((db_en || per_tile_store_en)
                                     && (tile_done || pts_td_latched)
                                     && !prefetch_active && !skip_act_load) begin
                            if ((st_dma_en && st_busy) || wgt_pf_active || rsz_m_busy) begin
                                db_prefetch_done <= 1'b0;
                                pts_td_latched   <= 1'b1;
                            end else if (per_tile_store_en
                                         && st_dma_en && !db_en
                                         && !is_add_op && !is_mul_op && !is_concat_op
                                         && !(group_major_en && oc_group_done)) begin
                                // Single-buffer PTS with dual DMA: drain current
                                // tile from OFM[0] via u_dma_wr while loading
                                // next tile into IFM[0] via u_dma_rd concurrently!
                                pts_td_latched   <= 1'b0;
                                st_bank          <= 1'b0;
                                st_group_major   <= group_major_en;
                                st_spatial_row   <= 16'd0;
                                st_ddr_row_acc   <= 32'd0;
                                st_sram_row_acc  <= 16'd0;
                                st_sram_row_step <= actual_tile_out_row_words;
                                st_xfer_words    <= prep_store_xfer_words;
                                st_ddr_offset    <= tile_ddr_offset;
                                st_row_count     <= tile_row_count;
                                st_pixel_w       <= cur_store_pw;
                                if (group_major_en) begin
                                    st_nhwc_row_stride <= output_pixel_bytes;
                                    st_row_len         <= store_group_bytes[17:2];
                                    st_src_stride      <= output_pixel_bytes[17:2];
                                    st_group_offset    <= store_group_off_bytes;
                                end else begin
                                    st_nhwc_row_stride <= nhwc_row_stride;
                                    st_src_stride      <= 16'd0;
                                    st_group_offset    <= 32'd0;
                                    st_row_len         <= prep_tile_row_len;
                                end
                                st_state         <= ST_FIRE;
                                sb_wait_st_done  <= 1'b0;
                                db_prefetch_done <= 1'b0;
                                // Launch next-tile IFM load simultaneously on Read DMA
                                dma_start      <= 1'b1;
                                dma_dir        <= 1'b0;
                                dma_sram_sel   <= 2'd1;
                                dma_ext_addr   <= use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr;
                                dma_sram_addr  <= use_2d_load ? nxt_2d_sram_pad : 16'd0;
                                dma_xfer_len   <= use_2d_load ? nxt_2d_xfer : next_xfer_words;
                                if (use_2d_load) begin
                                    dma_row_len    <= nxt_2d_row_len;
                                    dma_row_count  <= nxt_2d_row_cnt;
                                    dma_out_stride <= load_in_stride;
                                    dma_src_row_len<= load_row_len[15:0];
                                end else begin
                                    dma_row_len    <= 16'd0;
                                    dma_row_count  <= 16'd0;
                                    dma_out_stride <= 32'd0;
                                end
                                prefetch_active  <= 1'b1;
                                prefetch_pending <= 1'b0;
                                cur_tile_ddr_offset <= (use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr) - cfg_dma_in_addr;
                                if (!use_2d_load)
                                    next_tile_ddr_addr <= next_tile_ddr_addr
                                        + (cfg_tile_in_size != 0 ? cfg_tile_in_size : cfg_dma_in_size);
                                next_sram_offset <= 16'd0;
                                advance_tile_walk();
                            end else if (per_tile_store_en) begin
                                pts_td_latched <= 1'b0;
                                // Latch current tile's bank for store
                                store_bank <= ping_pong_flag;
                                last_tile_store    <= 1'b0;  // non-final tile
                                store_spatial_row  <= 16'd0;
                                store_ddr_row_acc  <= 32'd0;
                                store_sram_row_acc <= 16'd0;
                                r_sram_row_step    <= actual_tile_out_row_words;
                                r_tile_xfer_words  <= prep_store_xfer_words;
                                db_prefetch_done   <= 1'b0;  // Block compute during store+prefetch
                                // Precompute tile_ddr_offset and row_stride
                                r_tile_ddr_offset <= tile_ddr_offset;
                                r_tile_row_count  <= tile_row_count;
                                r_tile_pixel_w    <= cur_store_pw;
                                if (group_major_en) begin
                                    // One 2D DMA per spatial row. Its inner
                                    // rows are pixels, each carrying only this
                                    // OC group's contiguous channel slice.
                                    r_nhwc_row_stride <= output_pixel_bytes;
                                    r_tile_row_len <= store_group_bytes[17:2];
                                    r_store_src_stride <= output_pixel_bytes[17:2];
                                    r_store_group_offset <= store_group_off_bytes;
                                end else begin
                                    r_nhwc_row_stride <= nhwc_row_stride;
                                    r_store_src_stride <= 16'd0;
                                    r_store_group_offset <= 32'd0;
                                    r_tile_row_len <= prep_tile_row_len;
                                end
                                `ifdef NPU_SIM_DEBUG
                                $display("[PTS_TILEDONE] t=%0t tile_done fired, ping_pong=%0d → S_TILE_STORE", $time, ping_pong_flag);
                                `endif
                                state <= S_TILE_STORE;
                            end else begin
                                pts_td_latched <= 1'b0;
                                // Original path: prefetch next tile directly
                                dma_start      <= 1'b1;
                                dma_dir        <= 1'b0;  // load
                                dma_sram_sel   <= 2'd1;  // activation
                                dma_ext_addr   <= use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr;
                                dma_sram_addr  <= (db_en ? next_sram_offset : 16'd0)
                                                + (use_2d_load ? nxt_2d_sram_pad : 16'd0);
                                dma_xfer_len   <= use_2d_load ? nxt_2d_xfer : next_xfer_words;
                                // 2D load when in_stride != 0 (NHWC chain mode)
                                if (use_2d_load) begin
                                    dma_row_len    <= nxt_2d_row_len;
                                    dma_row_count  <= nxt_2d_row_cnt;
                                    dma_out_stride <= load_in_stride;
                                    dma_src_row_len<= load_row_len[15:0];
                                end else begin
                                    dma_row_len   <= 16'd0;
                                    dma_row_count <= 16'd0;
                                    dma_out_stride<= 32'd0;
                                end
                                prefetch_active  <= 1'b1;
                                // SB+PTS reloads bank 0 and must not flip the
                                // compute bank after DMA completion.
                                prefetch_pending <= db_en;
                                db_prefetch_done <= 1'b0;
                                cur_tile_ddr_offset <= (use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr) - cfg_dma_in_addr;
                                if (!use_2d_load)
                                    next_tile_ddr_addr <= next_tile_ddr_addr
                                        + (cfg_tile_in_size != 0 ? cfg_tile_in_size : cfg_dma_in_size);
                                next_sram_offset <= (next_sram_offset >= ifm_half_now) ?
                                                    16'd0 : ifm_half_now;
                            end
                        end else if (bg_prefetch_en && has_next_tile
                                     && !prefetch_active && !prefetch_ready
                                     && !wgt_pf_active && !rsz_m_busy
                                     && !next_param_active && !oc_group_done && !tile_done
                                     && !compute_done && !comp_done_latched) begin
                            // Background prefetch: kick off tile k+1 input load into
                            // the alternate IFM half while compute works on tile k.
                            dma_start      <= 1'b1;
                            dma_dir        <= 1'b0;
                            dma_sram_sel   <= 2'd1;
                            dma_ext_addr   <= use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr;
                            dma_sram_addr  <= ((~ping_pong_flag) ? ifm_half_now : 16'd0)
                                            + (use_2d_load ? nxt_2d_sram_pad : 16'd0);
                            dma_xfer_len   <= use_2d_load ? nxt_2d_xfer : next_xfer_words;
                            if (use_2d_load) begin
                                dma_row_len    <= nxt_2d_row_len;
                                dma_row_count  <= nxt_2d_row_cnt;
                                dma_out_stride <= load_in_stride;
                                dma_src_row_len<= load_row_len[15:0];
                            end else begin
                                dma_row_len    <= 16'd0;
                                dma_row_count  <= 16'd0;
                                dma_out_stride <= 32'd0;
                                dma_src_row_len<= 16'd0;
                            end
                            prefetch_active  <= 1'b1;
                            prefetch_b_step  <= 1'b0;
                            cur_tile_ddr_offset <= (use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr) - cfg_dma_in_addr;
                            if (!use_2d_load)
                                next_tile_ddr_addr <= next_tile_ddr_addr
                                    + (cfg_tile_in_size != 0 ? cfg_tile_in_size : cfg_dma_in_size);
                            next_sram_offset <= ((~ping_pong_flag) ? 16'd0 : ifm_half_now);
                        end else if (has_next_wgt_grp
                                     && !wgt_pf_active && !wgt_pf_ready
                                     && !prefetch_active && !next_param_active
                                     && (!bg_prefetch_en || prefetch_ready || !has_next_tile)
                                     && !oc_group_done
                                     && !tile_done && !tile_done_latched && !pts_td_latched
                                     && !compute_done && !comp_done_latched) begin
                            // Weight (+ param) ping-pong prefetch: load next slice/group
                            // into ~wgt_ping_pong while compute runs current slice/group.
                            dma_start         <= 1'b1;
                            dma_dir           <= 1'b0;
                            dma_sram_sel      <= 2'd0;
                            dma_ext_addr      <= cfg_dma_wgt_addr
                                               + pf_grp_off_b
                                               + (wgt_k_slice ? shared_ks_off_bytes : 32'd0);
                            dma_sram_addr     <= (~wgt_ping_pong) ? eff_wgt_half : 16'd0;
                            dma_xfer_len      <= (cfg_wgt_layout && row_param_grp)
                                               ? next_wgt_words[15:0]
                                               : wgt_group_stride[15:0];
                            dma_row_len       <= 16'd0;
                            dma_row_count     <= 16'd0;
                            dma_src_row_len   <= 16'd0;
                            dma_out_stride    <= 32'd0;
                            wgt_pf_active     <= 1'b1;
                            wgt_pf_param_step <= 1'b0;
                            wgt_pf_new_grp    <= pf_new_oc_grp;
                            wgt_pf_grp_idx    <= pf_oc_grp;
                            wgt_pf_grp_off_b  <= pf_grp_off_b;
                            wgt_pf_ks0        <= pf_ks0;
                        end else if (has_next_prm_grp
                                     && !wgt_pf_active && !wgt_pf_ready
                                     && !prefetch_active && !next_param_active
                                     && (!bg_prefetch_en || prefetch_ready || !has_next_tile)
                                     && !oc_group_done
                                     && !tile_done && !tile_done_latched && !pts_td_latched
                                     && !compute_done && !comp_done_latched) begin
                            // Resident-weight param ping-pong prefetch (e.g. wide DWConv/Conv
                            // with out_c > 768 whose weights fit on-chip): load next 64-ch
                            // param group into ~param_ping_pong while compute runs current group.
                            dma_start         <= 1'b1;
                            dma_dir           <= 1'b0;
                            dma_sram_sel      <= 2'd2;
                            dma_ext_addr      <= cfg_dma_param_addr + shared_param_grp_off_bytes;
                            dma_sram_addr     <= (~param_ping_pong) ? PARAM_HALF : 16'd0;
                            dma_xfer_len      <= param_grp_words;
                            dma_row_len       <= 16'd0;
                            dma_row_count     <= 16'd0;
                            dma_src_row_len   <= 16'd0;
                            dma_out_stride    <= 32'd0;
                            wgt_pf_active     <= 1'b1;
                            wgt_pf_param_step <= 1'b1;
                            wgt_pf_new_grp    <= 1'b1;
                            wgt_pf_grp_idx    <= pf_oc_grp;
                            wgt_pf_grp_off_b  <= 32'd0;
                            wgt_pf_ks0        <= 16'd0;
                        end

                        // ─── Prefetch DMA completion: flip ping_pong_flag ───
                        if (dma_done && prefetch_active) begin
                            if (bg_prefetch_en) begin
                                if ((is_dual_in || is_concat_op)
                                    && (cfg_dma_add_b_addr != 0) && !prefetch_b_step) begin
                                    // Chain branch-B prefetch into the same alternate half.
                                    dma_start     <= 1'b1;
                                    dma_dir       <= 1'b0;
                                    dma_sram_sel  <= 2'd1;
                                    dma_ext_addr  <= cfg_dma_add_b_addr + cur_tile_ddr_offset;
                                    dma_sram_addr <= cfg_out_base
                                                   + ((~ping_pong_flag) ? ifm_half_now : 16'd0);
                                    dma_xfer_len  <= tile_in_words;
                                    if (use_2d_load) begin
                                        dma_row_len    <= load_row_len[15:0];
                                        dma_row_count  <= load_row_count;
                                        dma_out_stride <= load_in_stride;
                                        dma_src_row_len<= 16'd0;
                                    end else begin
                                        dma_row_len    <= 16'd0;
                                        dma_row_count  <= 16'd0;
                                        dma_out_stride <= 32'd0;
                                        dma_src_row_len<= 16'd0;
                                    end
                                    prefetch_b_step <= 1'b1;
                                end else begin
                                    prefetch_active <= 1'b0;
                                    prefetch_b_step <= 1'b0;
                                    prefetch_ready  <= 1'b1;
                                end
                            end else begin
                                prefetch_active  <= 1'b0;
                                if (prefetch_pending) begin
                                    ping_pong_flag  <= ~ping_pong_flag;
                                    prefetch_pending <= 1'b0;
                                    `ifdef NPU_SIM_DEBUG
                                    $display("[PP_FLIP] t=%0t ping_pong %0d→%0d db_prefetch_done=1",
                                             $time, ping_pong_flag, ~ping_pong_flag);
                                    `endif
                                end
                                if ((is_dual_in || is_concat_op) && (cfg_dma_add_b_addr != 0)) begin
                                    add_b_reload <= 1'b1;
                                    state <= S_LOAD_ADD_B;
                                end else if (st_dma_en && st_busy
                                             && !(st_state == ST_WAIT && st_dma_done
                                                  && !(st_group_major
                                                       && (st_spatial_row + 16'd1 < st_row_count)))) begin
                                    // Wait for concurrent OFM store to finish before releasing compute
                                    sb_wait_st_done <= 1'b1;
                                end else begin
                                    db_prefetch_done <= 1'b1;
                                end
                            end
                        end

                        // ─── oc_group_done: reload weights for next oc_group ───
                        if (oc_group_done && dw_stream) begin
                            // DW stream: reload act slice + weight block for
                            // the next 16-channel group (oc_group_idx = base)
                            state <= S_DWS_RELOAD_WGT;
                        end else if (oc_group_done && pool_stream) begin
                            // Pool stream: no weights — act slice only
                            state <= S_DWS_RELOAD_ACT;
                        end else if (oc_group_done && cfg_dma_wgt_per_oc != 0
                                     && !group_major_en
                                     && (wgt_pf_hit || (!prefetch_active && !next_param_active))) begin
                            if (wgt_pf_hit) begin
                                wgt_pf_active     <= 1'b0;
                                wgt_pf_param_step <= 1'b0;
                                wgt_pf_ready      <= 1'b0;
                                wgt_ping_pong     <= ~wgt_ping_pong;
                                if (param_pp_en && wgt_pf_new_grp)
                                    param_ping_pong <= ~param_ping_pong;
                                cur_oc_grp        <= wgt_pf_grp_idx;
                                cur_wgt_grp_off_b <= wgt_pf_grp_off_b;
                                cur_ks0           <= wgt_pf_ks0;
                                wgt_reload_done   <= 1'b1;
                                state             <= S_RELOAD_ACK;
                            end else if (wgt_pp_en && wgt_pf_active) begin
                                state <= S_WAIT_RELOAD_WGT;
                            end else begin
                                wgt_pf_ready <= 1'b0;
                                state <= S_RELOAD_WGT;
                            end
                        end else if (oc_group_done && param_needs_reload
                                     && !group_major_en
                                     && (param_pf_hit || (!prefetch_active && !next_param_active))) begin
                            // Weights already resident; this group needs its
                            // own parameter block (1-cycle flip on ping-pong hit).
                            if (param_pf_hit) begin
                                wgt_pf_active     <= 1'b0;
                                wgt_pf_param_step <= 1'b0;
                                wgt_pf_ready      <= 1'b0;
                                param_ping_pong   <= ~param_ping_pong;
                                cur_oc_grp        <= wgt_pf_grp_idx;
                                wgt_reload_done   <= 1'b1;
                                state             <= S_RELOAD_ACK;
                            end else if (param_only_pp_en && wgt_pf_active) begin
                                state <= S_WAIT_RELOAD_PARAM;
                            end else begin
                                wgt_pf_ready <= 1'b0;
                                cur_oc_grp   <= oc_group_idx;
                                if (param_only_pp_en)
                                    param_ping_pong <= ~param_ping_pong;
                                state <= S_RELOAD_PARAM;
                            end
                        end

                        // ─── Compute done (final tile) ───
                        if (compute_done || comp_done_latched) begin
                            if ((st_dma_en && st_busy) || wgt_pf_active) begin
                                comp_done_latched <= 1'b1;
                            end else begin
                            comp_done_latched <= 1'b0;
                            store_bank <= ping_pong_flag;
                            if (next_param_active) begin
                                state <= S_WAIT_NEXT_PARAM;
                            end else if (db_en && prefetch_active) begin
                                state <= S_WAIT_PREFETCH;
                            end else begin
                                if (skip_store)
                                    state <= S_DONE;
                                else if (per_tile_store_en && !slice_stream) begin
                                    // PTS supports both ping/pong and
                                    // single-buffer tiled layers. Slice-stream
                                    // stores via S_STORE_OUT instead.
                                    // Last tile NOT yet stored (tile_done doesn't fire
                                    // for final tile). Go to S_TILE_STORE to store it,
                                    // then S_TILE_STORE_WAIT → S_DONE (skip prefetch).
                                    last_tile_store    <= 1'b1;
                                    store_spatial_row  <= 16'd0;
                                    store_ddr_row_acc  <= 32'd0;
                                    store_sram_row_acc <= 16'd0;
                                    r_sram_row_step    <= actual_tile_out_row_words;
                                    r_tile_xfer_words  <= prep_store_xfer_words;
                                    // Precompute tile_ddr_offset and row_stride
                                    r_tile_ddr_offset <= tile_ddr_offset;
                                    r_tile_row_count  <= tile_row_count;
                                    r_tile_pixel_w    <= cur_store_pw;
                                    if (group_major_en) begin
                                        r_nhwc_row_stride <= output_pixel_bytes;
                                        r_tile_row_len <= store_group_bytes[17:2];
                                        r_store_src_stride <= output_pixel_bytes[17:2];
                                        r_store_group_offset <= store_group_off_bytes;
                                    end else begin
                                        r_nhwc_row_stride <= nhwc_row_stride;
                                        r_store_src_stride <= 16'd0;
                                        r_store_group_offset <= 32'd0;
                                        r_tile_row_len <= prep_tile_row_len;
                                    end
                                    state <= S_TILE_STORE;
                                end
                                else
                                    state <= S_STORE_OUT;
                            end
                            end
                        end
                    end
                end

                // Current untiled layer completed before the next layer's
                // parameter DMA.  Finish that transfer before reusing the
                // single DMA engine for output store.
                S_WAIT_NEXT_PARAM: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done && next_param_active) begin
                        next_param_active <= 1'b0;
                        next_param_ready  <= 1'b1;
                        if (skip_store)
                            state <= S_DONE;
                        else
                            state <= S_STORE_OUT;
                    end else if (!next_param_active) begin
                        if (skip_store)
                            state <= S_DONE;
                        else
                            state <= S_STORE_OUT;
                    end
                end

                // ─── Per-tile store: fire 2D DMA to store current tile to NHWC DDR ───
                S_TILE_STORE: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        if (bg_store_active && tile_done) begin
                            db_prefetch_done  <= 1'b0;
                            tile_done_latched <= 1'b1;
                        end
                        if (bg_store_active && compute_done)
                            comp_done_latched <= 1'b1;
                        // 2D DMA store: current tile output → DDR at NHWC offset
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b1;  // store
                        dma_sram_sel  <= 2'd3;  // OFM
                        dma_ext_addr  <= cfg_dma_out_addr + r_tile_ddr_offset
                                       + (group_major_en
                                          ? (r_store_group_offset + sh_st_ddr_row_off)
                                          : 32'd0);
                        // Source SRAM: output region in current bank.
                        // Add (op 4) computes in-place in the input region;
                        // everything else (incl. Concat, which also has
                        // add_b != 0 for its preload) stores from out region.
                        if (is_dual_in)
                            dma_sram_addr <= (db_en && store_bank ? ofm_half_now : 16'd0);
                        else
                            dma_sram_addr <= cfg_out_base
                                + (db_en && store_bank ? ofm_half_now : 16'd0)
                                + (group_major_en
                                   ? (r_store_group_offset[17:2] + sh_st_sram_row_off)
                                   : 16'd0);
                        dma_xfer_len  <= sh_st_xfer_len;
                        // 2D parameters: all layers use clipped tile dims for DDR row_len.
                        // Add/Concat layers: SRAM uses padded tile_w, so src_row_len = padded.
                        // Conv: src_row_len = 0 (same as row_len, no padding).
                        dma_row_len    <= r_tile_row_len;
                        dma_row_count  <= group_major_en ? r_tile_pixel_w
                                                        : r_tile_row_count;
                        dma_out_stride <= r_nhwc_row_stride;
                        if (group_major_en)
                            dma_src_row_len <= r_store_src_stride;
                        else if ((is_add_op || is_mul_op || is_concat_op) && cfg_tile_w != 0)
                            dma_src_row_len <= padded_tile_out_row_words;
                        else
                            dma_src_row_len <= 16'd0;  // same as row_len
                        `ifdef NPU_SIM_DEBUG
                        $display("[PTS_STORE] t=%0t ty=%0d tx=%0d ddr=0x%08x sram=%0d len=%0d row_len=%0d row_cnt=%0d stride=%0d bank=%0d",
                                 $time, tile_y_seq, tile_x_seq,
                                 cfg_dma_out_addr + r_tile_ddr_offset
                                     + (group_major_en ? r_store_group_offset : 0),
                                 cfg_out_base + (db_en && store_bank ? ofm_half_now : 16'd0),
                                 sh_st_xfer_len,
                                 r_tile_row_len,
                                 group_major_en ? r_tile_pixel_w : r_tile_row_count,
                                 r_nhwc_row_stride, store_bank);
                        `endif
                        state          <= S_TILE_STORE_WAIT;
                    end
                end

                S_TILE_STORE_WAIT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        if (bg_store_active && tile_done) begin
                            db_prefetch_done  <= 1'b0;
                            tile_done_latched <= 1'b1;
                        end
                        if (bg_store_active && compute_done)
                            comp_done_latched <= 1'b1;
                        if (dma_done) begin
                        // Clear 2D mode (revert to 1D for prefetch)
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        if (bg_store_active) begin
                            if (group_major_en
                                && store_spatial_row + 1 < r_tile_row_count) begin
                                store_spatial_row  <= store_spatial_row + 1'b1;
                                store_ddr_row_acc  <= store_ddr_row_acc + nhwc_row_stride;
                                store_sram_row_acc <= store_sram_row_acc + r_sram_row_step;
                                state <= S_TILE_STORE;
                            end else begin
                                bg_store_active <= 1'b0;
                                state <= S_WAIT_COMP;
                            end
                        end else if (group_major_en
                            && store_spatial_row + 1 < r_tile_row_count) begin
                            store_spatial_row  <= store_spatial_row + 1'b1;
                            store_ddr_row_acc  <= store_ddr_row_acc + nhwc_row_stride;
                            store_sram_row_acc <= store_sram_row_acc + r_sram_row_step;
                            state <= S_TILE_STORE;
                        end else if (last_tile_store) begin
                            // Final tile stored — done (no prefetch needed)
                            state <= S_DONE;
                        end else if (group_major_en && oc_group_done) begin
                            // Last spatial tile of this OC group is now safe
                            // in DDR. Reset the tile walk, load the next
                            // group's weights/params, then reload tile(0,0).
                            reset_tile_walk();
                            ping_pong_flag <= 1'b0;
                            prefetch_active <= 1'b0;
                            prefetch_pending <= 1'b0;
                            prefetch_ready <= 1'b0;
                            db_prefetch_done <= 1'b0;
                            cur_tile_ddr_offset <= 32'd0;
                            next_tile_ddr_addr <= cfg_dma_in_addr
                                + (cfg_tile_in_size != 0
                                   ? cfg_tile_in_size : cfg_dma_in_size);
                            next_sram_offset <= db_en ? ifm_half_now : 16'd0;
                            state <= S_RELOAD_WGT;
                        end else begin
                            // Non-final tile: advance tile indices and prefetch next
                            advance_tile_walk();
                            if (bg_prefetch_en) begin
                                // Tile k+1 was already prefetched into ~ping_pong_flag
                                // while tile k computed. Flip banks and unblock compute
                                // immediately; S_WAIT_COMP will kick off tile k+2 in the
                                // background on the next cycle.
                                ping_pong_flag   <= ~ping_pong_flag;
                                db_prefetch_done <= 1'b1;
                                prefetch_ready   <= 1'b0;
                            end else if (!skip_act_load) begin
                                dma_start      <= 1'b1;
                                dma_dir        <= 1'b0;
                                dma_sram_sel   <= 2'd1;  // activation
                                // 2D mode: use computed next tile address
                                dma_ext_addr   <= use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr;
                                dma_sram_addr  <= (db_en ? next_sram_offset : 16'd0)
                                                + (use_2d_load ? nxt_2d_sram_pad : 16'd0);
                                dma_xfer_len   <= use_2d_load ? nxt_2d_xfer : next_xfer_words;
                                // 2D load when in_stride != 0 (NHWC chain mode)
                                if (use_2d_load) begin
                                    dma_row_len    <= nxt_2d_row_len;
                                    dma_row_count  <= nxt_2d_row_cnt;
                                    dma_out_stride <= load_in_stride;
                                    dma_src_row_len<= load_row_len[15:0];
                                end else begin
                                    dma_row_len   <= 16'd0;
                                    dma_row_count <= 16'd0;
                                end
                                prefetch_active  <= 1'b1;
                                prefetch_pending <= db_en;
                                db_prefetch_done <= 1'b0;
                                cur_tile_ddr_offset <= (use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr) - cfg_dma_in_addr;
                                `ifdef NPU_SIM_DEBUG
                                $display("[PTS_PREFETCH] t=%0t ddr=0x%08x sram=%0d len=%0d offset=%0d 2d=%0d rcnt=%0d",
                                         $time, use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr,
                                         next_sram_offset, next_xfer_words,
                                         (use_2d_load ? next_tile_in_addr_2d : next_tile_ddr_addr) - cfg_dma_in_addr,
                                         use_2d_load, next_row_count);
                                `endif
                                // In 2D mode, next_tile_ddr_addr is computed from tile coords
                                if (!use_2d_load)
                                    next_tile_ddr_addr <= next_tile_ddr_addr
                                        + (cfg_tile_in_size != 0 ? cfg_tile_in_size : cfg_dma_in_size);
                                // Toggle only when physical ping/pong is active.
                                if (db_en)
                                    next_sram_offset <= (next_sram_offset >= ifm_half_now) ?
                                                        16'd0 : ifm_half_now;
                                else
                                    next_sram_offset <= 16'd0;
                            end else begin
                                db_prefetch_done <= 1'b1;
                            end
                            state <= S_WAIT_COMP;
                        end
                        end
                    end
                end

                // ─── Per-oc_group weight reload ───
                S_RELOAD_WGT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (wgt_pf_hit) begin
                        wgt_pf_active     <= 1'b0;
                        wgt_pf_param_step <= 1'b0;
                        wgt_pf_ready      <= 1'b0;
                        wgt_ping_pong     <= ~wgt_ping_pong;
                        if (param_pp_en && wgt_pf_new_grp)
                            param_ping_pong <= ~param_ping_pong;
                        cur_oc_grp        <= wgt_pf_grp_idx;
                        cur_wgt_grp_off_b <= wgt_pf_grp_off_b;
                        cur_ks0           <= wgt_pf_ks0;
                        if (group_major_en)
                            state <= S_GROUP_LOAD_ACT;
                        else begin
                            wgt_reload_done <= 1'b1;
                            state <= S_RELOAD_ACK;
                        end
                    end else if (wgt_pp_en && wgt_pf_active) begin
                        state <= S_WAIT_RELOAD_WGT;
                    end else begin
                        // DMA next oc_group's weights via accumulated group byte offset
                        wgt_pf_ready      <= 1'b0;
                        wgt_pf_param_step <= 1'b0;
                        cur_oc_grp        <= oc_group_idx;
                        cur_wgt_grp_off_b <= sel_wgt_grp_off_bytes;
                        cur_ks0           <= wgt_k_slice ? wgt_k_start : 16'd0;
                        dma_start         <= 1'b1;
                        dma_dir           <= 1'b0;  // load
                        dma_sram_sel      <= 2'd0;  // weight bank
                        dma_ext_addr      <= cfg_dma_wgt_addr
                            + sel_wgt_grp_off_bytes
                            + (wgt_k_slice ? shared_ks_off_bytes : 32'd0);
                        dma_sram_addr <= wgt_pp_en
                                       ? ((~wgt_ping_pong) ? eff_wgt_half : 16'd0)
                                       : cfg_wgt_sram_base[15:0];
                        dma_xfer_len  <= wgt_k_slice ? row_slice_words[15:0]
                                       : (cfg_wgt_layout && row_param_grp)
                                         ? row_group_words[15:0]
                                         : wgt_group_stride[15:0];
                        state         <= S_WAIT_RELOAD_WGT;
                    end
                end

                S_WAIT_RELOAD_WGT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        if (wgt_pf_active) begin
                            wgt_pf_active     <= 1'b0;
                            wgt_pf_param_step <= 1'b0;
                            wgt_pf_ready      <= 1'b0;
                            if (!wgt_pf_tag_match) begin
                                state <= S_RELOAD_WGT;
                            end else if (wgt_pf_need_param) begin
                                wgt_ping_pong     <= ~wgt_ping_pong;
                                param_ping_pong   <= ~param_ping_pong;
                                cur_oc_grp        <= wgt_pf_grp_idx;
                                cur_wgt_grp_off_b <= wgt_pf_grp_off_b;
                                cur_ks0           <= wgt_pf_ks0;
                                state             <= S_RELOAD_PARAM;
                            end else begin
                                wgt_ping_pong     <= ~wgt_ping_pong;
                                if (param_pp_en && wgt_pf_new_grp)
                                    param_ping_pong <= ~param_ping_pong;
                                cur_oc_grp        <= wgt_pf_grp_idx;
                                cur_wgt_grp_off_b <= wgt_pf_grp_off_b;
                                cur_ks0           <= wgt_pf_ks0;
                                if (group_major_en)
                                    state <= S_GROUP_LOAD_ACT;
                                else begin
                                    wgt_reload_done <= 1'b1;
                                    state           <= S_RELOAD_ACK;
                                end
                            end
                        end else begin
                            if (wgt_pp_en)
                                wgt_ping_pong <= ~wgt_ping_pong;
                            // Chain into per-oc param reload ONLY if params overflow the
                            // param SRAM (out_c > ~768). If params fit, skip straight to
                            // done (keeps per-OC weight-reload layers on the original
                            // single-load param path — no regression).
                            if (param_needs_reload
                                    && (!wgt_k_slice || wgt_k_start == 16'd0)) begin
                                if (param_pp_en)
                                    param_ping_pong <= ~param_ping_pong;
                                state <= S_RELOAD_PARAM;
                            end else if (group_major_en) begin
                                state <= S_GROUP_LOAD_ACT;
                            end else begin
                                wgt_reload_done <= 1'b1;
                                // Wait for compute to drop oc_group_done before
                                // re-entering S_WAIT_COMP, else the still-asserted
                                // request re-fires a redundant DMA of the same block.
                                state <= S_RELOAD_ACK;
                            end
                        end
                    end
                end

                // ─── Per-oc_group param reload ───
                // 4 words per channel. The row reloads 64 channels (256 words,
                // 1024 bytes). The depthwise stream keeps the 16-channel block.
                // Reloaded params land at the descriptor's local base (or PARAM_HALF).
                S_RELOAD_PARAM: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;  // load
                        dma_sram_sel  <= 2'd2;  // param bank
                        dma_ext_addr  <= cfg_dma_param_addr + shared_param_grp_off_bytes;
                        dma_sram_addr <= compute_param_base;
                        dma_xfer_len  <= param_grp_words;
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        dma_out_stride<= 32'd0;
                        state         <= S_WAIT_RELOAD_PARAM;
                    end
                end

                S_WAIT_RELOAD_PARAM: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        if (wgt_pf_active) begin
                            wgt_pf_active     <= 1'b0;
                            wgt_pf_param_step <= 1'b0;
                            wgt_pf_ready      <= 1'b0;
                            param_ping_pong   <= ~param_ping_pong;
                            if (wgt_pf_grp_idx != oc_group_idx) begin
                                cur_oc_grp <= oc_group_idx;
                                state      <= S_RELOAD_PARAM;
                            end else begin
                                cur_oc_grp      <= wgt_pf_grp_idx;
                                wgt_reload_done <= 1'b1;
                                state           <= S_RELOAD_ACK;
                            end
                        end else if (group_major_en)
                            state <= S_GROUP_LOAD_ACT;
                        else begin
                            wgt_reload_done <= 1'b1;  // both weights + params reloaded
                            state <= S_RELOAD_ACK;
                        end
                    end
                end

                // Group-major revisits tile(0,0) after changing OC groups.
                // The previous group's final tile occupied the activation
                // SRAM, so reload the first input tile before releasing
                // compute. Subsequent tiles use the normal PTS prefetch path.
                S_GROUP_LOAD_ACT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        act_role_swap <= 1'b0;
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;
                        dma_sram_sel  <= 2'd1;
                        dma_ext_addr  <= cfg_dma_in_addr;
                        dma_sram_addr <= use_2d_load ? cur_2d_sram_pad : 16'd0;
                        dma_xfer_len  <= use_2d_load ? cur_2d_xfer
                                                    : load_xfer_words;
                        if (use_2d_load) begin
                            dma_row_len     <= cur_2d_row_len;
                            dma_row_count   <= cur_2d_row_cnt;
                            dma_out_stride <= load_in_stride;
                            dma_src_row_len <= load_row_len[15:0];
                        end else begin
                            dma_row_len     <= 16'd0;
                            dma_row_count   <= 16'd0;
                            dma_src_row_len <= 16'd0;
                            dma_out_stride <= 32'd0;
                        end
                        state <= S_GROUP_LOAD_ACT_WAIT;
                    end
                end

                S_GROUP_LOAD_ACT_WAIT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        wgt_reload_done  <= 1'b1;
                        db_prefetch_done <= 1'b1;
                        state <= S_RELOAD_ACK;
                    end
                end

                // Per-OC reload handshake drain: compute deasserts oc_group_done
                // one cycle after sampling wgt_reload_done; only then may we
                // return to S_WAIT_COMP (same fix as S_DWS_RELOAD_ACK).
                S_RELOAD_ACK: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (!oc_group_done) begin
                        state <= S_WAIT_COMP;
                    end
                end

                // ─── DW stream: per-group act slice + weight block reload ───
                // oc_group_idx = next group's base channel (multiple of 16).
                // Weight block: 16ch * kh*kw*esz bytes contiguous from DDR
                // (channel-major layout) → descriptor weight base. Act slice: 2D load,
                // row = ARRAY_SIZE ch at one spatial position (stride in_c*esz),
                // starting at byte offset base_ch*esz → act SRAM[0]. Always
                // load the full 16-ch slice even when fewer channels remain
                // (residual lanes read harmless garbage; compute stops at
                // oc_groups_total and never uses them).
                S_DWS_RELOAD_WGT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;  // load
                        dma_sram_sel  <= 2'd0;  // weight bank
                        // oc_group_idx is the next group number (0,1,2,…),
                        // already incremented before this state. Each group
                        // is ARRAY_SIZE channels of [C][KH][KW] weights.
                        dma_ext_addr  <= cfg_dma_wgt_addr + dws_wgt_off_b;
                        dws_wgt_off_b <= dws_wgt_off_b + (dws_wgt_words32 << 2);
                        dma_sram_addr <= cfg_wgt_sram_base[15:0];
                        dma_xfer_len  <= dws_wgt_words;
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        dma_out_stride<= 32'd0;
                        state         <= S_DWS_RELOAD_WGT_WAIT;
                    end
                end

                S_DWS_RELOAD_WGT_WAIT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        state <= S_DWS_RELOAD_ACT;
                    end
                end

                S_DWS_RELOAD_ACT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else begin
                        dma_start      <= 1'b1;
                        dma_dir        <= 1'b0;  // load
                        dma_sram_sel   <= 2'd1;  // activation
                        // Pool reports the channel base. DW reports the
                        // group number, so its slice starts ARRAY_SIZE later.
                        dma_ext_addr   <= cfg_dma_in_addr
                                          + sh_esz32(dw_stream
                                              ? ({16'd0, oc_group_idx} << ASZ_SH)
                                              : {16'd0, oc_group_idx}, cfg_int16);
                        dma_sram_addr  <= 16'd0;
                        dma_xfer_len   <= dws_act_words32[15:0];
                        dma_row_len    <= dws_row_len;
                        dma_row_count  <= dws_row_count;
                        dma_out_stride <= dws_stride;
                        state          <= S_DWS_RELOAD_ACT_WAIT;
                    end
                end

                S_DWS_RELOAD_ACT_WAIT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        if (param_needs_reload)
                            state <= S_RELOAD_PARAM;
                        else begin
                            wgt_reload_done <= 1'b1;  // slice + block resident
                            state <= S_DWS_RELOAD_ACK;
                        end
                    end
                end

                // Compute deasserts oc_group_done one cycle AFTER seeing
                // wgt_reload_done. Without this wait, S_WAIT_COMP re-samples
                // the still-asserted oc_group_done and double-triggers the
                // reload — by then compute has advanced several channels, so
                // the stale oc_group_idx loads the WRONG slice over live data.
                S_DWS_RELOAD_ACK: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (!oc_group_done) begin
                        state <= S_WAIT_COMP;
                    end
                end

                // ─── DB_EN: Wait for prefetch DMA to complete ───
                S_WAIT_PREFETCH: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done && prefetch_active) begin
                        prefetch_active  <= 1'b0;
                        db_prefetch_done <= 1'b1;
                        if (prefetch_pending) begin
                            ping_pong_flag  <= ~ping_pong_flag;
                            prefetch_pending <= 1'b0;
                        end
                        if (skip_store)
                            state <= S_DONE;
                        else
                            state <= S_STORE_OUT;
                    end
                end

                // ─── Phase 5: Store Output ───
                S_STORE_OUT: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (out_words != 0) begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b1;  // store
                        dma_sram_sel  <= 2'd3;  // OFM
                        dma_ext_addr  <= cfg_dma_out_addr;
                        // Conv2D/Concat: store from cfg_out_base; Add: store from
                        // cfg_act_base (in-place). Key on op_type, not add_b_addr:
                        // Concat has add_b != 0 (preload) but stores from out_base.
                        // DW/Pool stream: output accumulated in the fixed high region.
                        if (is_dual_in)
                            dma_sram_addr <= (db_en && store_bank ? ofm_half_now : 16'd0);
                        else if (slice_stream)
                            dma_sram_addr <= `DW_STREAM_OUT_BASE;
                        else
                            dma_sram_addr <= cfg_out_base + (db_en && store_bank ? ofm_half_now : 16'd0);
                        // For DB_EN Add/Mul dual-input: use tile_in_words (same as output size per tile)
                        dma_xfer_len  <= (db_en && is_dual_in) ? tile_in_words : out_words;
                        // 1D mode for final store (clear any 2D params)
                        dma_row_len   <= 16'd0;
                        dma_row_count <= 16'd0;
                        state         <= S_WAIT_STORE;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_WAIT_STORE: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        state <= S_DONE;
                    end
                end

                // ─── Phase 2b: Load Add Branch B / Concat out-region preload ───
                // Add (op 4): load branch B (in_c geometry, cur_tile_ddr_offset).
                // Concat (op 7): preload the previous phase's DDR output into
                // the OUT region so this phase's scatter preserves the channels
                // it doesn't own. Source tensor is out_c-wide → output geometry
                // (tile_ddr_offset, concat_b_row_len/row_stride, out_words).
                S_LOAD_ADD_B: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (cfg_dma_add_b_addr != 0 && tile_in_words != 0) begin
                        dma_start     <= 1'b1;
                        dma_dir       <= 1'b0;  // load
                        // Add B is an IFM input; concat preload is a partial OFM.
                        dma_sram_sel  <= is_concat_op ? 2'd3 : 2'd1;
                        dma_ext_addr  <= cfg_dma_add_b_addr
                                         + (is_concat_op ? tile_ddr_offset : cur_tile_ddr_offset);
                        dma_sram_addr <= cfg_out_base + (db_en && ping_pong_flag
                                            ? (is_concat_op ? ofm_half_now : ifm_half_now)
                                            : 16'd0);
                        dma_xfer_len  <= is_concat_op ? concat_b_xfer_words : tile_in_words;
                        `ifdef NPU_SIM_DEBUG
                        if (tile_x_seq == 0 && tile_y_seq == 0)
                            $display("[ADD_B_GO] t=%0t ext=0x%08x offset=%0d start=%0d dma_busy=%0d",
                                    $time, cfg_dma_add_b_addr + cur_tile_ddr_offset, cur_tile_ddr_offset, dma_start, dma_busy);
                        `endif
                        // 2D load when in_stride != 0 (same as input A).
                        // Concat preload walks the out_c-wide source tensor.
                        if (use_2d_load) begin
                            dma_row_len   <= is_concat_op ? concat_b_row_len : load_row_len[15:0];
                            dma_row_count <= is_concat_op ? cfg_tile_h : load_row_count;
                            dma_out_stride<= is_concat_op ? concat_b_row_stride : load_in_stride;
                        end else begin
                            dma_row_len   <= 16'd0;
                            dma_row_count <= 16'd0;
                            dma_out_stride<= 32'd0;
                        end
                        state         <= S_WAIT_ADD_B;
                    end else begin
                        state <= S_LOAD_PARAM;
                    end
                end

                S_WAIT_ADD_B: begin
                    if (ctrl_abort) begin
                        state <= S_DONE;
                    end else if (dma_done) begin
                        if (add_b_reload) begin
                            // Prefetch reload (after tile_done): unblock compute
                            add_b_reload <= 1'b0;
                            db_prefetch_done <= 1'b1;
                            state <= S_WAIT_COMP;
                        end else begin
                            // First load (tile 0): proceed to param load
                            state <= S_LOAD_PARAM;
                        end
                    end
                end

                // ─── Generalized INT8 stride-1 Conv1x1→DW3x3→Conv1x1 super-tile path ───
                S_SUPER_SLOT_WAIT: state <= S_SUPER_VALIDATE;

                S_SUPER_VALIDATE: begin : super_validate
                    reg pattern_bad, mode_bad, capacity_bad, overlap_bad;
                    reg [31:0] wend, pend;
                    reg [31:0] expect_dw_wgt_bytes;
                    wend = cfg_wgt_sram_base + (cfg_dma_wgt_size >> 2);
                    pend = cfg_param_sram_base
                         + ((super_load_slot == 2'd3)
                            ? {16'd0, cfg_param_count}
                            : ({16'd0, cfg_param_count} << 2));
                    if (super_load_slot == 2'd3)
                        mode_bad = !ctrl_super_has_add || cfg_int16
                                 || (cfg_dma_ctrl[3:0] != 4'd0)
                                 || cfg_dma_store_mode[1]
                                 || (cfg_dma_wgt_per_oc != 0)
                                 || (cfg_dma_add_b_addr == 32'd0);
                    else
                        mode_bad = cfg_int16 || (cfg_dma_ctrl[3:0] != 4'd0)
                                 || cfg_dma_store_mode[1]
                                 || (cfg_dma_wgt_per_oc != 0) || !cfg_wgt_layout
                                 || (cfg_dma_add_b_addr != 0)
                                 || (cfg_dilation_h != 8'd1)
                                 || (cfg_dilation_w != 8'd1);
                    pattern_bad = 1'b0;
                    expect_dw_wgt_bytes = (({16'd0, super_mid_c} << 3)
                                           + {16'd0, super_mid_c} + 32'd3) & ~32'd3;
                    // Offline compiler/driver validates full 2D tile area fit;
                    // hardware checks strict operator/stride/pad topology (E13)
                    // and SRAM weight/param bounds & non-overlap (E14) with 0 $mul.
                    case (super_load_slot)
                        2'd0: begin
                            pattern_bad =
                            (cfg_layer_mode[3:0] != 4'd0)
                            || cfg_in_h == 0 || cfg_in_w == 0
                            || cfg_out_h != cfg_in_h || cfg_out_w != cfg_in_w
                            || cfg_in_c == 0 || (cfg_in_c[1:0] != 2'd0)
                            || cfg_out_c == 0
                            || cfg_kernel_h != 1 || cfg_kernel_w != 1
                            || cfg_stride_h != 1 || cfg_stride_w != 1
                            || cfg_pad_top != 0 || cfg_pad_left != 0
                            || cfg_dma_wgt_size == 32'd0
                            || cfg_param_count != cfg_out_c
                            || cfg_tile_h == 0 || cfg_tile_w == 0
                            || cfg_tile_num_h == 0 || cfg_tile_num_w == 0;
                        end
                        2'd1: begin
                            pattern_bad =
                            (cfg_layer_mode[3:0] != 4'd1)
                            || cfg_in_h != super_full_h || cfg_in_w != super_full_w
                            || cfg_out_h != super_full_h || cfg_out_w != super_full_w
                            || cfg_in_c != super_mid_c || cfg_out_c != super_mid_c
                            || cfg_kernel_h != 3 || cfg_kernel_w != 3
                            || cfg_stride_h != 1 || cfg_stride_w != 1
                            || cfg_pad_top != 1 || cfg_pad_left != 1
                            || cfg_dma_wgt_size != expect_dw_wgt_bytes
                            || cfg_param_count != super_mid_c
                            || cfg_tile_h != super_tile_h || cfg_tile_w != super_tile_w
                            || cfg_tile_num_h != super_tiles_h
                            || cfg_tile_num_w != super_tiles_w;
                        end
                        2'd2: begin
                            pattern_bad =
                            (cfg_layer_mode[3:0] != 4'd0)
                            || cfg_in_h != super_full_h || cfg_in_w != super_full_w
                            || cfg_out_h != super_full_h || cfg_out_w != super_full_w
                            || cfg_in_c != super_mid_c
                            || cfg_out_c == 0 || (cfg_out_c[1:0] != 2'd0)
                            || cfg_kernel_h != 1 || cfg_kernel_w != 1
                            || cfg_stride_h != 1 || cfg_stride_w != 1
                            || cfg_pad_top != 0 || cfg_pad_left != 0
                            || cfg_dma_wgt_size == 32'd0
                            || cfg_param_count != cfg_out_c
                            || cfg_tile_h != super_tile_h || cfg_tile_w != super_tile_w
                            || cfg_tile_num_h != super_tiles_h
                            || cfg_tile_num_w != super_tiles_w;
                        end
                        2'd3: begin
                            pattern_bad =
                            (cfg_layer_mode[3:0] != 4'd4)
                            || cfg_in_h != super_full_h || cfg_in_w != super_full_w
                            || cfg_out_h != super_full_h || cfg_out_w != super_full_w
                            || cfg_in_c != super_out_c || cfg_out_c != super_out_c
                            || cfg_dma_wgt_size != 32'd0
                            || cfg_param_count != 16'd2
                            || cfg_out_base == 16'd0;
                        end
                    endcase
                    capacity_bad = (wend > eff_wgt_depth) || (pend > PARAM_DEPTH);
                    overlap_bad = 1'b0;
                    if (super_load_slot >= 2'd1) begin
                        if (cfg_dma_wgt_size != 0)
                            overlap_bad = ((cfg_wgt_sram_base < super_wgt_end0)
                                           && (wend > super_wgt_base0));
                        if (!ctrl_super_stream_param)
                            overlap_bad = overlap_bad
                                       || ((cfg_param_sram_base < super_param_end0)
                                           && (pend > super_param_base0));
                    end
                    if (super_load_slot >= 2'd2) begin
                        if (cfg_dma_wgt_size != 0)
                            overlap_bad = overlap_bad
                                       || ((cfg_wgt_sram_base < super_wgt_end1)
                                           && (wend > super_wgt_base1));
                        if (!ctrl_super_stream_param)
                            overlap_bad = overlap_bad
                                       || ((cfg_param_sram_base < super_param_end1)
                                           && (pend > super_param_base1));
                    end
                    if (super_load_slot == 2'd3 && !ctrl_super_stream_param) begin
                        overlap_bad = overlap_bad
                                   || ((cfg_param_sram_base < super_param_end2)
                                       && (pend > super_param_base2));
                    end
                    if (mode_bad || pattern_bad) begin
                        hw_error_code <= 4'd13;
                        state <= S_ERROR;
                    end else if (capacity_bad || overlap_bad) begin
                        hw_error_code <= 4'd14;
                        state <= S_ERROR;
                    end else begin
                        if (super_load_slot == 2'd0) begin
                            super_full_h <= cfg_in_h;
                            super_full_w <= cfg_in_w;
                            super_in_c <= cfg_in_c;
                            super_mid_c <= cfg_out_c;
                            super_out_c <= cfg_in_c;
                            super_tile_h <= cfg_tile_h;
                            super_tile_w <= cfg_tile_w;
                            super_tiles_h <= cfg_tile_num_h;
                            super_tiles_w <= cfg_tile_num_w;
                            super_in_stride_r <= (cfg_ctrl_in_stride_b != 32'd0)
                                               ? cfg_ctrl_in_stride_b : cfg_dma_in_stride;
                            super_wgt_base0 <= cfg_wgt_sram_base;
                            super_wgt_end0 <= wend;
                            super_param_base0 <= cfg_param_sram_base;
                            super_param_end0 <= pend;
                        end else if (super_load_slot == 2'd1) begin
                            super_wgt_base1 <= cfg_wgt_sram_base;
                            super_wgt_end1 <= wend;
                            super_param_base1 <= cfg_param_sram_base;
                            super_param_end1 <= pend;
                        end else if (super_load_slot == 2'd2) begin
                            super_out_c <= cfg_out_c;
                            super_wgt_base2 <= cfg_wgt_sram_base;
                            super_wgt_end2 <= wend;
                            super_param_base2 <= cfg_param_sram_base;
                            super_param_end2 <= pend;
                        end
                        state <= S_SUPER_LOAD_WGT;
                    end
                end

                S_SUPER_LOAD_WGT: begin
                    if (cfg_dma_wgt_size != 32'd0) begin
                        dma_start <= 1'b1; dma_dir <= 1'b0; dma_sram_sel <= 2'd0;
                        dma_ext_addr <= cfg_dma_wgt_addr;
                        dma_sram_addr <= cfg_wgt_sram_base[15:0];
                        dma_xfer_len <= cfg_dma_wgt_size[17:2];
                        dma_src_row_len <= 0; dma_out_stride <= 0;
                        state <= S_SUPER_WAIT_WGT;
                    end else if (ctrl_super_stream_param) begin
                        if (super_load_slot == super_last_slot) begin
                            super_slot_select <= 2'd0;
                            state <= S_SUPER_TILE_SLOT0;
                        end else begin
                            super_load_slot <= super_load_slot + 1'b1;
                            super_slot_select <= super_load_slot + 1'b1;
                            state <= S_SUPER_SLOT_WAIT;
                        end
                    end else begin
                        state <= S_SUPER_LOAD_PARAM;
                    end
                end

                S_SUPER_WAIT_WGT: if (dma_done) begin
                    if (ctrl_super_stream_param) begin
                        if (super_load_slot == super_last_slot) begin
                            super_slot_select <= 2'd0;
                            state <= S_SUPER_TILE_SLOT0;
                        end else begin
                            super_load_slot <= super_load_slot + 1'b1;
                            super_slot_select <= super_load_slot + 1'b1;
                            state <= S_SUPER_SLOT_WAIT;
                        end
                    end else begin
                        state <= S_SUPER_LOAD_PARAM;
                    end
                end

                S_SUPER_LOAD_PARAM: begin
                    dma_start <= 1'b1; dma_dir <= 1'b0; dma_sram_sel <= 2'd2;
                    dma_ext_addr <= cfg_dma_param_addr;
                    dma_sram_addr <= cfg_param_sram_base[15:0];
                    dma_xfer_len <= (super_load_slot == 2'd3)
                                  ? cfg_param_count : (cfg_param_count << 2);
                    dma_src_row_len <= 0; dma_out_stride <= 0;
                    state <= S_SUPER_WAIT_PARAM;
                end

                S_SUPER_WAIT_PARAM: if (dma_done) begin
                    if (super_load_slot == super_last_slot) begin
                        super_slot_select <= 2'd0;
                        state <= S_SUPER_TILE_SLOT0;
                    end else begin
                        super_load_slot <= super_load_slot + 1'b1;
                        super_slot_select <= super_load_slot + 1'b1;
                        state <= S_SUPER_SLOT_WAIT;
                    end
                end

                S_SUPER_TILE_SLOT0: state <= S_SUPER_TILE_SETUP;

                S_SUPER_TILE_SETUP: begin
                    if (super_final_h == 0 || super_final_w == 0) begin
                        hw_error_code <= 4'd15;
                        state <= S_ERROR;
                    end else begin
                        super_stage <= 0;
                        act_role_swap <= 0;
                        state <= S_SUPER_LOAD_ACT;
                    end
                end

                S_SUPER_LOAD_ACT: begin
                    dma_start <= 1'b1; dma_dir <= 1'b0; dma_sram_sel <= 2'd1;
                    dma_ext_addr <= cfg_dma_in_addr + super_input_ddr_offset;
                    dma_sram_addr <= super_input_sram_pad;
                    dma_xfer_len <= super_valid_xfer_words;
                    dma_row_len <= super_valid_row_words;
                    dma_row_count <= super_valid_h;
                    dma_src_row_len <= super_expand_row_words;
                    dma_out_stride <= super_full_in_stride;
                    state <= S_SUPER_WAIT_ACT;
                end

                S_SUPER_WAIT_ACT: if (dma_done) begin
                    state <= ctrl_super_stream_param
                           ? S_SUPER_STAGE_PARAM : S_SUPER_START_COMP;
                end

                S_SUPER_STAGE_PARAM: begin
                    dma_start <= 1'b1; dma_dir <= 1'b0; dma_sram_sel <= 2'd2;
                    dma_ext_addr <= cfg_dma_param_addr;
                    dma_sram_addr <= cfg_param_sram_base[15:0];
                    dma_xfer_len <= (super_stage == 2'd3)
                                  ? cfg_param_count : (cfg_param_count << 2);
                    dma_src_row_len <= 0; dma_out_stride <= 0;
                    state <= S_SUPER_STAGE_WAIT_PARAM;
                end

                S_SUPER_STAGE_WAIT_PARAM: if (dma_done) begin
                    state <= (super_stage == 2'd3)
                           ? S_SUPER_LOAD_RES : S_SUPER_START_COMP;
                end

                S_SUPER_LOAD_RES: begin
                    // Load external residual tile into logical IFM[cfg_out_base]
                    // (= physical OFM[cfg_out_base] since act_role_swap == 1).
                    dma_start <= 1'b1; dma_dir <= 1'b0; dma_sram_sel <= 2'd1;
                    dma_ext_addr <= cfg_dma_add_b_addr + super_output_ddr_offset;
                    dma_sram_addr <= cfg_out_base;
                    dma_xfer_len <= super_res_xfer_words;
                    dma_row_len <= super_res_row_words;
                    dma_row_count <= super_final_h;
                    dma_src_row_len <= super_res_row_words;
                    dma_out_stride <= super_full_out_stride;
                    state <= S_SUPER_WAIT_RES;
                end

                S_SUPER_WAIT_RES: if (dma_done) state <= S_SUPER_START_COMP;

                S_SUPER_START_COMP: begin
                    compute_single_tile_en <= 1'b1;
                    compute_external_origin_en <= 1'b1;
                    compute_external_tile_y <= tile_y_seq;
                    compute_external_tile_x <= tile_x_seq;
                    compute_external_out_y  <= super_out_y;
                    compute_external_out_x  <= super_out_x;
                    if (super_stage == 0) begin
                        compute_external_tile_h <= super_expand_h;
                        compute_external_tile_w <= super_expand_w;
                        compute_external_origin_h <= $signed({1'b0, super_out_y}) - 17'sd1;
                        compute_external_origin_w <= $signed({1'b0, super_out_x}) - 17'sd1;
                        compute_external_tile_in_w <= super_expand_w;
                        compute_halo_expand_en <= 1'b1;
                    end else begin
                        compute_external_tile_h <= super_final_h;
                        compute_external_tile_w <= super_final_w;
                        compute_external_origin_h <= $signed({1'b0, super_out_y});
                        compute_external_origin_w <= $signed({1'b0, super_out_x});
                        compute_external_tile_in_w <= (super_stage == 1)
                                                   ? super_expand_w : super_final_w;
                        compute_halo_expand_en <= 1'b0;
                    end
                    compute_start <= 1'b1;
                    state <= S_SUPER_WAIT_COMP;
                end

                S_SUPER_WAIT_COMP: if (compute_done) begin
                    if (super_stage == 2'd0) begin
                        super_stage <= 2'd1; super_slot_select <= 2'd1;
                        act_role_swap <= 1'b1; state <= S_SUPER_STAGE_WAIT;
                    end else if (super_stage == 2'd1) begin
                        super_stage <= 2'd2; super_slot_select <= 2'd2;
                        act_role_swap <= 1'b0; state <= S_SUPER_STAGE_WAIT;
                    end else if (super_stage == 2'd2 && ctrl_super_has_add) begin
                        super_stage <= 2'd3; super_slot_select <= 2'd3;
                        act_role_swap <= 1'b1; state <= S_SUPER_STAGE_WAIT;
                    end else begin
                        state <= S_SUPER_STORE;
                    end
                end

                S_SUPER_STAGE_WAIT: begin
                    if (ctrl_super_stream_param)
                        state <= S_SUPER_STAGE_PARAM;
                    else if (super_stage == 2'd3)
                        state <= S_SUPER_LOAD_RES;
                    else
                        state <= S_SUPER_START_COMP;
                end

                S_SUPER_STORE: begin
                    dma_start <= 1'b1; dma_dir <= 1'b1; dma_sram_sel <= 2'd3;
                    dma_ext_addr <= cfg_dma_out_addr + super_output_ddr_offset;
                    dma_sram_addr <= (super_stage == 2'd3) ? 16'd0 : cfg_out_base;
                    dma_xfer_len <= super_res_xfer_words;
                    dma_row_len <= super_res_row_words;
                    dma_row_count <= super_final_h;
                    dma_src_row_len <= super_res_row_words;
                    dma_out_stride <= super_full_out_stride;
                    state <= S_SUPER_WAIT_STORE;
                end

                S_SUPER_WAIT_STORE: if (dma_done) state <= S_SUPER_NEXT_TILE;

                S_SUPER_NEXT_TILE: begin
                    if (tile_x_seq + 1'b1 < super_tiles_w) begin
                        advance_tile_walk();
                        super_slot_select <= 0;
                        state <= S_SUPER_TILE_SLOT0;
                    end else if (tile_y_seq + 1'b1 < super_tiles_h) begin
                        advance_tile_walk();
                        super_slot_select <= 0;
                        state <= S_SUPER_TILE_SLOT0;
                    end else begin
                        act_role_swap <= 1'b0;
                        compute_single_tile_en <= 1'b0;
                        compute_external_origin_en <= 1'b0;
                        compute_halo_expand_en <= 1'b0;
                        state <= S_DONE;
                    end
                end

                // ─── Done ───
                S_DONE: begin
                    hw_done       <= 1'b1;
                    hw_curr_layer <= hw_curr_layer + 1;
                    if (!super_slot_en && !aborted && ctrl_auto_next
                            && (hw_curr_layer + 1 < cfg_layer_count)) begin
                        // Auto-restart repeats the programmed descriptor. Reset
                        // all per-layer DB/tile state so the next iteration
                        // starts from tile 0 and the first activation bank.
                        act_role_swap       <= 1'b0;
                        ping_pong_flag      <= 1'b0;
                        prefetch_active     <= 1'b0;
                        prefetch_pending    <= 1'b0;
                        prefetch_ready      <= 1'b0;
                        prefetch_b_step     <= 1'b0;
                        tile_done_latched   <= 1'b0;
                        pts_td_latched      <= 1'b0;
                        sb_wait_st_done     <= 1'b0;
                        wgt_ping_pong       <= 1'b0;
                        param_ping_pong     <= 1'b0;
                        cur_oc_grp          <= 16'd0;
                        cur_ks0             <= 16'd0;
                        cur_wgt_grp_off_b   <= 32'd0;
                        dws_wgt_off_b       <= (dws_wgt_words32 << 2);
                        wgt_pf_active       <= 1'b0;
                        wgt_pf_param_step   <= 1'b0;
                        wgt_pf_ready        <= 1'b0;
                        db_prefetch_done    <= 1'b1;
                        next_tile_ddr_addr  <= 32'd0;
                        cur_tile_ddr_offset <= 32'd0;
                        add_b_reload        <= 1'b0;
                        next_sram_offset    <= cfg_act_bank_offset;
                        reset_tile_walk();
                        last_tile_store     <= 1'b0;
                        state <= S_LOAD_WGT;
                    end else begin
                        // Normal: deassert busy, return to idle
                        hw_busy <= 1'b0;
                        aborted <= 1'b0;
                        super_slot_en <= 1'b0;
                        state   <= S_IDLE;
                    end
                end

                S_ERROR: begin
                    hw_busy  <= 1'b0;
                    hw_error <= 1'b1;
                    super_slot_en <= 1'b0;
                    compute_single_tile_en <= 1'b0;
                    compute_external_origin_en <= 1'b0;
                    compute_halo_expand_en <= 1'b0;
                    state    <= S_IDLE;
                end

                default: state <= S_IDLE;
              endcase
            end
        end
    end

`undef NPU_CTRL_RESET_STATE

    // Compute blocks in S_TILE_WAIT_DB while this handshake runs. Splitting
    // the store half from the load half tells us whether the tile boundary
    // is paying for the DDR writeback or for the next tile's fetch.
    assign ctrl_store_phase = (state == S_TILE_STORE)
                           || (state == S_TILE_STORE_WAIT)
                           || sb_wait_st_done;
endmodule
