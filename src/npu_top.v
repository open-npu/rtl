// Open-NPU RTL — Top-Level Integration
// SPDX-License-Identifier: Apache-2.0
//
// Integrates all NPU sub-modules:
//   - CSR (Wishbone slave for CPU configuration)
//   - Controller (layer sequencer FSM)
//   - DMA (Wishbone master for external memory)
//   - SRAMs: IFM, OFM, weight, parameter (dual-port)
//   - Systolic Array (weight-stationary N×N)
//   - DW Convolution Engine
//   - PPU (post-processing unit)
//
// External interfaces:
//   - Wishbone slave (CPU ↔ CSR registers)
//   - Wishbone master (DMA ↔ external memory)
//   - IRQ output
//
// Simplified V1: single DMA channel, no ping-pong, no tiling loop.

`include "npu_defines.vh"

module npu_top #(
    parameter ARRAY_SIZE  = `ARRAY_SIZE,
    parameter SPAD_KB     = `SPAD_KB,          // total KB reported in HW_CONFIG
    // IFM 32KB, OFM 48KB, weight 80KB, param 12KB. See npu_defines.vh.
    parameter IFM_DEPTH   = `IFM_DEPTH,
    parameter OFM_DEPTH   = `OFM_DEPTH,
    parameter WGT_DEPTH   = `WGT_DEPTH_W,
    parameter PARAM_DEPTH = `PARAM_DEPTH_W,
    parameter DMA_DATA_W  = `DMA_BUS_WIDTH
)(
    input  wire         clk,
    input  wire         rst_n,

    // ─── Wishbone Slave Interface (CPU → CSR, always 32-bit) ───
    input  wire         wb_slv_cyc_i,
    input  wire         wb_slv_stb_i,
    input  wire         wb_slv_we_i,
    input  wire [11:0]  wb_slv_adr_i,
    input  wire [31:0]  wb_slv_dat_i,
    input  wire [3:0]   wb_slv_sel_i,
    output wire [31:0]  wb_slv_dat_o,
    output wire         wb_slv_ack_o,

`ifdef DMA_AXI4
    // ─── AXI4 Burst Master Interface (DMA → External Memory, 32/64/128-bit) ───
    output wire [31:0]               m_axi_awaddr,
    output wire [7:0]                m_axi_awlen,
    output wire [2:0]                m_axi_awsize,
    output wire [1:0]                m_axi_awburst,
    output wire                      m_axi_awvalid,
    input  wire                      m_axi_awready,

    output wire [DMA_DATA_W-1:0]     m_axi_wdata,
    output wire [(DMA_DATA_W/8)-1:0] m_axi_wstrb,
    output wire                      m_axi_wlast,
    output wire                      m_axi_wvalid,
    input  wire                      m_axi_wready,

    input  wire [1:0]                m_axi_bresp,
    input  wire                      m_axi_bvalid,
    output wire                      m_axi_bready,

    output wire [31:0]               m_axi_araddr,
    output wire [7:0]                m_axi_arlen,
    output wire [2:0]                m_axi_arsize,
    output wire [1:0]                m_axi_arburst,
    output wire                      m_axi_arvalid,
    input  wire                      m_axi_arready,

    input  wire [DMA_DATA_W-1:0]     m_axi_rdata,
    input  wire [1:0]                m_axi_rresp,
    input  wire                      m_axi_rlast,
    input  wire                      m_axi_rvalid,
    output wire                      m_axi_rready,
`else
    // ─── Wishbone Master Interface (DMA → External Memory, 32/64/128-bit) ───
    output wire                      wb_mst_cyc_o,
    output wire                      wb_mst_stb_o,
    output wire                      wb_mst_we_o,
    output wire [31:0]               wb_mst_adr_o,
    output wire [DMA_DATA_W-1:0]     wb_mst_dat_o,
    output wire [(DMA_DATA_W/8)-1:0] wb_mst_sel_o,
    output wire [2:0]                wb_mst_cti_o,
    output wire                      wb_mst_pf_valid_o,
    output wire [31:0]               wb_mst_pf_adr_o,
    output wire                      wb_mst_pf_we_o,
    input  wire                      wb_mst_ack_i,
    input  wire [DMA_DATA_W-1:0]     wb_mst_dat_i,
`endif

    // ─── Interrupt Output ───
    output wire         irq_o
);

    localparam DMA_WORDS = DMA_DATA_W / 32;
    localparam DMA_SEL_W = DMA_DATA_W / 8;

    // Unified 3-partition elastic IFM / OFM / WGT SRAM pool (default: 10 x 16KB = 160KB)
    localparam ACT_BANK_DEPTH    = (((IFM_DEPTH % 4096) == 0)
                                 && ((OFM_DEPTH % 4096) == 0)
                                 && ((WGT_DEPTH % 4096) == 0))
                                 ? 4096
                                 : ((IFM_DEPTH < OFM_DEPTH) ? IFM_DEPTH : OFM_DEPTH);
    localparam TOTAL_POOL_DEPTH  = IFM_DEPTH + OFM_DEPTH + WGT_DEPTH;
    localparam NUM_POOL_BANKS    = TOTAL_POOL_DEPTH / ACT_BANK_DEPTH;
    localparam DEFAULT_P0_BANKS  = IFM_DEPTH / ACT_BANK_DEPTH;
    localparam DEFAULT_WGT_BANKS = WGT_DEPTH / ACT_BANK_DEPTH;
    localparam ACT_ADDR_W        = $clog2(TOTAL_POOL_DEPTH);
    localparam WGT_ADDR_W        = $clog2(TOTAL_POOL_DEPTH);
    localparam PARAM_ADDR_W      = $clog2(PARAM_DEPTH);

    // ════════════════════════════════════════════════════════════════════
    // Internal wires
    // ════════════════════════════════════════════════════════════════════

    // --- CSR ↔ Controller ---
    wire        ctrl_start, ctrl_abort, ctrl_soft_rst, ctrl_auto_next;
    wire        ctrl_super_req, ctrl_super_has_add, ctrl_super_stream_param;
    wire        ctrl_super_slot_valid;
    wire [1:0]  ctrl_super_slot;
    wire        super_slot_en;
    wire [1:0]  super_slot_select;
    // Cancel all in-flight datapath activity on SOFT_RST or ABORT. SRAM
    // contents and programmed CSRs intentionally remain intact.
    wire        engine_rst_n = rst_n & ~(ctrl_soft_rst | ctrl_abort);
    wire [7:0]  reg_layer_count;
    wire        hw_busy, hw_done, hw_error;
    wire [3:0]  hw_error_code;
    wire [7:0]  hw_curr_layer;

    // --- DB_EN (Double-Buffer) wires ---
    wire        ping_pong_flag;
    wire        tile_done;
    wire        db_prefetch_done;
    wire [15:0] tile_out_h_actual, tile_out_w_actual;  // Border-clipped tile dims
    wire [15:0] dma_row_len;
    wire [15:0] dma_row_count;
    wire [15:0] dma_src_row_len;
    wire [31:0] dma_out_stride;
    wire        db_en_is_active = reg_dma_ctrl[0] && hw_busy;

    wire [7:0]  eff_dilation_h = (reg_kernel_size[23:16] == 8'd0)
                               ? 8'd1 : reg_kernel_size[23:16];
    wire [7:0]  eff_dilation_w = (reg_kernel_size[31:24] == 8'd0)
                               ? 8'd1 : reg_kernel_size[31:24];

    // --- CSR Layer Config outputs ---
    wire [31:0] reg_layer_mode, reg_in_dim_hw, reg_in_dim_c;
    wire [31:0] reg_out_dim_hw, reg_out_dim_c, reg_kernel_size;
    wire [31:0] reg_stride, reg_padding, reg_pool_cfg;
    wire [31:0] reg_resize_cfg, reg_deconv_cfg, reg_concat_cfg;
    wire [31:0] reg_tile_cfg, reg_tile_count, reg_sram_base;

    // --- CSR DMA Config outputs ---
    wire [31:0] reg_dma_in_addr, reg_dma_out_addr;
    wire [31:0] reg_dma_wgt_addr, reg_dma_param_addr;
    wire [31:0] reg_dma_in_stride, reg_dma_out_stride;
    wire        npu_2d_load = (reg_dma_in_stride != 32'd0);
    wire [31:0] reg_dma_ctrl, reg_dma_add_b_addr;
    wire [31:0] reg_dma_add_param_addr;
    wire [31:0] reg_dma_in_size, reg_dma_wgt_size;
    wire [31:0] reg_dma_out_size;
    wire [31:0] reg_dma_tile_in_size;
    wire [31:0] reg_dma_tile_out_size;
    wire [31:0] reg_dma_store_mode;
    wire [31:0] reg_dma_row_cfg;
    wire [31:0] reg_dma_wgt_per_oc;
    wire [31:0] reg_wgt_layout;
    wire [31:0] reg_tile_in_hw;
    wire [31:0] reg_next_param_addr, reg_next_param_cfg;
    wire [31:0] reg_param_bank_ctrl;
    wire [31:0] reg_wgt_sram_base, reg_param_sram_base;

    // --- CSR Post-Processing Config outputs ---
    wire [31:0] reg_post_ctrl, reg_post_param_addr;
    wire [31:0] reg_post_param_count, reg_post_clamp;
    wire [31:0] reg_post_act_cfg, reg_post_add_param_addr;
    wire [31:0] reg_post_add_input_addr, reg_post_add_stride;

    // --- CSR Offline Precomputed Geometry / Stride / Scale outputs ---
    wire [31:0] reg_kernel_eff, reg_kernel_vol, reg_k_depth;
    wire [31:0] reg_in_hw_elems, reg_in_total_words;
    wire [31:0] reg_tile_tail_hw;
    wire [31:0] reg_tile_vol_00, reg_tile_vol_01, reg_tile_vol_10, reg_tile_vol_11;
    wire [31:0] reg_ctrl_load_cfg, reg_ctrl_2d_xfer_0, reg_ctrl_2d_xfer_1;
    wire [31:0] reg_ctrl_in_stride_b, reg_ctrl_out_stride_b;
    wire [31:0] reg_ctrl_in_first_y, reg_ctrl_in_step_y;
    wire [31:0] reg_ctrl_in_first_x, reg_ctrl_in_step_x;
    wire [31:0] reg_ctrl_out_step_y, reg_ctrl_out_step_x;
    wire [31:0] reg_ctrl_out_row_w, reg_ctrl_out_xfer_0, reg_ctrl_out_xfer_1;
    wire [31:0] reg_ctrl_last_wgt_w, reg_ctrl_gm_xfer, reg_pool_recip;
    wire [31:0] reg_rsz_scale_h_lo, reg_rsz_scale_h_hi;
    wire [31:0] reg_rsz_scale_w_lo, reg_rsz_scale_w_hi;
    wire [31:0] reg_rsz_tstep_h_lo, reg_rsz_tstep_h_hi;
    wire [31:0] reg_rsz_tstep_w_lo, reg_rsz_tstep_w_hi;
    wire [31:0] reg_rsz_cstep_h_lo, reg_rsz_cstep_h_hi;
    wire [31:0] reg_rsz_cstep_w_lo, reg_rsz_cstep_w_hi;
    wire [31:0] reg_super_in_xfer_0, reg_super_in_xfer_1;
    wire [31:0] reg_super_in_row_w,  reg_super_in_col_w;

    // --- Elastic Unified IFM / OFM / Weight SRAM Pool Split ---
    // reg_dma_ctrl[11:8]  selects Partition 0 (IFM) bank count (0 = default 2 -> 32KB).
    // reg_dma_ctrl[15:12] selects Partition 2 (WGT) bank count (0 = default 5 -> 80KB,
    //   1..8 -> 16..128KB on a 10-bank pool). Partition 1 (OFM) owns the remaining banks.
    // Latched at layer/super-block start and held across untiled FUSE_MID/END
    // role swaps so resident activations keep their physical bank boundaries.
    wire        is_dw_stream_cfg = (reg_layer_mode[3:0] == 4'd1)
                                && (reg_tile_cfg[15:0] == 16'd0)
                                && ({8'd0, reg_kernel_size[7:0]} == reg_in_dim_hw[31:16])
                                && ({8'd0, reg_kernel_size[15:8]} == reg_in_dim_hw[15:0])
                                && (reg_out_dim_hw == 32'h0001_0001)
                                && ((reg_dma_in_size >> 2) > IFM_DEPTH);
    wire        is_pool_stream_cfg = (reg_layer_mode[3:0] == 4'd3)
                                  && reg_pool_cfg[20]
                                  && (reg_tile_cfg[15:0] == 16'd0)
                                  && ((reg_dma_in_size >> 2) > IFM_DEPTH);
    wire        is_slice_stream_cfg = is_dw_stream_cfg || is_pool_stream_cfg;
    wire [3:0]  raw_ifm_banks = reg_dma_ctrl[11:8];
    wire [3:0]  raw_wgt_banks = reg_dma_ctrl[15:12];
    wire [3:0]  req_wgt_banks = (is_slice_stream_cfg
                                 || (raw_wgt_banks == 4'd0)
                                 || ({1'b0, raw_wgt_banks} + 5'd2 > NUM_POOL_BANKS[4:0]))
                              ? DEFAULT_WGT_BANKS[3:0]
                              : raw_wgt_banks;
    wire [3:0]  req_act_banks = NUM_POOL_BANKS[3:0] - req_wgt_banks;
    wire [3:0]  def_p0_clipped = (DEFAULT_P0_BANKS[3:0] < req_act_banks)
                               ? DEFAULT_P0_BANKS[3:0]
                               : {1'b0, req_act_banks[3:1]};
    wire [3:0]  req_p0_banks  = (is_slice_stream_cfg
                                 || (raw_ifm_banks == 4'd0)
                                 || (raw_ifm_banks >= req_act_banks))
                              ? def_p0_clipped
                              : raw_ifm_banks;
    wire        start_keeps_sram = !ctrl_super_req
                                && (reg_dma_ctrl[2] || reg_dma_ctrl[3])
                                && (reg_tile_cfg[15:0] == 16'd0);
    reg  [3:0]  latched_p0_banks;
    reg  [3:0]  latched_wgt_banks;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            latched_p0_banks  <= DEFAULT_P0_BANKS[3:0];
            latched_wgt_banks <= DEFAULT_WGT_BANKS[3:0];
        end else if (ctrl_soft_rst) begin
            latched_p0_banks  <= DEFAULT_P0_BANKS[3:0];
            latched_wgt_banks <= DEFAULT_WGT_BANKS[3:0];
        end else if (ctrl_start && !hw_busy && !start_keeps_sram) begin
            latched_p0_banks  <= req_p0_banks;
            latched_wgt_banks <= req_wgt_banks;
        end
    end
    wire [3:0]  eff_p0_banks  = (!hw_busy && !start_keeps_sram)
                              ? req_p0_banks
                              : latched_p0_banks;
    wire [3:0]  eff_wgt_banks = (!hw_busy && !start_keeps_sram)
                              ? req_wgt_banks
                              : latched_wgt_banks;
    wire [3:0]  eff_p1_banks  = NUM_POOL_BANKS[3:0] - eff_p0_banks - eff_wgt_banks;
    wire [15:0] p0_half_words = ({12'd0, eff_p0_banks} * ACT_BANK_DEPTH[15:0]) >> 1;
    wire [15:0] p1_half_words = ({12'd0, eff_p1_banks} * ACT_BANK_DEPTH[15:0]) >> 1;
    wire [31:0] eff_wgt_depth = {28'd0, eff_wgt_banks} * ACT_BANK_DEPTH;
    wire [15:0] sram_act_base_16 = reg_sram_base[15:0];
    wire [15:0] sram_out_base_16 = reg_sram_base[31:16];
    wire [31:0] act_addr_mask_32 = (32'd1 << ACT_ADDR_W) - 32'd1;
    wire [15:0] cfg_out_base_16  = sram_out_base_16 & act_addr_mask_32[15:0];

    // --- Controller ↔ DMA ---
    wire        dma_start, dma_dir;
    wire [31:0] dma_ext_addr;
    wire [15:0] dma_sram_addr, dma_xfer_len;
    wire        dma_busy, dma_done;
    wire        st_dma_start, st_dma_active;
    wire [31:0] st_dma_ext_addr, st_dma_out_stride;
    wire [15:0] st_dma_sram_addr, st_dma_xfer_len;
    wire [15:0] st_dma_row_len, st_dma_row_count, st_dma_src_row_len;
    wire        rd_dma_busy, rd_dma_done;
    wire        wr_dma_busy, wr_dma_done;

    // --- Hardware Command Queue (CMDQ) ---
    wire        cmdq_csr_we;
    wire [11:0] cmdq_csr_addr;
    wire [31:0] cmdq_csr_wdata;
    wire        cmdq_busy, cmdq_done, cmdq_error, cmdq_done_pulse;
    wire [15:0] cmdq_steps_done;
    wire        cmdq_addr_upd_en;
    wire [31:0] cmdq_addr_upd;
    wire        cmdq_start, cmdq_step_en, cmdq_state_rst;
    wire [31:0] reg_cmdq_addr;

    // --- Controller ↔ Compute ---
    wire        compute_start, compute_done;
    wire        compute_single_tile_en;
    wire [15:0] compute_external_tile_y, compute_external_tile_x;
    wire [15:0] compute_external_out_y,  compute_external_out_x;
    wire [15:0] compute_external_tile_h, compute_external_tile_w;
    wire        compute_external_origin_en, compute_halo_expand_en;
    wire signed [16:0] compute_external_origin_h, compute_external_origin_w;
    wire [15:0] compute_external_tile_in_w;
    wire        oc_group_done, wgt_reload_done;
    wire        group_major_en;
    wire        ks_pp_en;
    wire [15:0] oc_group_idx;
    wire [15:0] wgt_k_start;
    wire [1:0]  dma_sram_sel;
    wire        act_role_swap;
    wire        next_param_ready;
    wire [15:0] compute_param_base;
    wire [15:0] compute_wgt_base;

    // --- DMA ↔ SRAM MUX ---
    wire                   dma_sram_en;
    wire [DMA_WORDS-1:0]   dma_sram_we;
    wire [15:0]            dma_sram_addr_o;
    wire [DMA_DATA_W-1:0]  dma_sram_wdata;
    wire [31:0]            dma_sram_rdata;
    wire                   dma_sram_wide_en;
    wire [15:0]            dma_sram_wide_addr;
    wire [`SRAM_B_WIDTH-1:0] dma_sram_rdata_wide;
    wire                   compute_uses_ofm_b;

    // --- Performance counters ---
    reg  [31:0] perf_cycle_cnt;
    reg  [31:0] mac_cnt;
    reg  [31:0] perf_dma_cnt;
    reg  [31:0] perf_compute_cnt;
    reg  [31:0] perf_overlap_cnt;
    reg         compute_active;
    wire        mac_fire;
    wire [6:0]  mac_lanes;
    wire [6:0]  compute_state;

    // Compute FSM cycle histogram. The five original counters say how much
    // of a layer is DMA and how much overlaps; these say what the engine is
    // doing in the cycles it is not issuing MACs, which is what decides
    // whether a layer is limited by data supply, writeback or setup.
    reg  [31:0] perf_st_mac_cnt;   // row / depthwise MAC issue
    reg  [31:0] perf_st_wait_cnt;  // gather, weight stream, DB wait
    reg  [31:0] perf_st_wb_cnt;    // PPU and SRAM stores
    reg  [31:0] perf_st_pool_cnt;  // pool read / accumulate / divide
    reg  [31:0] perf_st_add_cnt;   // elementwise add
    reg  [31:0] perf_st_rsz_cnt;   // resize
    reg  [31:0] perf_st_cfg_cnt;   // layer, tile and oc-group setup
    reg  [31:0] perf_st_oth_cnt;   // anything not classified above

    // Second-level split of the wait bucket. The three sources need
    // completely different fixes: activation supply wants deeper
    // pipelining, weight streaming wants residency, tile switching is a
    // scheduling problem.
    reg  [31:0] perf_wait_act_cnt; // row gather filling, pool/add act reads
    reg  [31:0] perf_wait_wgt_cnt; // weight stream and oc-group reload
    reg  [31:0] perf_wait_db_cnt;  // tile ping-pong handshake
    reg  [31:0] perf_wait_store_cnt; // ... of which waiting for the DDR writeback
    // Cycles inside the MAC state that did not issue a MAC. Non-zero here
    // means the gather is not running ahead of the array.
    reg  [31:0] perf_mac_idle_cnt;
    wire        ctrl_store_phase;

    // State groups mirror the npu_compute localparams. Keeping the numbers
    // here avoids threading the FSM enum through the hierarchy.
    wire st_is_mac  = (compute_state == 7'd70)   // S_ROW_MAC
                   || (compute_state == 7'd20);  // S_DW_COMPUTE
    wire st_is_wait = (compute_state == 7'd74)   // S_ROW_FILL
                   || (compute_state == 7'd68)   // S_ROW_WGT
                   || (compute_state == 7'd62)   // S_TILE_WAIT_DB
                   || (compute_state == 7'd63);  // S_WAIT_WGT_RELOAD
    wire st_is_wb   = (compute_state == 7'd71)   // S_ROW_PUSH
                   || (compute_state == 7'd72)   // S_ROW_TAIL
                   || (compute_state == 7'd21)   // S_DW_DRAIN
                   || (compute_state == 7'd25)   // S_DW_PPU_WAIT
                   || (compute_state == 7'd35)   // S_POOL_PPU
                   || (compute_state == 7'd36)   // S_POOL_PPU_WAIT
                   || (compute_state == 7'd37)   // S_POOL_WB
                   || (compute_state == 7'd45)   // S_ADD_PPU
                   || (compute_state == 7'd46)   // S_ADD_PPU_WAIT
                   || (compute_state == 7'd47)   // S_ADD_WB
                   || (compute_state == 7'd57)   // S_RESIZE_PPU
                   || (compute_state == 7'd58)   // S_RESIZE_PPU_WAIT
                   || (compute_state == 7'd59)   // S_RESIZE_WB
                   || (compute_state == 7'd78)   // S_ADD_VEC_WAIT
                   || (compute_state == 7'd79)   // S_ADD_VEC_WB
                   || (compute_state == 7'd84)   // S_POOL_VEC_WAIT
                   || (compute_state == 7'd85)   // S_POOL_VEC_WB
                   || (compute_state == 7'd91)   // S_RSZ_VEC_WAIT
                   || (compute_state == 7'd92);  // S_RSZ_VEC_WB
    wire st_is_pool = (compute_state == 7'd81)   // S_POOL_VEC_READ
                   || (compute_state == 7'd82)   // S_POOL_VEC_ACC
                   || (compute_state == 7'd87)   // S_POOL_VEC_DIV
                   || (compute_state == 7'd32)   // S_POOL_READ
                   || (compute_state == 7'd33)   // S_POOL_ACC
                   || (compute_state == 7'd34);  // S_POOL_DIV
    wire st_is_add  = (compute_state == 7'd75)   // S_ADD_VEC_READ_A
                   || (compute_state == 7'd76)   // S_ADD_VEC_READ_B
                   || (compute_state == 7'd77)   // S_ADD_VEC_COMPUTE
                   || (compute_state == 7'd42)   // S_ADD_READ_A
                   || (compute_state == 7'd43)   // S_ADD_READ_B
                   || (compute_state == 7'd44);  // S_ADD_COMPUTE
    wire st_is_rsz  = (compute_state >= 7'd49 && compute_state <= 7'd61)
                   || (compute_state == 7'd64)
                   || (compute_state == 7'd65)
                   || (compute_state == 7'd89)   // S_RSZ_VEC_READ
                   || (compute_state == 7'd90);  // S_RSZ_VEC_PPU
    wire st_is_cfg  = (compute_state == 7'd1)    // S_TILE_SETUP
                   || (compute_state == 7'd2)    // S_OC_SETUP
                   || (compute_state == 7'd16)   // S_OC_NEXT
                   || (compute_state == 7'd17)   // S_TILE_NEXT
                   || (compute_state == 7'd18)   // S_DONE
                   || (compute_state == 7'd19)   // S_DW_WGT_LOAD
                   || (compute_state == 7'd22)   // S_DW_PARAM
                   || (compute_state == 7'd30)   // S_POOL_SETUP
                   || (compute_state == 7'd31)   // S_POOL_CH_SETUP
                   || (compute_state == 7'd39)   // S_POOL_CH_NEXT
                   || (compute_state == 7'd40)   // S_ADD_SETUP
                   || (compute_state == 7'd41)   // S_ADD_PARAM
                   || (compute_state == 7'd48)   // S_ADD_NEXT
                   || (compute_state == 7'd73)   // S_ROW_GRP
                   || (compute_state == 7'd80)   // S_POOL_VEC_PARAM
                   || (compute_state == 7'd86)   // S_POOL_VEC_NEXT
                   || (compute_state == 7'd88);  // S_RSZ_VEC_PARAM
    wire st_active  = compute_active;
    wire st_cls     = st_is_mac | st_is_wait | st_is_wb | st_is_pool
                    | st_is_add | st_is_rsz | st_is_cfg;

    // Split of the wait bucket by what the engine is blocked on.
    wire wt_wgt = (compute_state == 7'd68)   // S_ROW_WGT
               || (compute_state == 7'd63);  // S_WAIT_WGT_RELOAD
    wire wt_db  = (compute_state == 7'd62);  // S_TILE_WAIT_DB
    wire wt_act = st_is_wait & ~wt_wgt & ~wt_db;
    wire wt_store = wt_db & ctrl_store_phase;
    // A MAC-state cycle with no MAC issue: the array is starved.
    wire mac_idle = st_is_mac & ~mac_fire;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_cycle_cnt <= 32'd0;
            mac_cnt        <= 32'd0;
            perf_dma_cnt   <= 32'd0;
            perf_compute_cnt <= 32'd0;
            perf_overlap_cnt <= 32'd0;
            compute_active <= 1'b0;
            perf_st_mac_cnt  <= 32'd0;
            perf_st_wait_cnt <= 32'd0;
            perf_st_wb_cnt   <= 32'd0;
            perf_st_pool_cnt <= 32'd0;
            perf_st_add_cnt  <= 32'd0;
            perf_st_rsz_cnt  <= 32'd0;
            perf_st_cfg_cnt  <= 32'd0;
            perf_st_oth_cnt  <= 32'd0;
            perf_wait_act_cnt <= 32'd0;
            perf_wait_wgt_cnt <= 32'd0;
            perf_wait_db_cnt  <= 32'd0;
            perf_mac_idle_cnt <= 32'd0;
            perf_wait_store_cnt <= 32'd0;
        end else if (ctrl_soft_rst) begin
            perf_cycle_cnt <= 32'd0;
            mac_cnt        <= 32'd0;
            perf_dma_cnt   <= 32'd0;
            perf_compute_cnt <= 32'd0;
            perf_overlap_cnt <= 32'd0;
            compute_active <= 1'b0;
            perf_st_mac_cnt  <= 32'd0;
            perf_st_wait_cnt <= 32'd0;
            perf_st_wb_cnt   <= 32'd0;
            perf_st_pool_cnt <= 32'd0;
            perf_st_add_cnt  <= 32'd0;
            perf_st_rsz_cnt  <= 32'd0;
            perf_st_cfg_cnt  <= 32'd0;
            perf_st_oth_cnt  <= 32'd0;
            perf_wait_act_cnt <= 32'd0;
            perf_wait_wgt_cnt <= 32'd0;
            perf_wait_db_cnt  <= 32'd0;
            perf_mac_idle_cnt <= 32'd0;
            perf_wait_store_cnt <= 32'd0;
        end else begin
            if (compute_start)
                compute_active <= 1'b1;
            if (compute_done)
                compute_active <= 1'b0;
            if (hw_busy) begin
                perf_cycle_cnt <= perf_cycle_cnt + 1;
                if (dma_busy)
                    perf_dma_cnt <= perf_dma_cnt + 1;
                if (compute_active || compute_start)
                    perf_compute_cnt <= perf_compute_cnt + 1;
                if (dma_busy && (compute_active || compute_start))
                    perf_overlap_cnt <= perf_overlap_cnt + 1;
                // Row & DW MACs: mac_lanes products on a mac_fire cycle.
                if (mac_fire)
                    mac_cnt <= mac_cnt + {25'd0, mac_lanes};
            end
            // Histogram runs while the engine is active, so the buckets sum
            // to the compute-active span even when the DMA is the limiter.
            if (st_active) begin
                if (st_is_mac)
                    perf_st_mac_cnt  <= perf_st_mac_cnt + 1;
                else if (st_is_wait)
                    perf_st_wait_cnt <= perf_st_wait_cnt + 1;
                else if (st_is_wb)
                    perf_st_wb_cnt   <= perf_st_wb_cnt + 1;
                else if (st_is_pool)
                    perf_st_pool_cnt <= perf_st_pool_cnt + 1;
                else if (st_is_add)
                    perf_st_add_cnt  <= perf_st_add_cnt + 1;
                else if (st_is_rsz)
                    perf_st_rsz_cnt  <= perf_st_rsz_cnt + 1;
                else if (st_is_cfg)
                    perf_st_cfg_cnt  <= perf_st_cfg_cnt + 1;
                else
                    perf_st_oth_cnt  <= perf_st_oth_cnt + 1;
            end
            if (wt_act)
                perf_wait_act_cnt <= perf_wait_act_cnt + 1;
            if (wt_wgt)
                perf_wait_wgt_cnt <= perf_wait_wgt_cnt + 1;
            if (wt_db)
                perf_wait_db_cnt  <= perf_wait_db_cnt + 1;
            if (wt_store)
                perf_wait_store_cnt <= perf_wait_store_cnt + 1;
            if (mac_idle)
                perf_mac_idle_cnt <= perf_mac_idle_cnt + 1;
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // CSR — Wishbone Slave Register File
    // ════════════════════════════════════════════════════════════════════

    npu_csr #(
        .ARRAY_SZ     (ARRAY_SIZE),
        .SPAD_KB_P    (SPAD_KB),
        .PARAM_DEPTH_P(PARAM_DEPTH),
        .DMA_BUS_W_P  (DMA_DATA_W),
        .DMA_PROTO_P  (`DMA_BUS_PROTO)
    ) u_csr (
        .clk            (clk),
        .rst_n          (rst_n),
        // Wishbone slave
        .wb_cyc_i       (wb_slv_cyc_i),
        .wb_stb_i       (wb_slv_stb_i),
        .wb_we_i        (wb_slv_we_i),
        .wb_adr_i       (wb_slv_adr_i),
        .wb_dat_i       (wb_slv_dat_i),
        .wb_sel_i       (wb_slv_sel_i),
        .wb_dat_o       (wb_slv_dat_o),
        .wb_ack_o       (wb_slv_ack_o),
        // Hardware status inputs
        .hw_busy        (hw_busy),
        .hw_dma_busy    (dma_busy),
        .hw_done        (hw_done),
        .hw_error       (hw_error),
        .hw_dma_done    (dma_done),
        .hw_error_code  (hw_error_code),
        .hw_curr_layer  (hw_curr_layer),
        .hw_perf_cnt    (perf_cycle_cnt),
        .hw_mac_cnt     (mac_cnt),
        .hw_perf_dma_cnt(perf_dma_cnt),
        .hw_perf_compute_cnt(perf_compute_cnt),
        .hw_perf_overlap_cnt(perf_overlap_cnt),
        .hw_perf_st_mac_cnt (perf_st_mac_cnt),
        .hw_perf_st_wait_cnt(perf_st_wait_cnt),
        .hw_perf_st_wb_cnt  (perf_st_wb_cnt),
        .hw_perf_st_pool_cnt(perf_st_pool_cnt),
        .hw_perf_st_add_cnt (perf_st_add_cnt),
        .hw_perf_st_rsz_cnt (perf_st_rsz_cnt),
        .hw_perf_st_cfg_cnt (perf_st_cfg_cnt),
        .hw_perf_st_oth_cnt (perf_st_oth_cnt),
        .hw_perf_wait_act_cnt(perf_wait_act_cnt),
        .hw_perf_wait_wgt_cnt(perf_wait_wgt_cnt),
        .hw_perf_wait_db_cnt (perf_wait_db_cnt),
        .hw_perf_mac_idle_cnt(perf_mac_idle_cnt),
        .hw_perf_wait_store_cnt(perf_wait_store_cnt),
        .hw_next_param_ready(next_param_ready),
        .hw_super_slot_en(super_slot_en),
        .hw_super_slot   (super_slot_select),
        // Control outputs
        .ctrl_start     (ctrl_start),
        .ctrl_abort     (ctrl_abort),
        .ctrl_soft_rst  (ctrl_soft_rst),
        .ctrl_auto_next (ctrl_auto_next),
        .ctrl_super_req (ctrl_super_req),
        .ctrl_super_has_add(ctrl_super_has_add),
        .ctrl_super_stream_param(ctrl_super_stream_param),
        .ctrl_super_slot(ctrl_super_slot),
        .ctrl_super_slot_valid(ctrl_super_slot_valid),
        .reg_layer_count(reg_layer_count),
        .irq_o          (irq_o),
        // Layer parameters
        .reg_layer_mode (reg_layer_mode),
        .reg_in_dim_hw  (reg_in_dim_hw),
        .reg_in_dim_c   (reg_in_dim_c),
        .reg_out_dim_hw (reg_out_dim_hw),
        .reg_out_dim_c  (reg_out_dim_c),
        .reg_kernel_size(reg_kernel_size),
        .reg_stride     (reg_stride),
        .reg_padding    (reg_padding),
        .reg_pool_cfg   (reg_pool_cfg),
        .reg_resize_cfg (reg_resize_cfg),
        .reg_deconv_cfg (reg_deconv_cfg),
        .reg_concat_cfg (reg_concat_cfg),
        .reg_tile_cfg   (reg_tile_cfg),
        .reg_tile_count (reg_tile_count),
        .reg_sram_base  (reg_sram_base),
        // DMA config
        .reg_dma_in_addr    (reg_dma_in_addr),
        .reg_dma_out_addr   (reg_dma_out_addr),
        .reg_dma_wgt_addr   (reg_dma_wgt_addr),
        .reg_dma_param_addr (reg_dma_param_addr),
        .reg_dma_in_stride  (reg_dma_in_stride),
        .reg_dma_out_stride (reg_dma_out_stride),
        .reg_dma_ctrl       (reg_dma_ctrl),
        .reg_dma_add_b_addr (reg_dma_add_b_addr),
        .reg_dma_add_param_addr(reg_dma_add_param_addr),
        .reg_dma_in_size    (reg_dma_in_size),
        .reg_dma_wgt_size   (reg_dma_wgt_size),
        .reg_dma_out_size   (reg_dma_out_size),
        .reg_dma_tile_in_size(reg_dma_tile_in_size),
        .reg_dma_tile_out_size(reg_dma_tile_out_size),
        .reg_dma_store_mode (reg_dma_store_mode),
        .reg_dma_row_cfg    (reg_dma_row_cfg),
        .reg_dma_wgt_per_oc (reg_dma_wgt_per_oc),
        .reg_wgt_layout     (reg_wgt_layout),
        .reg_tile_in_hw      (reg_tile_in_hw),
        .reg_next_param_addr (reg_next_param_addr),
        .reg_next_param_cfg  (reg_next_param_cfg),
        .reg_param_bank_ctrl (reg_param_bank_ctrl),
        .reg_wgt_sram_base   (reg_wgt_sram_base),
        .reg_param_sram_base (reg_param_sram_base),
        // Post-processing config
        .reg_post_ctrl          (reg_post_ctrl),
        .reg_post_param_addr    (reg_post_param_addr),
        .reg_post_param_count   (reg_post_param_count),
        .reg_post_clamp         (reg_post_clamp),
        .reg_post_act_cfg       (reg_post_act_cfg),
        .reg_post_add_param_addr(reg_post_add_param_addr),
        .reg_post_add_input_addr(reg_post_add_input_addr),
        .reg_post_add_stride    (reg_post_add_stride),
        // Offline precomputed geometry / stride / scale outputs
        .reg_kernel_eff         (reg_kernel_eff),
        .reg_kernel_vol         (reg_kernel_vol),
        .reg_k_depth            (reg_k_depth),
        .reg_in_hw_elems        (reg_in_hw_elems),
        .reg_in_total_words     (reg_in_total_words),
        .reg_tile_tail_hw       (reg_tile_tail_hw),
        .reg_tile_vol_00        (reg_tile_vol_00),
        .reg_tile_vol_01        (reg_tile_vol_01),
        .reg_tile_vol_10        (reg_tile_vol_10),
        .reg_tile_vol_11        (reg_tile_vol_11),
        .reg_ctrl_load_cfg      (reg_ctrl_load_cfg),
        .reg_ctrl_2d_xfer_0     (reg_ctrl_2d_xfer_0),
        .reg_ctrl_2d_xfer_1     (reg_ctrl_2d_xfer_1),
        .reg_ctrl_in_stride_b   (reg_ctrl_in_stride_b),
        .reg_ctrl_out_stride_b  (reg_ctrl_out_stride_b),
        .reg_ctrl_in_first_y    (reg_ctrl_in_first_y),
        .reg_ctrl_in_step_y     (reg_ctrl_in_step_y),
        .reg_ctrl_in_first_x    (reg_ctrl_in_first_x),
        .reg_ctrl_in_step_x     (reg_ctrl_in_step_x),
        .reg_ctrl_out_step_y    (reg_ctrl_out_step_y),
        .reg_ctrl_out_step_x    (reg_ctrl_out_step_x),
        .reg_ctrl_out_row_w     (reg_ctrl_out_row_w),
        .reg_ctrl_out_xfer_0    (reg_ctrl_out_xfer_0),
        .reg_ctrl_out_xfer_1    (reg_ctrl_out_xfer_1),
        .reg_ctrl_last_wgt_w    (reg_ctrl_last_wgt_w),
        .reg_ctrl_gm_xfer       (reg_ctrl_gm_xfer),
        .reg_pool_recip         (reg_pool_recip),
        .reg_rsz_scale_h_lo     (reg_rsz_scale_h_lo),
        .reg_rsz_scale_h_hi     (reg_rsz_scale_h_hi),
        .reg_rsz_scale_w_lo     (reg_rsz_scale_w_lo),
        .reg_rsz_scale_w_hi     (reg_rsz_scale_w_hi),
        .reg_rsz_tstep_h_lo     (reg_rsz_tstep_h_lo),
        .reg_rsz_tstep_h_hi     (reg_rsz_tstep_h_hi),
        .reg_rsz_tstep_w_lo     (reg_rsz_tstep_w_lo),
        .reg_rsz_tstep_w_hi     (reg_rsz_tstep_w_hi),
        .reg_rsz_cstep_h_lo     (reg_rsz_cstep_h_lo),
        .reg_rsz_cstep_h_hi     (reg_rsz_cstep_h_hi),
        .reg_rsz_cstep_w_lo     (reg_rsz_cstep_w_lo),
        .reg_rsz_cstep_w_hi     (reg_rsz_cstep_w_hi),
        .reg_super_in_xfer_0    (reg_super_in_xfer_0),
        .reg_super_in_xfer_1    (reg_super_in_xfer_1),
        .reg_super_in_row_w     (reg_super_in_row_w),
        .reg_super_in_col_w     (reg_super_in_col_w),
        .cmdq_csr_we            (cmdq_csr_we),
        .cmdq_csr_addr          (cmdq_csr_addr),
        .cmdq_csr_wdata         (cmdq_csr_wdata),
        .cmdq_busy              (cmdq_busy),
        .cmdq_done              (cmdq_done),
        .cmdq_error             (cmdq_error),
        .cmdq_done_pulse        (cmdq_done_pulse),
        .cmdq_steps_done        (cmdq_steps_done),
        .cmdq_addr_upd_en       (cmdq_addr_upd_en),
        .cmdq_addr_upd          (cmdq_addr_upd),
        .cmdq_start             (cmdq_start),
        .cmdq_step_en           (cmdq_step_en),
        .cmdq_state_rst         (cmdq_state_rst),
        .reg_cmdq_addr          (reg_cmdq_addr)
    );

    // ════════════════════════════════════════════════════════════════════
    // Controller — Layer Sequencer FSM
    // ════════════════════════════════════════════════════════════════════

    npu_ctrl #(
        .IFM_DEPTH   (IFM_DEPTH),
        .OFM_DEPTH   (OFM_DEPTH),
        .WGT_DEPTH   (WGT_DEPTH),
        .PARAM_DEPTH (PARAM_DEPTH)
    ) u_ctrl (
        .clk            (clk),
        .rst_n          (rst_n),
        // CSR interface
        .ctrl_start     (ctrl_start),
        .ctrl_abort     (ctrl_abort),
        .ctrl_soft_rst  (ctrl_soft_rst),
        .ctrl_super_req (ctrl_super_req),
        .ctrl_super_has_add(ctrl_super_has_add),
        .ctrl_super_stream_param(ctrl_super_stream_param),
        .ctrl_super_slot(ctrl_super_slot),
        .ctrl_super_slot_valid(ctrl_super_slot_valid),
        .super_slot_en   (super_slot_en),
        .super_slot_select(super_slot_select),
        .hw_busy        (hw_busy),
        .hw_done        (hw_done),
        .hw_error       (hw_error),
        .hw_error_code  (hw_error_code),
        .hw_curr_layer  (hw_curr_layer),
        // DMA control
        .dma_start      (dma_start),
        .dma_dir        (dma_dir),
        .dma_ext_addr   (dma_ext_addr),
        .dma_sram_addr  (dma_sram_addr),
        .dma_xfer_len   (dma_xfer_len),
        .dma_busy       (rd_dma_busy),
        .dma_done       (dma_done),
        // Dedicated Store DMA control
        .st_dma_en          (1'b1),
        .st_dma_start       (st_dma_start),
        .st_dma_ext_addr    (st_dma_ext_addr),
        .st_dma_sram_addr   (st_dma_sram_addr),
        .st_dma_xfer_len    (st_dma_xfer_len),
        .st_dma_row_len     (st_dma_row_len),
        .st_dma_row_count   (st_dma_row_count),
        .st_dma_src_row_len (st_dma_src_row_len),
        .st_dma_out_stride  (st_dma_out_stride),
        .st_dma_busy        (wr_dma_busy),
        .st_dma_done        (wr_dma_done),
        .st_dma_active      (st_dma_active),
        // Compute control
        .compute_start  (compute_start),
        .compute_single_tile_en(compute_single_tile_en),
        .compute_external_tile_y(compute_external_tile_y),
        .compute_external_tile_x(compute_external_tile_x),
        .compute_external_out_y (compute_external_out_y),
        .compute_external_out_x (compute_external_out_x),
        .compute_external_tile_h(compute_external_tile_h),
        .compute_external_tile_w(compute_external_tile_w),
        .compute_external_origin_en(compute_external_origin_en),
        .compute_external_origin_h(compute_external_origin_h),
        .compute_external_origin_w(compute_external_origin_w),
        .compute_external_tile_in_w(compute_external_tile_in_w),
        .compute_halo_expand_en(compute_halo_expand_en),
        .compute_done   (compute_done),
        .oc_group_done  (oc_group_done),
        .oc_group_idx   (oc_group_idx),
        .wgt_k_start    (wgt_k_start),
        .wgt_reload_done(wgt_reload_done),
        .group_major_en (group_major_en),
        .ks_pp_en       (ks_pp_en),
        .dma_sram_sel   (dma_sram_sel),
        .act_role_swap  (act_role_swap),
        // Layer configuration from CSR
        .cfg_dma_in_addr    (reg_dma_in_addr),
        .cfg_dma_out_addr   (reg_dma_out_addr),
        .cfg_dma_wgt_addr   (reg_dma_wgt_addr),
        .cfg_dma_param_addr (reg_dma_param_addr),
        .cfg_dma_in_size    (reg_dma_in_size),
        .cfg_dma_wgt_size   (reg_dma_wgt_size),
        .cfg_wgt_sram_base  (reg_wgt_sram_base),
        .cfg_param_sram_base(reg_param_sram_base),
        .cfg_dma_wgt_per_oc (reg_dma_wgt_per_oc),
        .cfg_wgt_layout     (reg_wgt_layout[0]),
        .cfg_dma_out_size   (reg_dma_out_size),
        .cfg_tile_in_size   (reg_dma_tile_in_size),
        .cfg_param_count    (reg_post_param_count[15:0]),
        .cfg_dma_ctrl       (reg_dma_ctrl),
        .cfg_dma_in_stride  (reg_dma_in_stride),
        .cfg_dma_out_stride (reg_dma_out_stride),
        .cfg_layer_mode     (reg_layer_mode),
        .cfg_out_base       (cfg_out_base_16),
        .cfg_dma_add_b_addr (reg_dma_add_b_addr),
        .cfg_param_preloaded(reg_param_bank_ctrl[1]),
        .cfg_param_bank     (reg_param_bank_ctrl[0]),
        .cfg_next_param_en  (reg_next_param_cfg[31]),
        .cfg_next_param_addr(reg_next_param_addr),
        .cfg_next_param_words(reg_next_param_cfg[15:0]),
        .cfg_next_param_bank(reg_param_bank_ctrl[2]),
        .next_param_ready   (next_param_ready),
        .compute_param_base (compute_param_base),
        .compute_wgt_base   (compute_wgt_base),
        // Per-tile store (2D DMA for NHWC)
        .cfg_dma_store_mode    (reg_dma_store_mode),
        .cfg_dma_tile_out_size (reg_dma_tile_out_size),
        .cfg_out_w             (reg_out_dim_hw[15:0]),
        .cfg_out_h             (reg_out_dim_hw[31:16]),
        .cfg_out_c             (reg_out_dim_c[15:0]),
        .cfg_in_w              (reg_in_dim_hw[15:0]),
        .cfg_in_h              (reg_in_dim_hw[31:16]),
        .cfg_in_c              (reg_in_dim_c[15:0]),
        .cfg_stride_h          (reg_stride[7:0]),
        .cfg_stride_w          (reg_stride[15:8]),
        .cfg_kernel_h          (reg_kernel_size[7:0]),
        .cfg_kernel_w          (reg_kernel_size[15:8]),
        .cfg_dilation_h        (eff_dilation_h),
        .cfg_dilation_w        (eff_dilation_w),
        .cfg_pad_top           (reg_padding[7:0]),
        .cfg_pad_left          (reg_padding[15:8]),
        .cfg_pool_cfg          (reg_pool_cfg),
        .cfg_tile_h            (reg_tile_cfg[15:0]),
        .cfg_tile_w            (reg_tile_cfg[31:16]),
        .cfg_tile_num_h        (reg_tile_count[15:0]),
        .cfg_tile_num_w        (reg_tile_count[31:16]),
        .cfg_int16             (reg_post_ctrl[7]),
        .tile_out_h_actual     (tile_out_h_actual),
        .tile_out_w_actual     (tile_out_w_actual),
        .dma_row_len           (dma_row_len),
        .dma_row_count         (dma_row_count),
        .dma_src_row_len       (dma_src_row_len),
        .dma_out_stride        (dma_out_stride),
        // Double-Buffer
        .ping_pong_flag     (ping_pong_flag),
        .db_prefetch_done   (db_prefetch_done),
        .ctrl_store_phase   (ctrl_store_phase),
        .tile_done          (tile_done),
        .cfg_act_bank_offset(p0_half_words),
        .cfg_ofm_bank_offset(p1_half_words),
        .cfg_wgt_depth      (eff_wgt_depth),
        // Auto-restart
        .ctrl_auto_next         (ctrl_auto_next),
        .cfg_layer_count        (reg_layer_count),
        // Offline precomputed geometry / step CSRs
        .cfg_pool_recip         (reg_pool_recip),
        .cfg_tile_in_hw         (reg_tile_in_hw),
        .cfg_kernel_eff         (reg_kernel_eff),
        .cfg_kernel_vol         (reg_kernel_vol),
        .cfg_k_depth            (reg_k_depth),
        .cfg_in_hw_elems        (reg_in_hw_elems),
        .cfg_tile_tail_hw       (reg_tile_tail_hw),
        .cfg_ctrl_load_cfg      (reg_ctrl_load_cfg),
        .cfg_ctrl_2d_xfer_0     (reg_ctrl_2d_xfer_0),
        .cfg_ctrl_2d_xfer_1     (reg_ctrl_2d_xfer_1),
        .cfg_ctrl_in_stride_b   (reg_ctrl_in_stride_b),
        .cfg_ctrl_out_stride_b  (reg_ctrl_out_stride_b),
        .cfg_ctrl_in_first_y    (reg_ctrl_in_first_y),
        .cfg_ctrl_in_step_y     (reg_ctrl_in_step_y),
        .cfg_ctrl_in_first_x    (reg_ctrl_in_first_x),
        .cfg_ctrl_in_step_x     (reg_ctrl_in_step_x),
        .cfg_ctrl_out_step_y    (reg_ctrl_out_step_y),
        .cfg_ctrl_out_step_x    (reg_ctrl_out_step_x),
        .cfg_ctrl_out_row_w     (reg_ctrl_out_row_w),
        .cfg_ctrl_out_xfer_0    (reg_ctrl_out_xfer_0),
        .cfg_ctrl_out_xfer_1    (reg_ctrl_out_xfer_1),
        .cfg_ctrl_last_wgt_w    (reg_ctrl_last_wgt_w),
        .cfg_ctrl_gm_xfer       (reg_ctrl_gm_xfer),
        .cfg_rsz_cstep_h        ({reg_rsz_cstep_h_hi, reg_rsz_cstep_h_lo}),
        .cfg_rsz_cstep_w        ({reg_rsz_cstep_w_hi, reg_rsz_cstep_w_lo}),
        .cfg_super_in_xfer_0    (reg_super_in_xfer_0),
        .cfg_super_in_xfer_1    (reg_super_in_xfer_1),
        .cfg_super_in_row_w     (reg_super_in_row_w),
        .cfg_super_in_col_w     (reg_super_in_col_w)
    );

    // ════════════════════════════════════════════════════════════════════
    // Decoupled Read/Write DMA Engines + Burst-Atomic Wishbone Arbiter
    // ════════════════════════════════════════════════════════════════════

    wire                  rd_wb_cyc, rd_wb_stb, rd_wb_we;
    wire [31:0]           rd_wb_adr;
    wire [DMA_DATA_W-1:0] rd_wb_dat;
    wire [DMA_SEL_W-1:0]  rd_wb_sel;
    wire [2:0]            rd_wb_cti;
    wire [4:0]            rd_wb_burst_beats;
    wire                  rd_wb_ack;

    wire                  wr_wb_cyc, wr_wb_stb, wr_wb_we;
    wire [31:0]           wr_wb_adr;
    wire [DMA_DATA_W-1:0] wr_wb_dat;
    wire [DMA_SEL_W-1:0]  wr_wb_sel;
    wire [2:0]            wr_wb_cti;
    wire [4:0]            wr_wb_burst_beats;
    wire                  wr_wb_ack;

    wire                  cq_wb_cyc, cq_wb_stb, cq_wb_we;
    wire [31:0]           cq_wb_adr;
    wire [DMA_DATA_W-1:0] cq_wb_dat;
    wire [DMA_SEL_W-1:0]  cq_wb_sel;
    wire [2:0]            cq_wb_cti;
    wire [4:0]            cq_wb_burst_beats;
    wire                  cq_wb_ack;

    wire                  arb_wb_cyc, arb_wb_stb, arb_wb_we;
    wire [31:0]           arb_wb_adr;
    wire [DMA_DATA_W-1:0] arb_wb_dat_o, arb_wb_dat_i;
    wire [DMA_SEL_W-1:0]  arb_wb_sel;
    wire [2:0]            arb_wb_cti;
    wire [4:0]            arb_wb_burst_beats;
    wire                  arb_wb_ack;

    wire                  rd_la_valid, rd_la_ready;
    wire [31:0]           rd_la_addr;
    wire [4:0]            rd_la_beats;
    wire                  rd_pf_valid, rd_pf_we;
    wire [31:0]           rd_pf_addr;
    wire                  wr_pf_valid, wr_pf_we;
    wire [31:0]           wr_pf_addr;

    wire        wr_use_bg = st_dma_active || st_dma_start;
    assign      dma_busy  = rd_dma_busy || wr_dma_busy;
    assign      dma_done  = rd_dma_done || (!st_dma_active && wr_dma_done);

    npu_dma #(
        .ADDR_W      (32),
        .DATA_W      (DMA_DATA_W),
        .SRAM_ADDR_W (16)
    ) u_dma_rd (
        .clk            (clk),
        .rst_n          (engine_rst_n),
        // Load channel (DDR → SRAM Port A)
        .start          (dma_start && !dma_dir),
        .abort          (ctrl_abort),
        .dir            (1'b0),
        .ext_addr       (dma_ext_addr),
        .sram_addr      (dma_sram_addr),
        .xfer_len       (dma_xfer_len),
        .burst_cfg      (reg_dma_ctrl[5:4]),
        .cfg_in_stride  (reg_dma_in_stride),
        .cfg_out_stride (dma_out_stride),
        .cfg_row_len    (dma_row_len),
        .cfg_row_count  (dma_row_count),
        .cfg_src_row_len(dma_src_row_len),
        .busy           (rd_dma_busy),
        .done_pulse     (rd_dma_done),
        .xfer_count     (),
        // Wishbone master (read channel)
        .wb_cyc_o       (rd_wb_cyc),
        .wb_stb_o       (rd_wb_stb),
        .wb_we_o        (rd_wb_we),
        .wb_adr_o       (rd_wb_adr),
        .wb_dat_o       (rd_wb_dat),
        .wb_sel_o       (rd_wb_sel),
        .wb_cti_o       (rd_wb_cti),
        .wb_burst_beats_o(rd_wb_burst_beats),
        .wb_ack_i       (rd_wb_ack),
        .wb_dat_i       (arb_wb_dat_i),
        // SRAM Port A write interface
        .sram_en        (dma_sram_en),
        .sram_we        (dma_sram_we),
        .sram_addr_o    (dma_sram_addr_o),
        .sram_wdata     (dma_sram_wdata),
        .sram_rdata     (dma_sram_rdata),
        .sram_wide_en   (),
        .sram_wide_addr (),
        .sram_rdata_wide({`SRAM_B_WIDTH{1'b0}}),
        .sram_wide_wait (1'b0),
        .la_valid_o     (rd_la_valid),
        .la_addr_o      (rd_la_addr),
        .la_beats_o     (rd_la_beats),
        .la_ready_i     (rd_la_ready),
        .pf_valid_o     (rd_pf_valid),
        .pf_addr_o      (rd_pf_addr),
        .pf_we_o        (rd_pf_we)
    );

    npu_dma #(
        .ADDR_W      (32),
        .DATA_W      (DMA_DATA_W),
        .SRAM_ADDR_W (16)
    ) u_dma_wr (
        .clk            (clk),
        .rst_n          (engine_rst_n),
        // Store channel (OFM Wide Port B → DDR)
        .start          (st_dma_start || (!st_dma_active && dma_start && dma_dir)),
        .abort          (ctrl_abort),
        .dir            (1'b1),
        .ext_addr       (wr_use_bg ? st_dma_ext_addr    : dma_ext_addr),
        .sram_addr      (wr_use_bg ? st_dma_sram_addr   : dma_sram_addr),
        .xfer_len       (wr_use_bg ? st_dma_xfer_len    : dma_xfer_len),
        .burst_cfg      (reg_dma_ctrl[5:4]),
        .cfg_in_stride  (32'd0),
        .cfg_out_stride (wr_use_bg ? st_dma_out_stride  : dma_out_stride),
        .cfg_row_len    (wr_use_bg ? st_dma_row_len     : dma_row_len),
        .cfg_row_count  (wr_use_bg ? st_dma_row_count   : dma_row_count),
        .cfg_src_row_len(wr_use_bg ? st_dma_src_row_len : dma_src_row_len),
        .busy           (wr_dma_busy),
        .done_pulse     (wr_dma_done),
        .xfer_count     (),
        // Wishbone master (write channel)
        .wb_cyc_o       (wr_wb_cyc),
        .wb_stb_o       (wr_wb_stb),
        .wb_we_o        (wr_wb_we),
        .wb_adr_o       (wr_wb_adr),
        .wb_dat_o       (wr_wb_dat),
        .wb_sel_o       (wr_wb_sel),
        .wb_cti_o       (wr_wb_cti),
        .wb_burst_beats_o(wr_wb_burst_beats),
        .wb_ack_i       (wr_wb_ack),
        .wb_dat_i       (arb_wb_dat_i),
        // SRAM Wide Port B read interface
        .sram_en        (),
        .sram_we        (),
        .sram_addr_o    (),
        .sram_wdata     (),
        .sram_rdata     (dma_sram_rdata),
        .sram_wide_en   (dma_sram_wide_en),
        .sram_wide_addr (dma_sram_wide_addr),
        .sram_rdata_wide(dma_sram_rdata_wide),
        .sram_wide_wait (compute_uses_ofm_b),
        .la_valid_o     (),
        .la_addr_o      (),
        .la_beats_o     (),
        .la_ready_i     (1'b0),
        .pf_valid_o     (wr_pf_valid),
        .pf_addr_o      (wr_pf_addr),
        .pf_we_o        (wr_pf_we)
    );

    npu_cmdq #(
        .ADDR_W (32),
        .DATA_W (DMA_DATA_W)
    ) u_cmdq (
        .clk                 (clk),
        .rst_n               (rst_n),
        .cmdq_start          (cmdq_start),
        .cmdq_step_en        (cmdq_step_en),
        .cmdq_state_rst      (cmdq_state_rst),
        .cmdq_addr_in        (reg_cmdq_addr),
        .cmdq_addr_upd_en    (cmdq_addr_upd_en),
        .cmdq_addr_upd       (cmdq_addr_upd),
        .ctrl_start          (ctrl_start),
        .ctrl_abort          (ctrl_abort),
        .ctrl_soft_rst       (ctrl_soft_rst),
        .hw_busy             (hw_busy),
        .hw_done             (hw_done),
        .hw_error            (hw_error),
        .hw_next_param_ready (next_param_ready),
        .dma_bus_busy        (dma_busy || dma_start || st_dma_start),
        .cmdq_busy           (cmdq_busy),
        .cmdq_done           (cmdq_done),
        .cmdq_error          (cmdq_error),
        .cmdq_done_pulse     (cmdq_done_pulse),
        .cmdq_steps_done     (cmdq_steps_done),
        .csr_we              (cmdq_csr_we),
        .csr_addr            (cmdq_csr_addr),
        .csr_wdata           (cmdq_csr_wdata),
        .wb_cyc_o            (cq_wb_cyc),
        .wb_stb_o            (cq_wb_stb),
        .wb_we_o             (cq_wb_we),
        .wb_adr_o            (cq_wb_adr),
        .wb_dat_o            (cq_wb_dat),
        .wb_sel_o            (cq_wb_sel),
        .wb_cti_o            (cq_wb_cti),
        .wb_burst_beats_o    (cq_wb_burst_beats),
        .wb_ack_i            (cq_wb_ack),
        .wb_dat_i            (arb_wb_dat_i)
    );

    // Zero-latency, burst-atomic Wishbone B4 arbiter:
    // Data DMAs (0=rd, 1=wr) share round-robin priority; CMDQ (2=cq) uses idle slots.
    reg        wb_locked;
    reg  [1:0] wb_owner;
    reg        wb_rr_last_wr;
    wire       cur_owner_active = wb_locked
                               && ((wb_owner == 2'd2) ? cq_wb_cyc
                                 : (wb_owner == 2'd1) ? wr_wb_cyc
                                                      : rd_wb_cyc);
    wire [1:0] grant_sel = cur_owner_active            ? wb_owner
                         : (rd_wb_cyc && wr_wb_cyc)    ? (wb_rr_last_wr ? 2'd0 : 2'd1)
                         : wr_wb_cyc                   ? 2'd1
                         : rd_wb_cyc                   ? 2'd0
                         : cq_wb_cyc                   ? 2'd2
                                                       : 2'd0;
    wire       any_wb_req = rd_wb_cyc || wr_wb_cyc || cq_wb_cyc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_locked     <= 1'b0;
            wb_owner      <= 2'd0;
            wb_rr_last_wr <= 1'b0;
        end else if (ctrl_soft_rst || ctrl_abort) begin
            wb_locked     <= 1'b0;
            wb_owner      <= 2'd0;
            wb_rr_last_wr <= 1'b0;
        end else begin
            wb_locked <= any_wb_req;
            wb_owner  <= grant_sel;
            if (rd_wb_cyc || wr_wb_cyc)
                wb_rr_last_wr <= (grant_sel == 2'd1);
        end
    end

    assign arb_wb_cyc         = (grant_sel == 2'd2) ? cq_wb_cyc         : (grant_sel == 2'd1) ? wr_wb_cyc         : rd_wb_cyc;
    assign arb_wb_stb         = (grant_sel == 2'd2) ? cq_wb_stb         : (grant_sel == 2'd1) ? wr_wb_stb         : rd_wb_stb;
    assign arb_wb_we          = (grant_sel == 2'd2) ? cq_wb_we          : (grant_sel == 2'd1) ? wr_wb_we          : rd_wb_we;
    assign arb_wb_adr         = (grant_sel == 2'd2) ? cq_wb_adr         : (grant_sel == 2'd1) ? wr_wb_adr         : rd_wb_adr;
    assign arb_wb_dat_o       = (grant_sel == 2'd2) ? cq_wb_dat         : (grant_sel == 2'd1) ? wr_wb_dat         : rd_wb_dat;
    assign arb_wb_sel         = (grant_sel == 2'd2) ? cq_wb_sel         : (grant_sel == 2'd1) ? wr_wb_sel         : rd_wb_sel;
    assign arb_wb_cti         = (grant_sel == 2'd2) ? cq_wb_cti         : (grant_sel == 2'd1) ? wr_wb_cti         : rd_wb_cti;
    assign arb_wb_burst_beats = (grant_sel == 2'd2) ? cq_wb_burst_beats : (grant_sel == 2'd1) ? wr_wb_burst_beats : rd_wb_burst_beats;
    assign rd_wb_ack          = (grant_sel == 2'd0) && arb_wb_ack;
    assign wr_wb_ack          = (grant_sel == 2'd1) && arb_wb_ack;
    assign cq_wb_ack          = (grant_sel == 2'd2) && arb_wb_ack;

`ifdef DMA_AXI4
    wire _unused_pf = &{1'b0, rd_pf_valid, rd_pf_addr, rd_pf_we, wr_pf_valid, wr_pf_addr, wr_pf_we};
    wire axi_la_ready;
    assign rd_la_ready = (grant_sel == 2'd0) && axi_la_ready;

    npu_wb_to_axi4 #(
        .ADDR_W (32),
        .DATA_W (DMA_DATA_W)
    ) u_axi4_bridge (
        .clk              (clk),
        .rst_n            (engine_rst_n),
        .wb_cyc_i         (arb_wb_cyc),
        .wb_stb_i         (arb_wb_stb),
        .wb_we_i          (arb_wb_we),
        .wb_adr_i         (arb_wb_adr),
        .wb_dat_i         (arb_wb_dat_o),
        .wb_sel_i         (arb_wb_sel),
        .wb_cti_i         (arb_wb_cti),
        .wb_burst_beats_i (arb_wb_burst_beats),
        .wb_la_mode_i     (grant_sel == 2'd0),
        .wb_la_valid_i    ((grant_sel == 2'd0) && rd_la_valid),
        .wb_la_adr_i      (rd_la_addr),
        .wb_la_beats_i    (rd_la_beats),
        .wb_la_ready_o    (axi_la_ready),
        .wb_ack_o         (arb_wb_ack),
        .wb_dat_o         (arb_wb_dat_i),
        .m_axi_awaddr     (m_axi_awaddr),
        .m_axi_awlen      (m_axi_awlen),
        .m_axi_awsize     (m_axi_awsize),
        .m_axi_awburst    (m_axi_awburst),
        .m_axi_awvalid    (m_axi_awvalid),
        .m_axi_awready    (m_axi_awready),
        .m_axi_wdata      (m_axi_wdata),
        .m_axi_wstrb      (m_axi_wstrb),
        .m_axi_wlast      (m_axi_wlast),
        .m_axi_wvalid     (m_axi_wvalid),
        .m_axi_wready     (m_axi_wready),
        .m_axi_bresp      (m_axi_bresp),
        .m_axi_bvalid     (m_axi_bvalid),
        .m_axi_bready     (m_axi_bready),
        .m_axi_araddr     (m_axi_araddr),
        .m_axi_arlen      (m_axi_arlen),
        .m_axi_arsize     (m_axi_arsize),
        .m_axi_arburst    (m_axi_arburst),
        .m_axi_arvalid    (m_axi_arvalid),
        .m_axi_arready    (m_axi_arready),
        .m_axi_rdata      (m_axi_rdata),
        .m_axi_rresp      (m_axi_rresp),
        .m_axi_rlast      (m_axi_rlast),
        .m_axi_rvalid     (m_axi_rvalid),
        .m_axi_rready     (m_axi_rready)
    );
`else
    wire _unused_burst_beats = &{1'b0, arb_wb_burst_beats, rd_la_valid, rd_la_addr, rd_la_beats};
    assign rd_la_ready       = 1'b0;
    assign wb_mst_cyc_o      = arb_wb_cyc;
    assign wb_mst_stb_o      = arb_wb_stb;
    assign wb_mst_we_o       = arb_wb_we;
    assign wb_mst_adr_o      = arb_wb_adr;
    assign wb_mst_dat_o      = arb_wb_dat_o;
    assign wb_mst_sel_o      = arb_wb_sel;
    assign wb_mst_cti_o      = arb_wb_cti;
    assign wb_mst_pf_valid_o = (grant_sel == 2'd1) ? wr_pf_valid : ((grant_sel == 2'd0) ? rd_pf_valid : 1'b0);
    assign wb_mst_pf_adr_o   = (grant_sel == 2'd1) ? wr_pf_addr  : rd_pf_addr;
    assign wb_mst_pf_we_o    = (grant_sel == 2'd1) ? wr_pf_we    : rd_pf_we;
    assign arb_wb_ack        = wb_mst_ack_i;
    assign arb_wb_dat_i      = wb_mst_dat_i;
`endif

    // ════════════════════════════════════════════════════════════════════
    // SRAM Banks
    // ════════════════════════════════════════════════════════════════════

    // Port A: DMA (load -> IFM, store -> OFM; concat preload -> OFM)
    // Port B: IFM 512-bit read; OFM 512-bit RMW/store read + write
    // act_role_swap swaps the two logical partitions so a fused next layer
    // reads the previous OFM without a memcpy.
    wire                    act_a_en;
    wire [DMA_WORDS-1:0]    act_a_we;
    wire [ACT_ADDR_W-1:0]   act_a_addr;
    wire [DMA_DATA_W-1:0]   act_a_wdata;
    wire [31:0]             act_a_rdata;
    wire                    ofm_a_en;
    wire [DMA_WORDS-1:0]    ofm_a_we;
    wire [ACT_ADDR_W-1:0]   ofm_a_addr;
    wire [DMA_DATA_W-1:0]   ofm_a_wdata;
    wire [31:0]             ofm_a_rdata;
    wire                    act_b_en;
    wire [ACT_ADDR_W-1:0]   act_b_addr;
    wire [`SRAM_B_WIDTH-1:0] act_b_rdata;
    wire                    ofm_b_en;
    wire [ACT_ADDR_W-1:0]   ofm_b_addr;
    wire [`SRAM_B_WIDTH-1:0] ofm_b_rdata;
    wire                    act_phys0_b_we, ofm_phys1_b_we;

    wire                    wgt_a_en;
    wire [DMA_WORDS-1:0]    wgt_a_we;
    wire [WGT_ADDR_W-1:0]   wgt_a_addr;
    wire [DMA_DATA_W-1:0]   wgt_a_wdata;
    wire [31:0]             wgt_a_rdata;
    wire                    wgt_b_en;
    wire [WGT_ADDR_W-1:0]   wgt_b_addr;
    wire [`SRAM_B_WIDTH-1:0] wgt_b_rdata;

    npu_act_pool #(
        .BANK_DEPTH (ACT_BANK_DEPTH),
        .NUM_BANKS  (NUM_POOL_BANKS),
        .ADDR_W     (ACT_ADDR_W),
        .PORT_A_W   (DMA_DATA_W)
    ) u_act_pool (
        .clk            (clk),
        .rst_n          (rst_n),
        .p0_banks       (eff_p0_banks),
        .wgt_banks      (eff_wgt_banks),
        // Partition 0 (logical phys0)
        .p0_a_en        (act_a_en),
        .p0_a_we        (act_a_we),
        .p0_a_addr      (act_a_addr),
        .p0_a_wdata     (act_a_wdata),
        .p0_a_rdata     (act_a_rdata),
        .p0_b_en        (act_b_en),
        .p0_b_we        (act_phys0_b_we),
        .p0_b_addr      (act_b_addr),
        .p0_b_wdata     (act_b_wr_data),
        .p0_b_wmask     (act_phys0_b_we ? act_b_wr_mask : 64'd0),
        .p0_b_wdata_wide(act_b_wr_wide),
        .p0_b_rdata     (act_b_rdata),
        // Partition 1 (logical phys1)
        .p1_a_en        (ofm_a_en),
        .p1_a_we        (ofm_a_we),
        .p1_a_addr      (ofm_a_addr),
        .p1_a_wdata     (ofm_a_wdata),
        .p1_a_rdata     (ofm_a_rdata),
        .p1_b_en        (ofm_b_en),
        .p1_b_we        (ofm_phys1_b_we),
        .p1_b_addr      (ofm_b_addr),
        .p1_b_wdata     (act_b_wr_data),
        .p1_b_wmask     (ofm_phys1_b_we ? act_b_wr_mask : 64'd0),
        .p1_b_wdata_wide(act_b_wr_wide),
        .p1_b_rdata     (ofm_b_rdata),
        // Partition 2 (logical Weight SRAM)
        .p2_a_en        (wgt_a_en),
        .p2_a_we        (wgt_a_we),
        .p2_a_addr      (wgt_a_addr),
        .p2_a_wdata     (wgt_a_wdata),
        .p2_a_rdata     (wgt_a_rdata),
        .p2_b_en        (wgt_b_en),
        .p2_b_addr      (wgt_b_addr),
        .p2_b_rdata     (wgt_b_rdata)
    );

    // --- Parameter SRAM ---
    // Port A: DMA access (load per-channel params)
    // Port B: PPU reads during post-processing
    wire                      param_a_en;
    wire [DMA_WORDS-1:0]      param_a_we;
    wire [PARAM_ADDR_W-1:0]   param_a_addr;
    wire [DMA_DATA_W-1:0]     param_a_wdata;
    wire [31:0]               param_a_rdata;
    wire                        param_b_en;
    wire [PARAM_ADDR_W-1:0]     param_b_addr;
    wire [`SRAM_B_WIDTH-1:0]    param_b_rdata;

    npu_sram #(
        .DATA_W   (32),
        .DEPTH    (PARAM_DEPTH),
        .PORT_A_W (DMA_DATA_W),
        .PORT_B_W (`SRAM_B_WIDTH)
    ) u_sram_param (
        .clk    (clk),
        .a_en   (param_a_en),
        .a_we   (param_a_we),
        .a_addr (param_a_addr),
        .a_wdata(param_a_wdata),
        .a_rdata(param_a_rdata),
        .b_en   (param_b_en),
        .b_we   (1'b0),
        .b_addr (param_b_addr),
        .b_wdata(32'd0),
        .b_rdata(param_b_rdata)
    );

    // ════════════════════════════════════════════════════════════════════
    // DMA ↔ SRAM MUX
    // ════════════════════════════════════════════════════════════════════
    //
    // The controller drives DMA with a direction and phase.
    // During weight load: DMA writes to weight SRAM
    // During act load: DMA writes to IFM
    // During param load: DMA writes to parameter SRAM
    // During output store: DMA reads from OFM
    //
    // We use the controller's FSM state (exposed via dma_dir and the
    // address range) to select which SRAM the DMA connects to.
    // V1 simplified: controller uses a dedicated SRAM select based on phase.
    //
    // For V1 we route based on the DMA ext_addr range from the controller.
    // Alternative: controller could expose a sram_select signal.
    // Here we use a simple approach: during controller phases, the DMA
    // sram_addr matches the target bank. The controller ensures no overlap.
    //
    // Since the controller drives DMA sequentially (wgt → act → param → store),
    // and we know which phase from dma_ext_addr vs cfg registers, we use the
    // controller's internal state. However, npu_ctrl doesn't export state.
    //
    // Best V1 approach: Add a 2-bit sram_bank_sel output to npu_ctrl.
    // For now, we decode from the ext_addr matching cfg addresses.

    // SRAM bank select: latch on dma_start (same timing as old address-compare)
    // Controller sets dma_sram_sel in same cycle as dma_start (both non-blocking)
    reg [1:0] dma_bank_sel;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            dma_bank_sel <= 2'd1;  // default: activation
        else if (ctrl_soft_rst || ctrl_abort)
            dma_bank_sel <= 2'd1;
        else if (dma_start && !dma_dir)
            dma_bank_sel <= dma_sram_sel;  // latch at load start, takes effect next cycle
    end

    // Logical IFM/OFM Port A (DMA). act_role_swap maps them onto phys0/phys1.
    wire ifm_dma_en = dma_sram_en && (dma_bank_sel == 2'd1);
    wire ofm_dma_en = dma_sram_en && (dma_bank_sel == 2'd3);

    assign act_a_en    = act_role_swap ? ofm_dma_en : ifm_dma_en;
    assign act_a_we    = dma_sram_we;
    assign act_a_addr  = dma_sram_addr_o[ACT_ADDR_W-1:0];
    assign act_a_wdata = dma_sram_wdata;

    assign ofm_a_en    = act_role_swap ? ifm_dma_en : ofm_dma_en;
    assign ofm_a_we    = dma_sram_we;
    assign ofm_a_addr  = dma_sram_addr_o[ACT_ADDR_W-1:0];
    assign ofm_a_wdata = dma_sram_wdata;

    assign wgt_a_en    = dma_sram_en && (dma_bank_sel == 2'd0);
    assign wgt_a_we    = dma_sram_we;
    assign wgt_a_addr  = dma_sram_addr_o[WGT_ADDR_W-1:0];
    assign wgt_a_wdata = dma_sram_wdata;

    assign param_a_en    = dma_sram_en && (dma_bank_sel == 2'd2);
    assign param_a_we    = dma_sram_we;
    assign param_a_addr  = dma_sram_addr_o[PARAM_ADDR_W-1:0];
    assign param_a_wdata = dma_sram_wdata;

    // DMA read data mux (store reads OFM = sel 3)
    wire [31:0] ofm_dma_rdata = act_role_swap ? act_a_rdata : ofm_a_rdata;
    assign dma_sram_rdata = (dma_bank_sel == 2'd0) ? wgt_a_rdata :
                            (dma_bank_sel == 2'd2) ? param_a_rdata :
                                                     ofm_dma_rdata;

    // ════════════════════════════════════════════════════════════════════
    // PPU — Post-Processing Unit (8-lane time-multiplexed bank)
    // ════════════════════════════════════════════════════════════════════

    wire signed [`DATA_WIDTH-1:0] ppu_out_data;
    wire                          ppu_out_valid;
    wire signed [`ACC_WIDTH-1:0]  ppu_acc_in;
    wire                          ppu_in_valid;
    wire signed [`ACC_WIDTH-1:0]  ppu_bias;
    wire [`PARAM_M_BITS-1:0]      ppu_mult_m;
    wire [`PARAM_S_BITS-1:0]      ppu_shift_s;
    wire signed [`PARAM_ZP_BITS-1:0] ppu_zero_point;

    wire [`ACC_WIDTH*`PPU_LANES-1:0]  ppu_acc_w, ppu_bias_w;
    wire [`PPU_LANES-1:0]              ppu_valid_w, ppu_vout_w;
    wire [15*`PPU_LANES-1:0]           ppu_mult_w;
    wire [6*`PPU_LANES-1:0]            ppu_shift_w;
    wire [16*`PPU_LANES-1:0]           ppu_zp_w;
    wire [`DATA_WIDTH*`PPU_LANES-1:0] ppu_out_w;

    npu_ppu_bank #(
        .N       (`PPU_LANES),
        .ACC_W   (`ACC_WIDTH),
        .DATA_W  (`DATA_WIDTH),
        .BIAS_W  (`BIAS_WIDTH),
        .MULT_W  (`PARAM_M_BITS),
        .SHIFT_W (`PARAM_S_BITS),
        .ZP_W    (`PARAM_ZP_BITS)
    ) u_ppu_bank (
        .clk        (clk),
        .rst_n      (engine_rst_n),
        .mode       (reg_post_ctrl[1:0]),
        .relu_en    (reg_post_ctrl[2]),
        .relu6_en   (reg_post_ctrl[3]),
        .bias_en    (reg_post_ctrl[6]),
        .zp_en      (reg_post_ctrl[5]),
        .int16_mode (reg_post_ctrl[7]),
        .clamp_max  (reg_post_clamp[`PARAM_ZP_BITS-1:0]),
        .acc_wide   (ppu_acc_w),
        .valid_wide (ppu_valid_w),
        .bias_wide  (ppu_bias_w),
        .mult_wide  (ppu_mult_w),
        .shift_wide (ppu_shift_w),
        .zp_wide    (ppu_zp_w),
        .acc_s      (ppu_acc_in),
        .valid_s    (ppu_in_valid),
        .bias_s     (ppu_bias),
        .mult_s     (ppu_mult_m),
        .shift_s    (ppu_shift_s),
        .zp_s       (ppu_zero_point),
        .out_wide   (ppu_out_w),
        .vout_wide  (ppu_vout_w),
        .out_s      (ppu_out_data),
        .vout_s     (ppu_out_valid)
    );

    // ════════════════════════════════════════════════════════════════════
    // Compute Micro-Sequencer (V2)
    // ════════════════════════════════════════════════════════════════════

    wire        compute_done_w;
    wire        act_b_wr_en;
    wire [ACT_ADDR_W-1:0] act_b_wr_addr;
    wire [31:0] act_b_wr_data;
    wire [63:0] act_b_wr_mask;
    wire [`SRAM_B_WIDTH-1:0] act_b_wr_wide;
    wire        act_b_rd_en;
    wire [ACT_ADDR_W-1:0] act_b_rd_addr;
    wire        act_rd_ofm;
    wire [`SRAM_B_WIDTH-1:0] act_rd_mux;

    // Compute engine handles full pipeline (compute + PPU + writeback) internally
    assign compute_done = compute_done_w;

    // DB_EN places the current tile in one half of the partition compute is
    // reading. After a fusion swap that partition is phys1 rather than phys0.
    wire [ACT_ADDR_W-1:0] ifm_db_half = act_role_swap
        ? p1_half_words[ACT_ADDR_W-1:0]
        : p0_half_words[ACT_ADDR_W-1:0];
    wire [ACT_ADDR_W-1:0] ofm_db_half = act_role_swap
        ? p0_half_words[ACT_ADDR_W-1:0]
        : p1_half_words[ACT_ADDR_W-1:0];
    wire [ACT_ADDR_W-1:0] effective_act_base = sram_act_base_16[ACT_ADDR_W-1:0]
        + (db_en_is_active && ping_pong_flag ? ifm_db_half : {ACT_ADDR_W{1'b0}});
    // Store DMA adds this same OFM half. The IFM half is a different size.
    wire [ACT_ADDR_W-1:0] effective_ofm_base = sram_out_base_16[ACT_ADDR_W-1:0]
        + (db_en_is_active && ping_pong_flag ? ofm_db_half : {ACT_ADDR_W{1'b0}});

    npu_compute #(
        .ARRAY_SIZE   (ARRAY_SIZE),
        .ACT_ADDR_W   (ACT_ADDR_W),
        .WGT_ADDR_W   (WGT_ADDR_W),
        .PARAM_ADDR_W (PARAM_ADDR_W),
        .DATA_W       (`DATA_WIDTH),
        .ACC_W        (`ACC_WIDTH)
    ) u_compute (
        .clk            (clk),
        .rst_n          (engine_rst_n),
        .start          (compute_start),
        .done           (compute_done_w),
        // Layer config from CSR
        .cfg_op_type    ({4'd0, reg_layer_mode[3:0]}),
        .cfg_int16      (reg_post_ctrl[7]),
        .cfg_in_c       (reg_in_dim_c[15:0]),
        .cfg_out_h      (reg_out_dim_hw[31:16]),
        .cfg_out_w      (reg_out_dim_hw[15:0]),
        .cfg_out_c      (reg_out_dim_c[15:0]),
        .cfg_kernel_h   (reg_kernel_size[7:0]),
        .cfg_kernel_w   (reg_kernel_size[15:8]),
        .cfg_dilation_h (eff_dilation_h),
        .cfg_dilation_w (eff_dilation_w),
        .cfg_stride_h   (reg_stride[7:0]),
        .cfg_stride_w   (reg_stride[15:8]),
        .cfg_pad_top    (reg_padding[7:0]),
        .cfg_pad_left   (reg_padding[15:8]),
        .cfg_tile_h     (reg_tile_cfg[15:0]),
        .cfg_tile_w     (reg_tile_cfg[31:16]),
        .cfg_tile_num_h (reg_tile_count[15:0]),
        .cfg_tile_num_w (reg_tile_count[31:16]),
        .cfg_in_w       (reg_in_dim_hw[15:0]),
        .cfg_in_h       (reg_in_dim_hw[31:16]),
        .cfg_in_zp      (reg_layer_mode[23:8]),
        .cfg_act_base   (effective_act_base),
        .cfg_out_base   (sram_out_base_16[ACT_ADDR_W-1:0]),
        .cfg_ofm_base   (effective_ofm_base),
        .cfg_wgt_base   (compute_wgt_base[WGT_ADDR_W-1:0]),
        .cfg_wgt_depth  (eff_wgt_depth),
        .cfg_pool_cfg   (reg_pool_cfg),
        .cfg_resize_cfg ((reg_layer_mode[3:0] == 4'd6) ? reg_deconv_cfg : reg_resize_cfg),
        .cfg_concat_cfg (reg_concat_cfg),
        .cfg_param_base (compute_param_base[PARAM_ADDR_W-1:0]),
        .cfg_2d_load    (npu_2d_load),  // 2D load when in_stride set
        // Offline precomputed geometry & scale CSRs
        .cfg_tile_in_hw     (reg_tile_in_hw),
        .cfg_kernel_eff     (reg_kernel_eff),
        .cfg_kernel_vol     (reg_kernel_vol),
        .cfg_k_depth        (reg_k_depth),
        .cfg_in_total_words (reg_in_total_words),
        .cfg_tile_tail_hw   (reg_tile_tail_hw),
        .cfg_tile_vol_00    (reg_tile_vol_00),
        .cfg_tile_vol_01    (reg_tile_vol_01),
        .cfg_tile_vol_10    (reg_tile_vol_10),
        .cfg_tile_vol_11    (reg_tile_vol_11),
        .cfg_pool_recip     (reg_pool_recip),
        .cfg_rsz_scale_h    ({reg_rsz_scale_h_hi, reg_rsz_scale_h_lo}),
        .cfg_rsz_scale_w    ({reg_rsz_scale_w_hi, reg_rsz_scale_w_lo}),
        .cfg_rsz_tstep_h    ({reg_rsz_tstep_h_hi, reg_rsz_tstep_h_lo}),
        .cfg_rsz_tstep_w    ({reg_rsz_tstep_w_hi, reg_rsz_tstep_w_lo}),
        // Weight SRAM Port B
        .wgt_rd_en      (wgt_b_en),
        .wgt_rd_addr    (wgt_b_addr),
        .wgt_rd_data    (wgt_b_rdata),
        // Activation SRAM Port B
        .act_rd_en      (act_b_rd_en),
        .act_rd_addr    (act_b_rd_addr),
        .act_rd_data    (act_rd_mux),
        .act_rd_ofm     (act_rd_ofm),
        .act_wr_en      (act_b_wr_en),
        .act_wr_addr    (act_b_wr_addr),
        .act_wr_data    (act_b_wr_data),
        .act_wr_mask    (act_b_wr_mask),
        .act_wr_wide    (act_b_wr_wide),
        // Param SRAM Port B
        .param_rd_en    (param_b_en),
        .param_rd_addr  (param_b_addr),
        .param_rd_data  (param_b_rdata),
        .mac_fire       (mac_fire),
        .mac_lanes      (mac_lanes),
        // PPU
        .ppu_acc_in     (ppu_acc_in),
        .ppu_in_valid   (ppu_in_valid),
        .ppu_bias       (ppu_bias),
        .ppu_mult_m     (ppu_mult_m),
        .ppu_shift_s    (ppu_shift_s),
        .ppu_zero_point (ppu_zero_point),
        .ppu_out_data   (ppu_out_data),
        .ppu_out_valid  (ppu_out_valid),
        .ppu_acc_w      (ppu_acc_w),
        .ppu_valid_w    (ppu_valid_w),
        .ppu_bias_w     (ppu_bias_w),
        .ppu_mult_w     (ppu_mult_w),
        .ppu_shift_w    (ppu_shift_w),
        .ppu_zp_w       (ppu_zp_w),
        .ppu_out_w      (ppu_out_w),
        .ppu_vout_w     (ppu_vout_w),
        // DB_EN
        .tile_done          (tile_done),
        .oc_group_done      (oc_group_done),
        .oc_group_out       (oc_group_idx),
        .wgt_k_start        (wgt_k_start),
        .wgt_reload_done    (wgt_reload_done),
        .cfg_wgt_per_oc     (reg_dma_wgt_per_oc),
        .cfg_wgt_layout     (reg_wgt_layout[0]),
        .cfg_group_major    (group_major_en),
        .cfg_ks_pp_en       (ks_pp_en),
        .db_prefetch_done   (db_prefetch_done),
        .cfg_single_tile_en (compute_single_tile_en),
        .cfg_external_tile_y(compute_external_tile_y),
        .cfg_external_tile_x(compute_external_tile_x),
        .cfg_external_out_y (compute_external_out_y),
        .cfg_external_out_x (compute_external_out_x),
        .cfg_external_tile_h_actual(compute_external_tile_h),
        .cfg_external_tile_w_actual(compute_external_tile_w),
        .cfg_external_origin_en(compute_external_origin_en),
        .cfg_external_origin_h(compute_external_origin_h),
        .cfg_external_origin_w(compute_external_origin_w),
        .cfg_external_tile_in_w(compute_external_tile_in_w),
        .cfg_halo_expand_en(compute_halo_expand_en),
        .tile_out_h_actual  (tile_out_h_actual),
        .tile_out_w_actual  (tile_out_w_actual),
        .dbg_state          (compute_state)
    );

    // ─── SRAM Port B: IFM read ∥ OFM write (and OFM RMW read) ───
    // Logical IFM = phys0 when !swap, phys1 when swap.
    // Compute always owns OFM Port B when it writes or RMW-reads; a concurrent
    // background store wide read yields for one cycle via sram_wide_wait.
    wire ifm_b_en = act_b_rd_en && !act_rd_ofm;
    assign compute_uses_ofm_b = (act_b_rd_en && act_rd_ofm) || act_b_wr_en;
    wire ofm_b_en_log = compute_uses_ofm_b || dma_sram_wide_en;
    wire [ACT_ADDR_W-1:0] ofm_b_addr_log
        = act_b_wr_en ? act_b_wr_addr
        : (act_b_rd_en && act_rd_ofm) ? act_b_rd_addr
        : dma_sram_wide_addr[ACT_ADDR_W-1:0];

    assign act_b_en        = act_role_swap ? ofm_b_en_log : ifm_b_en;
    assign act_phys0_b_we  = act_role_swap ? act_b_wr_en : 1'b0;
    assign act_b_addr      = act_role_swap ? ofm_b_addr_log : act_b_rd_addr;

    assign ofm_b_en        = act_role_swap ? ifm_b_en : ofm_b_en_log;
    assign ofm_phys1_b_we  = act_role_swap ? 1'b0 : act_b_wr_en;
    assign ofm_b_addr      = act_role_swap ? act_b_rd_addr : ofm_b_addr_log;

    wire [`SRAM_B_WIDTH-1:0] ifm_b_rdata = act_role_swap ? ofm_b_rdata : act_b_rdata;
    wire [`SRAM_B_WIDTH-1:0] ofm_b_rdata_log = act_role_swap ? act_b_rdata : ofm_b_rdata;
    assign act_rd_mux = act_rd_ofm ? ofm_b_rdata_log : ifm_b_rdata;
    assign dma_sram_rdata_wide = ofm_b_rdata_log;

`ifdef VCD_TRACE
// Minimal VCD: selected row-engine signals only
initial begin
    $dumpfile("/tmp/npu_nano.vcd");
    $dumpvars(0, npu_top.u_compute.act_wr_data);
    $dumpvars(0, npu_top.u_compute.ppu_acc_in);
    $dumpvars(0, npu_top.u_compute.ppu_out_data);
    $dumpvars(0, npu_top.u_compute.mac1d_fire);
    $dumpvars(0, npu_top.u_compute.sp_oh);
    $dumpvars(0, npu_top.u_compute.tile_x);
end
`endif

endmodule
