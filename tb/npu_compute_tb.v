// Testbench wrapper for npu_compute — instantiates compute, PPU, DW bank, and SRAMs
// Provides a self-contained datapath for functional testing.

`include "npu_defines.vh"

module npu_compute_tb #(
    parameter ARRAY_SIZE   = `ARRAY_SIZE,
    parameter ACT_DEPTH    = 32768,  // 128KB: model A L61 DW is 14*14*512
    parameter WGT_DEPTH    = 589824, // model E 3x3 512->512 is 2304KB
    parameter PARAM_DEPTH  = 8192
)(
    input  wire clk,
    input  wire rst_n,

    // Controller interface
    input  wire        start,
    output wire        done,
    output wire        tile_done,
    input  wire        db_prefetch_done,

    // Configuration
    input  wire        cfg_wgt_layout,  // 0=legacy OC-major, 1=K-major row
    input  wire [7:0]  cfg_op_type,
    input  wire [15:0] cfg_in_c,
    input  wire [15:0] cfg_out_h,
    input  wire [15:0] cfg_out_w,
    input  wire [15:0] cfg_out_c,
    input  wire [7:0]  cfg_kernel_h,
    input  wire [7:0]  cfg_kernel_w,
    input  wire [7:0]  cfg_stride_h,
    input  wire [7:0]  cfg_stride_w,
    input  wire [7:0]  cfg_pad_top,
    input  wire [7:0]  cfg_pad_left,
    input  wire [15:0] cfg_tile_h,
    input  wire [15:0] cfg_tile_w,
    input  wire [15:0] cfg_tile_num_h,
    input  wire [15:0] cfg_tile_num_w,
    input  wire [15:0] cfg_in_w,
    input  wire [15:0] cfg_in_h,
    input  wire signed [15:0] cfg_in_zp,
    input  wire [$clog2(ACT_DEPTH)-1:0] cfg_act_base,
    input  wire [$clog2(ACT_DEPTH)-1:0] cfg_out_base,

    // PPU configuration (directly from post_ctrl register)
    input  wire [1:0]  ppu_mode,
    input  wire        ppu_relu_en,
    input  wire        ppu_bias_en,
    input  wire        ppu_zp_en,
    input  wire        cfg_int16
);

    localparam DATA_W       = `DATA_WIDTH;
    localparam ACC_W        = `ACC_WIDTH;
    localparam ACT_ADDR_W   = $clog2(ACT_DEPTH);
    localparam WGT_ADDR_W   = $clog2(WGT_DEPTH);
    localparam PARAM_ADDR_W = $clog2(PARAM_DEPTH);

    // ─── SRAM Port B wires (compute engine side) ───
    wire                    wgt_rd_en;
    wire [WGT_ADDR_W-1:0]  wgt_rd_addr;
    wire [`SRAM_B_WIDTH-1:0] wgt_rd_data;

    wire                    act_rd_en;
    wire [ACT_ADDR_W-1:0]  act_rd_addr;
    wire                    act_rd_ofm;
    wire [`SRAM_B_WIDTH-1:0] ifm_rd_data, ofm_rd_data, act_rd_data;
    wire                    act_wr_en;
    wire [ACT_ADDR_W-1:0]  act_wr_addr;
    wire [31:0]             act_wr_data;
    wire [63:0]             act_wr_mask;
    wire [`SRAM_B_WIDTH-1:0] act_wr_wide;

    wire                    param_rd_en;
    wire [PARAM_ADDR_W-1:0] param_rd_addr;
    wire [`SRAM_B_WIDTH-1:0] param_rd_data;

    // ─── PPU wires ───
    wire signed [ACC_W-1:0]            ppu_acc_in;
    wire                                ppu_in_valid;
    wire signed [ACC_W-1:0]            ppu_bias;
    wire [14:0]                         ppu_mult_m;
    wire [5:0]                          ppu_shift_s;
    wire signed [15:0]                 ppu_zero_point;
    wire signed [DATA_W-1:0]           ppu_out_data;
    wire                                ppu_out_valid;
    wire [ACC_W*`PPU_LANES-1:0]        ppu_acc_w, ppu_bias_w;
    wire [`PPU_LANES-1:0]              ppu_valid_w, ppu_vout_w;
    wire [15*`PPU_LANES-1:0]           ppu_mult_w;
    wire [6*`PPU_LANES-1:0]            ppu_shift_w;
    wire [16*`PPU_LANES-1:0]           ppu_zp_w;
    wire [DATA_W*`PPU_LANES-1:0]       ppu_out_w;

    // ═══════════════════════════════════════════════════════════════════
    // SRAMs (Port A unused here — would be DMA in full system)
    // We pre-load via Port A from the testbench using initial blocks or force
    // For cocotb: use hierarchical access to write SRAM contents directly
    // ═══════════════════════════════════════════════════════════════════

    npu_sram_wide #(.DEPTH(WGT_DEPTH)) u_sram_wgt (
        .clk(clk),
        .a_en(1'b0), .a_we(1'b0), .a_addr({WGT_ADDR_W{1'b0}}),
        .a_wdata(32'd0), .a_rdata(),
        .b_en(wgt_rd_en), .b_we(1'b0), .b_addr(wgt_rd_addr),
        .b_wdata(32'd0),
        .b_wmask(64'd0),
        .b_wdata_wide({`SRAM_B_WIDTH{1'b0}}),
        .b_rdata(wgt_rd_data)
    );

    // IFM: compute reads activations. Tests poke u_sram_act.mem[] for inputs.
    npu_sram_wide #(.DEPTH(ACT_DEPTH)) u_sram_act (
        .clk(clk),
        .a_en(1'b0), .a_we(1'b0), .a_addr({ACT_ADDR_W{1'b0}}),
        .a_wdata(32'd0), .a_rdata(),
        .b_en(act_rd_en && !act_rd_ofm), .b_we(1'b0), .b_addr(act_rd_addr),
        .b_wdata(32'd0),
        .b_wmask(64'd0),
        .b_wdata_wide({`SRAM_B_WIDTH{1'b0}}),
        .b_rdata(ifm_rd_data)
    );

    // OFM: compute writes results (+ RMW reads). Tests read u_sram_ofm.mem[].
    npu_sram_wide #(.DEPTH(ACT_DEPTH)) u_sram_ofm (
        .clk(clk),
        .a_en(1'b0), .a_we(1'b0), .a_addr({ACT_ADDR_W{1'b0}}),
        .a_wdata(32'd0), .a_rdata(),
        .b_en((act_rd_en && act_rd_ofm) | act_wr_en),
        .b_we(act_wr_en),
        .b_addr(act_wr_en ? act_wr_addr : act_rd_addr),
        .b_wdata(act_wr_data),
        .b_wmask(act_wr_mask),
        .b_wdata_wide(act_wr_wide),
        .b_rdata(ofm_rd_data)
    );

    assign act_rd_data = act_rd_ofm ? ofm_rd_data : ifm_rd_data;

    npu_sram #(.DATA_W(32), .DEPTH(PARAM_DEPTH), .PORT_B_W(`SRAM_B_WIDTH)) u_sram_param (
        .clk(clk),
        .a_en(1'b0), .a_we(1'b0), .a_addr({PARAM_ADDR_W{1'b0}}),
        .a_wdata(32'd0), .a_rdata(),
        .b_en(param_rd_en), .b_we(1'b0), .b_addr(param_rd_addr),
        .b_wdata(32'd0), .b_rdata(param_rd_data)
    );

    // ═══════════════════════════════════════════════════════════════════
    // Compute Micro-Sequencer (with TB-computed offline geometry wires)
    // ═══════════════════════════════════════════════════════════════════
    wire [31:0] tb_eb     = cfg_int16 ? 32'd2 : 32'd1;
    wire [15:0] tb_kh_eff = {8'd0, cfg_kernel_h};
    wire [15:0] tb_kw_eff = {8'd0, cfg_kernel_w};
    wire [15:0] tb_ntap   = tb_kh_eff * tb_kw_eff;
    wire [15:0] tb_pl_w   = ({8'd0, cfg_pad_left} * cfg_in_c * tb_eb[15:0]) >> 2;
    wire [31:0] tb_k_depth = {16'd0, tb_ntap} * {16'd0, cfg_in_c};
    wire [31:0] tb_in_tot_w = ({16'd0, cfg_in_h} * {16'd0, cfg_in_w} * {16'd0, cfg_in_c} * tb_eb) >> 2;
    wire [15:0] tb_eff_th = (cfg_tile_h != 16'd0) ? cfg_tile_h : cfg_out_h;
    wire [15:0] tb_eff_tw = (cfg_tile_h != 16'd0) ? cfg_tile_w : cfg_out_w;
    wire [15:0] tb_nh     = (cfg_tile_h != 16'd0 && cfg_tile_num_h != 16'd0) ? cfg_tile_num_h : 16'd1;
    wire [15:0] tb_nw     = (cfg_tile_h != 16'd0 && cfg_tile_num_w != 16'd0) ? cfg_tile_num_w : 16'd1;
    wire [15:0] tb_raw_lth = (cfg_tile_h != 16'd0) ? (cfg_out_h - (tb_nh - 16'd1) * cfg_tile_h) : cfg_out_h;
    wire [15:0] tb_raw_ltw = (cfg_tile_h != 16'd0) ? (cfg_out_w - (tb_nw - 16'd1) * cfg_tile_w) : cfg_out_w;
    wire [15:0] tb_last_th = (tb_raw_lth == 16'd0 || tb_raw_lth > tb_eff_th) ? tb_eff_th : tb_raw_lth;
    wire [15:0] tb_last_tw = (tb_raw_ltw == 16'd0 || tb_raw_ltw > tb_eff_tw) ? tb_eff_tw : tb_raw_ltw;
    wire [31:0] tb_vol_ch  = (cfg_op_type == 8'd4 || cfg_op_type == 8'd8) ? {16'd0, cfg_out_c}
                           : (cfg_op_type == 8'd7) ? {16'd0, cfg_in_c} : 32'd1;
    wire [15:0] tb_tih = (cfg_tile_h == 16'd0) ? cfg_in_h
                       : (cfg_op_type == 8'd4 || cfg_op_type == 8'd7) ? cfg_tile_h
                       : ((cfg_tile_h - 16'd1) * {8'd0, cfg_stride_h} + tb_kh_eff);
    wire [15:0] tb_tiw = (cfg_tile_h == 16'd0) ? cfg_in_w
                       : (cfg_op_type == 8'd4 || cfg_op_type == 8'd7) ? cfg_tile_w
                       : ((cfg_tile_w - 16'd1) * {8'd0, cfg_stride_w} + tb_kw_eff);

    npu_compute #(
        .ARRAY_SIZE   (ARRAY_SIZE),
        .ACT_ADDR_W   (ACT_ADDR_W),
        .WGT_ADDR_W   (WGT_ADDR_W),
        .PARAM_ADDR_W (PARAM_ADDR_W),
        .DATA_W       (DATA_W),
        .ACC_W        (ACC_W)
    ) u_compute (
        .clk(clk), .rst_n(rst_n),
        .start(start), .done(done), .tile_done(tile_done),
        .oc_group_done(), .oc_group_out(),
        .wgt_reload_done(1'b1), .cfg_wgt_per_oc(32'd0),
        .cfg_wgt_layout(cfg_wgt_layout),
        .cfg_group_major(1'b0),
        .cfg_ks_pp_en(1'b0),
        .db_prefetch_done(db_prefetch_done),
        .cfg_single_tile_en(1'b0),
        .cfg_external_tile_y(16'd0), .cfg_external_tile_x(16'd0),
        .cfg_external_out_y(16'd0), .cfg_external_out_x(16'd0),
        .cfg_external_tile_h_actual(16'd0),
        .cfg_external_tile_w_actual(16'd0),
        .cfg_external_origin_en(1'b0),
        .cfg_external_origin_h(17'sd0), .cfg_external_origin_w(17'sd0),
        .cfg_external_tile_in_w(16'd0), .cfg_halo_expand_en(1'b0),
        .tile_out_h_actual(), .tile_out_w_actual(),
        .cfg_op_type(cfg_op_type),
        .cfg_int16(cfg_int16),
        .cfg_in_c(cfg_in_c), .cfg_out_h(cfg_out_h), .cfg_out_w(cfg_out_w),
        .cfg_out_c(cfg_out_c), .cfg_kernel_h(cfg_kernel_h), .cfg_kernel_w(cfg_kernel_w),
        .cfg_dilation_h(8'd1), .cfg_dilation_w(8'd1),
        .cfg_stride_h(cfg_stride_h), .cfg_stride_w(cfg_stride_w),
        .cfg_pad_top(cfg_pad_top), .cfg_pad_left(cfg_pad_left),
        .cfg_tile_h(cfg_tile_h), .cfg_tile_w(cfg_tile_w),
        .cfg_tile_num_h(cfg_tile_num_h), .cfg_tile_num_w(cfg_tile_num_w),
        .cfg_in_w(cfg_in_w), .cfg_in_h(cfg_in_h), .cfg_in_zp(cfg_in_zp),
        .cfg_act_base(cfg_act_base), .cfg_out_base(cfg_out_base),
        .cfg_ofm_base(cfg_act_base + cfg_out_base),
        .cfg_wgt_base({WGT_ADDR_W{1'b0}}),
        .cfg_wgt_depth(32'd0),
        .cfg_param_base({PARAM_ADDR_W{1'b0}}),
        .cfg_pool_cfg(32'd0), .cfg_resize_cfg(32'd0),
        .cfg_concat_cfg(32'd0),
        .cfg_2d_load(1'b0),
        .cfg_tile_in_hw({tb_tih, tb_tiw}),
        .cfg_kernel_eff({tb_kw_eff, tb_kh_eff}),
        .cfg_kernel_vol({tb_pl_w, tb_ntap}),
        .cfg_k_depth(tb_k_depth),
        .cfg_in_total_words(tb_in_tot_w),
        .cfg_tile_tail_hw({tb_last_tw, tb_last_th}),
        .cfg_tile_vol_00({16'd0, tb_eff_th} * {16'd0, tb_eff_tw} * tb_vol_ch),
        .cfg_tile_vol_01({16'd0, tb_eff_th} * {16'd0, tb_last_tw} * tb_vol_ch),
        .cfg_tile_vol_10({16'd0, tb_last_th} * {16'd0, tb_eff_tw} * tb_vol_ch),
        .cfg_tile_vol_11({16'd0, tb_last_th} * {16'd0, tb_last_tw} * tb_vol_ch),
        .cfg_pool_recip(32'd0),
        .cfg_rsz_scale_h(64'd0), .cfg_rsz_scale_w(64'd0),
        .cfg_rsz_tstep_h(64'd0), .cfg_rsz_tstep_w(64'd0),
        // SRAM
        .wgt_rd_en(wgt_rd_en), .wgt_rd_addr(wgt_rd_addr), .wgt_rd_data(wgt_rd_data),
        .act_rd_en(act_rd_en), .act_rd_addr(act_rd_addr), .act_rd_data(act_rd_data),
        .act_rd_ofm(act_rd_ofm),
        .act_wr_en(act_wr_en), .act_wr_addr(act_wr_addr), .act_wr_data(act_wr_data),
        .act_wr_mask(act_wr_mask), .act_wr_wide(act_wr_wide),
        .param_rd_en(param_rd_en), .param_rd_addr(param_rd_addr), .param_rd_data(param_rd_data),
        .mac_fire(), .mac_lanes(),
        // PPU
        .ppu_acc_in(ppu_acc_in), .ppu_in_valid(ppu_in_valid),
        .ppu_bias(ppu_bias), .ppu_mult_m(ppu_mult_m),
        .ppu_shift_s(ppu_shift_s), .ppu_zero_point(ppu_zero_point),
        .ppu_out_data(ppu_out_data), .ppu_out_valid(ppu_out_valid),
        .ppu_acc_w(ppu_acc_w), .ppu_valid_w(ppu_valid_w),
        .ppu_bias_w(ppu_bias_w), .ppu_mult_w(ppu_mult_w),
        .ppu_shift_w(ppu_shift_w), .ppu_zp_w(ppu_zp_w),
        .ppu_out_w(ppu_out_w), .ppu_vout_w(ppu_vout_w)
    );

    // ═══════════════════════════════════════════════════════════════════
    // PPU
    // ═══════════════════════════════════════════════════════════════════

    npu_ppu_bank #(
        .N(`PPU_LANES), .ACC_W(ACC_W), .DATA_W(DATA_W),
        .BIAS_W(`BIAS_WIDTH), .MULT_W(`PARAM_M_BITS),
        .SHIFT_W(`PARAM_S_BITS), .ZP_W(`PARAM_ZP_BITS)
    ) u_ppu_bank (
        .clk(clk), .rst_n(rst_n),
        .mode(ppu_mode),
        .relu_en(ppu_relu_en),
        .relu6_en(1'b0),
        .bias_en(ppu_bias_en),
        .zp_en(ppu_zp_en),
        .int16_mode(cfg_int16),
        .clamp_max(16'sd127),
        .acc_wide(ppu_acc_w), .valid_wide(ppu_valid_w),
        .bias_wide(ppu_bias_w), .mult_wide(ppu_mult_w),
        .shift_wide(ppu_shift_w), .zp_wide(ppu_zp_w),
        .acc_s(ppu_acc_in), .valid_s(ppu_in_valid),
        .bias_s(ppu_bias), .mult_s(ppu_mult_m),
        .shift_s(ppu_shift_s), .zp_s(ppu_zero_point),
        .out_wide(ppu_out_w), .vout_wide(ppu_vout_w),
        .out_s(ppu_out_data), .vout_s(ppu_out_valid)
    );

endmodule
