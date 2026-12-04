// Open-NPU RTL — Wishbone-B4 Burst to AXI4 INCR Burst Master Bridge
// SPDX-License-Identifier: Apache-2.0
//
// Lightweight, fully registered AXI4 Master adapter for NPU DMA:
//   - Supports parameterized DATA_W in {32, 64, 128} bits
//   - Multi-beat AXI4 INCR reads (up to 16 beats, 4KB-boundary safe) using
//     wb_burst_beats_i exported by npu_dma
//   - Multi-beat AXI4 INCR writes collected into a 16-beat synchronous buffer
//     so AWLEN is always exact and WDATA streams without bubbles
//   - Strictly registered AXI4 VALID outputs (zero combinational ready->valid paths)

`include "npu_defines.vh"

module npu_wb_to_axi4 #(
    parameter ADDR_W = 32,
    parameter DATA_W = `DMA_BUS_WIDTH
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // ─── Internal Wishbone-B4 Burst Slave (from NPU DMA arbiter) ───
    input  wire                  wb_cyc_i,
    input  wire                  wb_stb_i,
    input  wire                  wb_we_i,
    input  wire [ADDR_W-1:0]     wb_adr_i,
    input  wire [DATA_W-1:0]     wb_dat_i,
    input  wire [(DATA_W/8)-1:0] wb_sel_i,
    input  wire [2:0]            wb_cti_i,
    input  wire [4:0]            wb_burst_beats_i,
    input  wire                  wb_la_mode_i,
    input  wire                  wb_la_valid_i,
    input  wire [ADDR_W-1:0]     wb_la_adr_i,
    input  wire [4:0]            wb_la_beats_i,
    output wire                  wb_la_ready_o,
    output wire                  wb_ack_o,
    output wire [DATA_W-1:0]     wb_dat_o,

    // ─── External AXI4 Master Interface ───
    output reg  [ADDR_W-1:0]     m_axi_awaddr,
    output reg  [7:0]            m_axi_awlen,
    output wire [2:0]            m_axi_awsize,
    output wire [1:0]            m_axi_awburst,
    output reg                   m_axi_awvalid,
    input  wire                  m_axi_awready,

    output reg  [DATA_W-1:0]     m_axi_wdata,
    output reg  [(DATA_W/8)-1:0] m_axi_wstrb,
    output reg                   m_axi_wlast,
    output reg                   m_axi_wvalid,
    input  wire                  m_axi_wready,

    input  wire [1:0]            m_axi_bresp,
    input  wire                  m_axi_bvalid,
    output reg                   m_axi_bready,

    output reg  [ADDR_W-1:0]     m_axi_araddr,
    output reg  [7:0]            m_axi_arlen,
    output wire [2:0]            m_axi_arsize,
    output wire [1:0]            m_axi_arburst,
    output reg                   m_axi_arvalid,
    input  wire                  m_axi_arready,

    input  wire [DATA_W-1:0]     m_axi_rdata,
    input  wire [1:0]            m_axi_rresp,
    input  wire                  m_axi_rlast,
    input  wire                  m_axi_rvalid,
    output wire                  m_axi_rready
);

    localparam SEL_W     = DATA_W / 8;
    localparam BUS_BYTES = DATA_W / 8;
    localparam [2:0] AXSIZE_VAL = (DATA_W == 128) ? 3'd4 :
                                  (DATA_W == 64)  ? 3'd3 : 3'd2;

    wire _unused_ok = &{1'b0, m_axi_bresp, m_axi_rresp};

    assign m_axi_awsize  = AXSIZE_VAL;
    assign m_axi_awburst = 2'b01; // INCR
    assign m_axi_arsize  = AXSIZE_VAL;
    assign m_axi_arburst = 2'b01; // INCR

    // ─── 4-Outstanding Pipelined Read Engine (Decoupled AR Issue + R Stream) ───
    reg [ADDR_W-1:0] ar_q_addr [0:3];
    reg [7:0]        ar_q_len  [0:3];
    reg [1:0]        ar_q_wr;
    reg [1:0]        ar_q_rd;
    reg [2:0]        ar_q_cnt;

    reg [4:0]        os_rem_q  [0:3];
    reg [1:0]        os_wr;
    reg [1:0]        os_rd;
    reg [2:0]        os_cnt;
    reg [4:0]        rd_cur_rem;
    reg              rd_draining;

    wire [4:0] req_rd_beats = (wb_burst_beats_i == 5'd0) ? 5'd1 : wb_burst_beats_i;
    wire [4:0] req_la_beats = (wb_la_beats_i    == 5'd0) ? 5'd1 : wb_la_beats_i;

    assign wb_la_ready_o = wb_la_mode_i && !rd_draining && wb_cyc_i && !wb_we_i && (os_cnt < 3'd4);

    wire single_rd_push  = (!wb_la_mode_i) && !rd_draining && wb_cyc_i && wb_stb_i && !wb_we_i && (os_cnt == 3'd0);
    wire la_rd_push      = wb_la_valid_i && wb_la_ready_o;
    wire q_push          = la_rd_push || single_rd_push;
    wire [ADDR_W-1:0] push_addr  = wb_la_mode_i ? wb_la_adr_i : wb_adr_i;
    wire [4:0]        push_beats = wb_la_mode_i ? req_la_beats : req_rd_beats;
    wire [7:0]        push_arlen = {3'd0, push_beats - 5'd1};

    wire has_launched = (os_cnt > ar_q_cnt);
    assign m_axi_rready = has_launched && (rd_draining || (wb_cyc_i && wb_stb_i && !wb_we_i));
    wire   wb_ack_rd    = (!rd_draining) && has_launched && m_axi_rvalid
                        && wb_cyc_i && wb_stb_i && !wb_we_i;
    assign wb_dat_o     = m_axi_rdata;

    wire       r_fire       = m_axi_rvalid && m_axi_rready;
    wire [4:0] cur_r_rem    = (rd_cur_rem == 5'd0) ? os_rem_q[os_rd] : rd_cur_rem;
    wire       r_burst_done = r_fire && (m_axi_rlast || (cur_r_rem <= 5'd1));
    wire       ar_slot_free = (!m_axi_arvalid) || m_axi_arready;
    wire       abort_drop   = (!wb_cyc_i) && (os_cnt != 3'd0) && (!rd_draining);

    integer qi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ar_q_wr       <= 2'd0;
            ar_q_rd       <= 2'd0;
            ar_q_cnt      <= 3'd0;
            os_wr         <= 2'd0;
            os_rd         <= 2'd0;
            os_cnt        <= 3'd0;
            rd_cur_rem    <= 5'd0;
            rd_draining   <= 1'b0;
            m_axi_araddr  <= {ADDR_W{1'b0}};
            m_axi_arlen   <= 8'd0;
            m_axi_arvalid <= 1'b0;
            for (qi = 0; qi < 4; qi = qi + 1) begin
                ar_q_addr[qi] <= {ADDR_W{1'b0}};
                ar_q_len[qi]  <= 8'd0;
                os_rem_q[qi]  <= 5'd1;
            end
        end else if (abort_drop) begin
            // Drop unlaunched bursts in ar_q; silently drain already-launched AR bursts
            ar_q_rd     <= ar_q_wr;
            ar_q_cnt    <= 3'd0;
            os_wr       <= os_wr - ar_q_cnt[1:0];
            if (m_axi_arvalid && m_axi_arready)
                m_axi_arvalid <= 1'b0;
            if (r_fire) begin
                if (r_burst_done) begin
                    rd_cur_rem <= 5'd0;
                    os_rd      <= os_rd + 2'd1;
                end else begin
                    rd_cur_rem <= cur_r_rem - 5'd1;
                end
            end
            os_cnt      <= os_cnt - ar_q_cnt - (r_burst_done ? 3'd1 : 3'd0);
            rd_draining <= ((os_cnt - ar_q_cnt - (r_burst_done ? 3'd1 : 3'd0)) != 3'd0);
        end else begin
            // 1. AR queue + registered m_axi_ar* driver
            if (ar_q_cnt != 3'd0) begin
                if (ar_slot_free) begin
                    m_axi_arvalid <= 1'b1;
                    m_axi_araddr  <= ar_q_addr[ar_q_rd];
                    m_axi_arlen   <= ar_q_len[ar_q_rd];
                    ar_q_rd       <= ar_q_rd + 2'd1;
                    if (q_push) begin
                        ar_q_addr[ar_q_wr] <= push_addr;
                        ar_q_len[ar_q_wr]  <= push_arlen;
                        ar_q_wr            <= ar_q_wr + 2'd1;
                    end else begin
                        ar_q_cnt <= ar_q_cnt - 3'd1;
                    end
                end else if (q_push) begin
                    ar_q_addr[ar_q_wr] <= push_addr;
                    ar_q_len[ar_q_wr]  <= push_arlen;
                    ar_q_wr            <= ar_q_wr + 2'd1;
                    ar_q_cnt           <= ar_q_cnt + 3'd1;
                end
            end else begin
                // ar_q_cnt == 0: 0-cycle bypass straight onto m_axi_ar* when slot free
                if (q_push) begin
                    if (ar_slot_free) begin
                        m_axi_arvalid <= 1'b1;
                        m_axi_araddr  <= push_addr;
                        m_axi_arlen   <= push_arlen;
                    end else begin
                        ar_q_addr[ar_q_wr] <= push_addr;
                        ar_q_len[ar_q_wr]  <= push_arlen;
                        ar_q_wr            <= ar_q_wr + 2'd1;
                        ar_q_cnt           <= 3'd1;
                    end
                end else if (m_axi_arvalid && m_axi_arready) begin
                    m_axi_arvalid <= 1'b0;
                end
            end

            // 2. Outstanding burst tracking & R-channel retirement
            if (q_push) begin
                os_rem_q[os_wr] <= push_beats;
                os_wr           <= os_wr + 2'd1;
            end

            if (r_fire) begin
                if (r_burst_done) begin
                    rd_cur_rem <= 5'd0;
                    os_rd      <= os_rd + 2'd1;
                end else begin
                    rd_cur_rem <= cur_r_rem - 5'd1;
                end
            end

            case ({q_push, r_burst_done})
                2'b10: os_cnt <= os_cnt + 3'd1;
                2'b01: begin
                    os_cnt <= os_cnt - 3'd1;
                    if (os_cnt <= 3'd1)
                        rd_draining <= 1'b0;
                end
                default: ;
            endcase
        end
    end

    // ─── Write FSM + 16-beat synchronous burst buffer ───
    // Non-terminal beats of a burst are accepted into wbuf at 1 beat/cycle.
    // The terminal beat (CTI=111, 16th beat, or 4KB boundary) withholds wb_ack_o
    // until AXI4 BVALID/BREADY completes, guaranteeing strict write-completion
    // ordering before NPU DMA asserts done_pulse / IRQ!
    localparam WR_COLLECT = 2'd0;
    localparam WR_PREP    = 2'd1;
    localparam WR_SEND    = 2'd2;
    localparam WR_RESP    = 2'd3;

    reg [1:0]        wr_state;
    reg [3:0]        wr_cnt;
    reg [3:0]        wr_total;
    reg [3:0]        wr_send_idx;
    reg [ADDR_W-1:0] wr_base_addr;
    reg [DATA_W-1:0] wbuf_dat  [0:15];
    reg [SEL_W-1:0]  wbuf_strb [0:15];

    wire wr_req_valid   = wb_cyc_i && wb_stb_i && wb_we_i;
    wire wr_4k_end      = ((wb_adr_i[11:0] + BUS_BYTES[11:0]) == 12'h000);
    wire wr_end_collect = (wb_cti_i == 3'b111) || (wr_cnt == 4'd15) || wr_4k_end;

    wire wb_ack_wr = ((wr_state == WR_COLLECT) && wr_req_valid && !wr_end_collect)
                  || ((wr_state == WR_RESP) && m_axi_bvalid && m_axi_bready);

    wire aw_done_now = (!m_axi_awvalid) || m_axi_awready;
    wire w_done_now  = (!m_axi_wvalid)  || (m_axi_wready && (wr_send_idx == wr_total));

    assign wb_ack_o = wb_we_i ? wb_ack_wr : wb_ack_rd;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state      <= WR_COLLECT;
            wr_cnt        <= 4'd0;
            wr_total      <= 4'd0;
            wr_send_idx   <= 4'd0;
            wr_base_addr  <= {ADDR_W{1'b0}};
            m_axi_awaddr  <= {ADDR_W{1'b0}};
            m_axi_awlen   <= 8'd0;
            m_axi_awvalid <= 1'b0;
            m_axi_wdata   <= {DATA_W{1'b0}};
            m_axi_wstrb   <= {SEL_W{1'b0}};
            m_axi_wlast   <= 1'b0;
            m_axi_wvalid  <= 1'b0;
            m_axi_bready  <= 1'b0;
        end else begin
            case (wr_state)
                WR_COLLECT: begin
                    if (wr_req_valid) begin
                        wbuf_dat[wr_cnt]  <= wb_dat_i;
                        wbuf_strb[wr_cnt] <= wb_sel_i;
                        if (wr_cnt == 4'd0)
                            wr_base_addr <= wb_adr_i;
                        if (wr_end_collect) begin
                            m_axi_awaddr  <= (wr_cnt == 4'd0) ? wb_adr_i : wr_base_addr;
                            m_axi_awlen   <= {4'd0, wr_cnt};
                            m_axi_awvalid <= 1'b1;
                            wr_total      <= wr_cnt;
                            wr_send_idx   <= 4'd0;
                            wr_state      <= WR_PREP;
                        end else begin
                            wr_cnt <= wr_cnt + 4'd1;
                        end
                    end
                end

                WR_PREP: begin
                    if (m_axi_awvalid && m_axi_awready)
                        m_axi_awvalid <= 1'b0;
                    m_axi_wvalid <= 1'b1;
                    m_axi_wdata  <= wbuf_dat[0];
                    m_axi_wstrb  <= wbuf_strb[0];
                    m_axi_wlast  <= (wr_total == 4'd0);
                    wr_send_idx  <= 4'd0;
                    wr_state     <= WR_SEND;
                end

                WR_SEND: begin
                    if (m_axi_awvalid && m_axi_awready)
                        m_axi_awvalid <= 1'b0;
                    if (m_axi_wvalid && m_axi_wready) begin
                        if (wr_send_idx == wr_total) begin
                            m_axi_wvalid <= 1'b0;
                            m_axi_wlast  <= 1'b0;
                        end else begin
                            wr_send_idx <= wr_send_idx + 4'd1;
                            m_axi_wdata <= wbuf_dat[wr_send_idx + 4'd1];
                            m_axi_wstrb <= wbuf_strb[wr_send_idx + 4'd1];
                            m_axi_wlast <= ((wr_send_idx + 4'd1) == wr_total);
                        end
                    end
                    if (aw_done_now && w_done_now) begin
                        m_axi_bready <= 1'b1;
                        wr_state     <= WR_RESP;
                    end
                end

                WR_RESP: begin
                    if (m_axi_bvalid && m_axi_bready) begin
                        m_axi_bready <= 1'b0;
                        wr_cnt       <= 4'd0;
                        wr_state     <= WR_COLLECT;
                    end
                end

                default: wr_state <= WR_COLLECT;
            endcase
        end
    end

endmodule
