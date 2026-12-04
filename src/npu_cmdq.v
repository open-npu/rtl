// ============================================================================
// Module:      npu_cmdq
// Description: Hardware Autonomous Command Queue / Descriptor Stream Engine
//              Fetches variable-length differential CSR packets from external
//              memory (32/64/128-bit Wishbone-B4 or AXI4 via top arbiter) into
//              a compact 16-word burst FIFO and programs npu_csr at 1 CSR/cyc,
//              executing an entire multi-layer neural network end-to-end with
//              zero CPU intervention.
//
// Packet Format (32-bit little-endian words, 4-byte aligned):
//   Word 0 (hdr): 0xFFFF_FFFF = End-of-stream sentinel
//                 Otherwise:
//                   [15:0]  = n_pairs (number of (addr, val) pairs following)
//                   [16]    = FLG_SOFT_RST       (pulse CTRL_SOFT_RST first)
//                   [17]    = FLG_DYNAMIC_PBC    (hardware tracks param bank)
//                   [18]    = FLG_HAS_NEXT_PARAM (sample hw_next_param_ready)
//                   [19]    = FLG_SUPER_CLEANUP  (write REG_SUPER_CTRL=0 after)
//                   [20]    = FLG_LOGICAL_END    (yield point when step_en=1)
//                   [21]    = FLG_EXPLICIT_YIELD (unconditional yield after run)
//   Words 1..2*n_pairs: (addr_word, data_word) pairs; addr_word[11:0] = CSR off
//
// Standard:    Verilog-2001
// SPDX-License-Identifier: Apache-2.0
// ============================================================================

module npu_cmdq #(
    parameter ADDR_W = 32,
    parameter DATA_W = 32
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // --- Control & Configuration from CSR ---
    input  wire                  cmdq_start,       // 1-cycle start pulse
    input  wire                  cmdq_step_en,     // Pause after FLG_LOGICAL_END
    input  wire                  cmdq_state_rst,   // Reset tracked param bank state
    input  wire [ADDR_W-1:0]     cmdq_addr_in,     // Stream start byte address
    output reg                   cmdq_addr_upd_en, // Update REG_CMDQ_ADDR on yield/end
    output reg  [ADDR_W-1:0]     cmdq_addr_upd,

    // --- Global NPU status / cancel signals ---
    input  wire                  ctrl_start,
    input  wire                  ctrl_abort,
    input  wire                  ctrl_soft_rst,
    input  wire                  hw_busy,
    input  wire                  hw_done,
    input  wire                  hw_error,
    input  wire                  hw_next_param_ready,
    input  wire                  dma_bus_busy,     // rd_dma_busy || wr_dma_busy

    // --- Status & IRQ pulses to CSR ---
    output reg                   cmdq_busy,
    output reg                   cmdq_done,
    output reg                   cmdq_error,
    output reg                   cmdq_done_pulse,
    output reg  [15:0]           cmdq_steps_done,

    // --- Fast 1-cycle/word internal CSR write port ---
    output reg                   csr_we,
    output reg  [11:0]           csr_addr,
    output reg  [31:0]           csr_wdata,

    // --- External Memory Read Master (Wishbone B4 Burst) ---
    output reg                   wb_cyc_o,
    output reg                   wb_stb_o,
    output wire                  wb_we_o,
    output reg  [ADDR_W-1:0]     wb_adr_o,
    output wire [DATA_W-1:0]     wb_dat_o,
    output wire [(DATA_W/8)-1:0] wb_sel_o,
    output wire [2:0]            wb_cti_o,
    output reg  [4:0]            wb_burst_beats_o,
    input  wire                  wb_ack_i,
    input  wire [DATA_W-1:0]     wb_dat_i
);

    localparam integer BUS_BYTES = DATA_W / 8;
    localparam integer BUS_WORDS = DATA_W / 32;
    localparam integer FIFO_DEPTH = 16;

    assign wb_we_o  = 1'b0;
    assign wb_dat_o = {DATA_W{1'b0}};
    assign wb_sel_o = {(DATA_W/8){1'b1}};

    // Execution FSM states
    localparam [3:0] CQ_IDLE        = 4'd0,
                     CQ_HDR         = 4'd1,
                     CQ_WAIT_SRST   = 4'd2,
                     CQ_PBC         = 4'd3,
                     CQ_PAIR        = 4'd4,
                     CQ_FIRE        = 4'd5,
                     CQ_WAIT_LAUNCH = 4'd6,
                     CQ_WAIT_DONE   = 4'd7,
                     CQ_DRAIN_YIELD = 4'd8,
                     CQ_DRAIN_ERR   = 4'd9;

    reg [3:0]  state;
    reg [15:0] rem_pairs;
    reg [15:0] cur_flags;
    reg [1:0]  srst_cnt;
    reg        soft_rst_hold;

    wire _unused_cmdq = &{1'b0, cmdq_addr_in[1:0], cur_flags[15:6], cur_flags[0]};

    // Persistent hardware-tracked parameter bank state (matches firmware pre-bake)
    reg        param_bank;
    reg        param_preloaded;
    reg [31:0] cur_pbc;

    // 16-word circular command FIFO
    reg [31:0] fifo_mem [0:FIFO_DEPTH-1];
    reg [3:0]  fifo_wptr;
    reg [3:0]  fifo_rptr;
    reg [4:0]  fifo_cnt;

    // Burst fetch state
    reg [ADDR_W-1:0] fetch_ptr;      // Next byte address to fetch from memory
    reg [ADDR_W-1:0] cons_ptr;       // Byte address of next word to pop from FIFO
    reg [4:0]        beats_rem;
    reg [2:0]        first_lane;     // Initial word lane offset on unaligned start
    reg [16:0]       fetch_body_rem; // Remaining payload words in current packet
    reg              eof_seen;

    wire ext_cancel = ctrl_abort || (ctrl_soft_rst && !soft_rst_hold);

    // Next FIFO pop helpers
    wire [3:0]  rptr_p1   = fifo_rptr + 4'd1;
    wire [31:0] fifo_w0   = fifo_mem[fifo_rptr];
    wire [31:0] fifo_w1   = fifo_mem[rptr_p1];

    // Calculate safe burst length (up to 4 beats @ 128b / 8 beats @ 64b / 8 beats @ 32b,
    // never overflowing the 16-word FIFO and never crossing a 4KB AXI4 boundary).
    wire [4:0]  free_words     = 5'd16 - fifo_cnt;
    wire [4:0]  max_beats_fifo = (BUS_WORDS == 4) ? {2'd0, free_words[4:2]} :
                                 (BUS_WORDS == 2) ? {1'd0, free_words[4:1]} :
                                                    free_words;
    wire [4:0]  cap_beats_cfg  = (BUS_WORDS == 4) ? 5'd4 : 5'd8;
    wire [4:0]  cand_beats_0   = (max_beats_fifo > cap_beats_cfg) ? cap_beats_cfg : max_beats_fifo;
    wire [11:0] fetch_off_al   = (BUS_BYTES == 16) ? {fetch_ptr[11:4], 4'd0} :
                                 (BUS_BYTES == 8)  ? {fetch_ptr[11:3], 3'd0} :
                                                     {fetch_ptr[11:2], 2'd0};
    wire [12:0] bytes_to_4k    = 13'h1000 - {1'b0, fetch_off_al};
    wire [12:0] beats_to_4k    = (BUS_BYTES == 16) ? (bytes_to_4k >> 4) :
                                 (BUS_BYTES == 8)  ? (bytes_to_4k >> 3) :
                                                     (bytes_to_4k >> 2);
    wire [4:0]  safe_beats     = ({8'd0, cand_beats_0} > beats_to_4k)
                               ? beats_to_4k[4:0] : cand_beats_0;

    wire hdr_halt_fetch  = (state == CQ_HDR) && (fifo_cnt >= 5'd1)
                        && ((fifo_w0 == 32'hFFFF_FFFF) || fifo_w0[16]);
    wire wait_done_exit  = (state == CQ_WAIT_DONE)
                        && (hw_error || (hw_done && (cur_flags[5] || (cmdq_step_en && cur_flags[4]))));

    // Background prefetch allowed when between layers (!hw_busy) OR while compute
    // is running with both data DMAs idle (!dma_bus_busy), and FIFO has >= half room.
    wire can_start_fetch = cmdq_busy && !wb_cyc_o && !eof_seen && !soft_rst_hold
                        && !wait_done_exit && !hdr_halt_fetch
                        && (state != CQ_WAIT_SRST) && (state != CQ_DRAIN_YIELD)
                        && (state != CQ_DRAIN_ERR)
                        && (!hw_busy || !dma_bus_busy)
                        && (fifo_cnt <= 5'd8)
                        && (safe_beats != 5'd0);

    assign wb_cti_o = (wb_cyc_o && wb_stb_o)
                    ? ((beats_rem <= 5'd1) ? 3'b111 : 3'b010)
                    : 3'b000;

    // Dynamic PARAM_BANK_CTRL value for FLG_DYNAMIC_PBC (flags[1])
    wire [31:0] want_pbc = cur_flags[1]
                         ? {29'd0, ~param_bank, param_preloaded, param_bank}
                         : 32'd0;

    // Extract words arriving on wb_dat_i
    wire [31:0] beat_word [0:3];
    assign beat_word[0] = wb_dat_i[31:0];
    assign beat_word[1] = (DATA_W >= 64)  ? wb_dat_i[(DATA_W >= 64  ? 63  : 31) : (DATA_W >= 64  ? 32 : 0)] : 32'd0;
    assign beat_word[2] = (DATA_W >= 128) ? wb_dat_i[(DATA_W >= 128 ? 95  : 31) : (DATA_W >= 128 ? 64 : 0)] : 32'd0;
    assign beat_word[3] = (DATA_W >= 128) ? wb_dat_i[(DATA_W >= 128 ? 127 : 31) : (DATA_W >= 128 ? 96 : 0)] : 32'd0;

    wire [2:0] push_nwords = (BUS_WORDS[2:0] - first_lane);
    wire       hdr_pop_ok  = (fifo_cnt >= 5'd1)
                          && !(((fifo_w0 == 32'hFFFF_FFFF) || fifo_w0[16]) && wb_cyc_o);

    integer fi;
    reg [2:0]  pop_nwords;
    reg        do_push;
    reg [16:0] nxt_body_rem;
    reg        nxt_eof;

    always @(*) begin
        pop_nwords = 3'd0;
        if (cmdq_busy && !ext_cancel) begin
            if (state == CQ_HDR && hdr_pop_ok)
                pop_nwords = 3'd1;
            else if (state == CQ_PAIR && (fifo_cnt >= 5'd2))
                pop_nwords = 3'd2;
        end
        do_push = wb_cyc_o && wb_stb_o && wb_ack_i && !ext_cancel;

        nxt_body_rem = fetch_body_rem;
        nxt_eof      = eof_seen;
        for (fi = 0; fi < BUS_WORDS; fi = fi + 1) begin
            if (fi[2:0] >= first_lane) begin
                if (!nxt_eof) begin
                    if (nxt_body_rem == 17'd0) begin
                        if (beat_word[fi] == 32'hFFFF_FFFF)
                            nxt_eof = 1'b1;
                        else
                            nxt_body_rem = {beat_word[fi][15:0], 1'b0};
                    end else begin
                        nxt_body_rem = nxt_body_rem - 17'd1;
                    end
                end
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= CQ_IDLE;
            cmdq_busy        <= 1'b0;
            cmdq_done        <= 1'b0;
            cmdq_error       <= 1'b0;
            cmdq_done_pulse  <= 1'b0;
            cmdq_steps_done  <= 16'd0;
            cmdq_addr_upd_en <= 1'b0;
            cmdq_addr_upd    <= {ADDR_W{1'b0}};
            csr_we           <= 1'b0;
            csr_addr         <= 12'd0;
            csr_wdata        <= 32'd0;
            wb_cyc_o         <= 1'b0;
            wb_stb_o         <= 1'b0;
            wb_adr_o         <= {ADDR_W{1'b0}};
            wb_burst_beats_o <= 5'd1;
            rem_pairs        <= 16'd0;
            cur_flags        <= 16'd0;
            srst_cnt         <= 2'd0;
            soft_rst_hold    <= 1'b0;
            param_bank       <= 1'b0;
            param_preloaded  <= 1'b0;
            cur_pbc          <= 32'd0;
            fifo_wptr        <= 4'd0;
            fifo_rptr        <= 4'd0;
            fifo_cnt         <= 5'd0;
            fetch_ptr        <= {ADDR_W{1'b0}};
            cons_ptr         <= {ADDR_W{1'b0}};
            beats_rem        <= 5'd0;
            first_lane       <= 3'd0;
            fetch_body_rem   <= 17'd0;
            eof_seen         <= 1'b0;
            for (fi = 0; fi < FIFO_DEPTH; fi = fi + 1)
                fifo_mem[fi] <= 32'd0;
        end else begin
            // Single-cycle pulse defaults
            csr_we           <= 1'b0;
            cmdq_done_pulse  <= 1'b0;
            cmdq_addr_upd_en <= 1'b0;

            if (ext_cancel) begin
                state           <= CQ_IDLE;
                cmdq_busy       <= 1'b0;
                cmdq_done       <= 1'b0;
                cmdq_error      <= 1'b0;
                wb_cyc_o        <= 1'b0;
                wb_stb_o        <= 1'b0;
                fifo_wptr       <= 4'd0;
                fifo_rptr       <= 4'd0;
                fifo_cnt        <= 5'd0;
                beats_rem       <= 5'd0;
                soft_rst_hold   <= 1'b0;
                fetch_body_rem  <= 17'd0;
                eof_seen        <= 1'b0;
                param_bank      <= 1'b0;
                param_preloaded <= 1'b0;
                cur_pbc         <= 32'd0;
            end else begin
                if (ctrl_start && !cmdq_busy) begin
                    cmdq_done  <= 1'b0;
                    cmdq_error <= 1'b0;
                end
                if (cmdq_state_rst && !cmdq_busy) begin
                    param_bank      <= 1'b0;
                    param_preloaded <= 1'b0;
                    cur_pbc         <= 32'd0;
                    cmdq_done       <= 1'b0;
                    cmdq_error      <= 1'b0;
                    cmdq_steps_done <= 16'd0;
                end

                // ─── Memory Burst Fetch Engine ───
                if (wb_cyc_o) begin
                    if (wb_ack_i) begin
                        for (fi = 0; fi < BUS_WORDS; fi = fi + 1) begin
                            if (fi[2:0] >= first_lane)
                                fifo_mem[fifo_wptr + (fi[3:0] - {1'b0, first_lane})] <= beat_word[fi];
                        end
                        fetch_body_rem <= nxt_body_rem;
                        eof_seen       <= nxt_eof;
                        fifo_wptr      <= fifo_wptr + {1'b0, push_nwords};
                        first_lane     <= 3'd0;
                        if (beats_rem <= 5'd1) begin
                            wb_cyc_o  <= 1'b0;
                            wb_stb_o  <= 1'b0;
                            beats_rem <= 5'd0;
                            fetch_ptr <= (wb_adr_o & ~(BUS_BYTES - 1)) + BUS_BYTES;
                        end else begin
                            beats_rem <= beats_rem - 5'd1;
                            wb_adr_o  <= (wb_adr_o & ~(BUS_BYTES - 1)) + BUS_BYTES;
                            fetch_ptr <= (wb_adr_o & ~(BUS_BYTES - 1)) + (BUS_BYTES * 2);
                        end
                    end
                end else if (can_start_fetch) begin
                    wb_cyc_o         <= 1'b1;
                    wb_stb_o         <= 1'b1;
                    wb_adr_o         <= fetch_ptr & ~(BUS_BYTES - 1);
                    wb_burst_beats_o <= safe_beats;
                    beats_rem        <= safe_beats;
                    first_lane       <= (BUS_WORDS == 4) ? {1'b0, fetch_ptr[3:2]} :
                                        (BUS_WORDS == 2) ? {2'b0, fetch_ptr[2]}   : 3'd0;
                end

                // Update FIFO occupancy across simultaneous push & pop
                if (do_push || (pop_nwords != 3'd0)) begin
                    fifo_cnt <= fifo_cnt
                              + (do_push ? {2'd0, push_nwords} : 5'd0)
                              - {2'd0, pop_nwords};
                end

                // ─── Command Stream Execution FSM ───
                case (state)
                    CQ_IDLE: begin
                        if (cmdq_start) begin
                            cmdq_busy       <= 1'b1;
                            cmdq_done       <= 1'b0;
                            cmdq_error      <= 1'b0;
                            wb_cyc_o        <= 1'b0;
                            wb_stb_o        <= 1'b0;
                            beats_rem       <= 5'd0;
                            fifo_wptr       <= 4'd0;
                            fifo_rptr       <= 4'd0;
                            fifo_cnt        <= 5'd0;
                            fetch_body_rem  <= 17'd0;
                            eof_seen        <= 1'b0;
                            soft_rst_hold   <= 1'b0;
                            fetch_ptr       <= {cmdq_addr_in[ADDR_W-1:2], 2'b00};
                            cons_ptr        <= {cmdq_addr_in[ADDR_W-1:2], 2'b00};
                            state           <= CQ_HDR;
                        end
                    end

                    CQ_HDR: begin
                        if (hdr_pop_ok) begin
                            fifo_rptr <= fifo_rptr + 4'd1;
                            cons_ptr  <= cons_ptr + 32'd4;
                            if (fifo_w0 == 32'hFFFF_FFFF) begin
                                // End of command stream (all bursts already complete).
                                cmdq_busy        <= 1'b0;
                                cmdq_done        <= 1'b1;
                                cmdq_done_pulse  <= 1'b1;
                                cmdq_addr_upd_en <= 1'b1;
                                cmdq_addr_upd    <= cons_ptr + 32'd4;
                                state            <= CQ_IDLE;
                            end else begin
                                rem_pairs <= fifo_w0[15:0];
                                cur_flags <= fifo_w0[31:16];
                                if (fifo_w0[16]) begin
                                    // FLG_SOFT_RST: bus is idle (!wb_cyc_o), safe to pulse engine_rst_n
                                    soft_rst_hold <= 1'b1;
                                    srst_cnt      <= 2'd0;
                                    csr_we        <= 1'b1;
                                    csr_addr      <= 12'h000;
                                    csr_wdata     <= 32'h0000_0004; // CTRL_SOFT_RST
                                    state         <= CQ_WAIT_SRST;
                                end else begin
                                    state <= CQ_PBC;
                                end
                            end
                        end
                    end

                    CQ_WAIT_SRST: begin
                        if (srst_cnt == 2'd0) begin
                            srst_cnt <= 2'd1;
                        end else begin
                            soft_rst_hold <= 1'b0;
                            state         <= CQ_PBC;
                        end
                    end

                    CQ_PBC: begin
                        if (want_pbc != cur_pbc) begin
                            cur_pbc   <= want_pbc;
                            csr_we    <= 1'b1;
                            csr_addr  <= 12'h158; // REG_PARAM_BANK_CTRL
                            csr_wdata <= want_pbc;
                        end
                        state <= (rem_pairs == 16'd0) ? CQ_FIRE : CQ_PAIR;
                    end

                    CQ_PAIR: begin
                        if (fifo_cnt >= 5'd2) begin
                            fifo_rptr <= fifo_rptr + 4'd2;
                            cons_ptr  <= cons_ptr + 32'd8;
                            csr_we    <= 1'b1;
                            csr_addr  <= fifo_w0[11:0];
                            csr_wdata <= fifo_w1;
                            rem_pairs <= rem_pairs - 16'd1;
                            if (rem_pairs == 16'd1)
                                state <= CQ_FIRE;
                        end
                    end

                    CQ_FIRE: begin
                        csr_we    <= 1'b1;
                        csr_addr  <= 12'h000; // REG_CTRL
                        csr_wdata <= 32'h0000_0001; // CTRL_START
                        state     <= CQ_WAIT_LAUNCH;
                    end

                    CQ_WAIT_LAUNCH: begin
                        // ctrl_start pulses on this cycle; hw_busy asserts on next cycle
                        state <= CQ_WAIT_DONE;
                    end

                    CQ_WAIT_DONE: begin
                        if (hw_error) begin
                            if (cur_flags[3]) begin
                                csr_we    <= 1'b1;
                                csr_addr  <= 12'h160; // REG_SUPER_CTRL
                                csr_wdata <= 32'd0;
                            end
                            if (!wb_cyc_o) begin
                                cmdq_busy        <= 1'b0;
                                cmdq_error       <= 1'b1;
                                cmdq_addr_upd_en <= 1'b1;
                                cmdq_addr_upd    <= cons_ptr;
                                state            <= CQ_IDLE;
                            end else begin
                                state <= CQ_DRAIN_ERR;
                            end
                        end else if (hw_done) begin
                            cmdq_steps_done <= cmdq_steps_done + 16'd1;
                            if (cur_flags[3]) begin
                                csr_we    <= 1'b1;
                                csr_addr  <= 12'h160; // REG_SUPER_CTRL
                                csr_wdata <= 32'd0;
                            end
                            if (cur_flags[2]) begin
                                param_preloaded <= hw_next_param_ready;
                                param_bank      <= hw_next_param_ready ? ~param_bank : 1'b0;
                            end else begin
                                param_preloaded <= 1'b0;
                                param_bank      <= 1'b0;
                            end
                            if (cur_flags[5] || (cmdq_step_en && cur_flags[4])) begin
                                // Yield at logical layer boundary for step/verify mode
                                if (!wb_cyc_o) begin
                                    cmdq_busy        <= 1'b0;
                                    cmdq_done        <= 1'b1;
                                    cmdq_done_pulse  <= 1'b1;
                                    cmdq_addr_upd_en <= 1'b1;
                                    cmdq_addr_upd    <= cons_ptr;
                                    state            <= CQ_IDLE;
                                end else begin
                                    state <= CQ_DRAIN_YIELD;
                                end
                            end else begin
                                state <= CQ_HDR;
                            end
                        end
                    end

                    CQ_DRAIN_YIELD: begin
                        if (!wb_cyc_o) begin
                            cmdq_busy        <= 1'b0;
                            cmdq_done        <= 1'b1;
                            cmdq_done_pulse  <= 1'b1;
                            cmdq_addr_upd_en <= 1'b1;
                            cmdq_addr_upd    <= cons_ptr;
                            state            <= CQ_IDLE;
                        end
                    end

                    CQ_DRAIN_ERR: begin
                        if (!wb_cyc_o) begin
                            cmdq_busy        <= 1'b0;
                            cmdq_error       <= 1'b1;
                            cmdq_addr_upd_en <= 1'b1;
                            cmdq_addr_upd    <= cons_ptr;
                            state            <= CQ_IDLE;
                        end
                    end

                    default: state <= CQ_IDLE;
                endcase
            end
        end
    end

endmodule
