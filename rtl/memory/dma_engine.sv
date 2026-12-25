// DMA Engine
// Transfers data between external DDR and on-chip SRAM
// One AXI transaction outstanding; bounded aligned read and write bursts.

`timescale 1ns/1ps

module dma_engine #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 32,     // DDR address width
    parameter SRAM_ADDR_WIDTH = 16,
    parameter WORD_BYTES = 8
)(
    input  logic                      clk,
    input  logic                      rst_n,
    
    // Control interface
    input  logic                      start,
    output logic                      busy,
    output logic                      done,
    output logic                      error,
    input  logic                      direction,     // 0: DDR→SRAM, 1: SRAM→DDR
    input  logic [ADDR_WIDTH-1:0]     ddr_addr,
    input  logic [SRAM_ADDR_WIDTH-1:0] sram_addr,
    input  logic [31:0]               byte_count,    // Total bytes to transfer
    
    // AXI4 Read Address Channel
    output logic [ADDR_WIDTH-1:0]     m_axi_araddr,
    output logic [7:0]                m_axi_arlen,
    output logic [2:0]                m_axi_arsize,  // 3'b000 = 1 byte, 3'b011 = 8 bytes
    output logic [1:0]                m_axi_arburst, // 2'b01 = INCR
    output logic                      m_axi_arvalid,
    input  logic                      m_axi_arready,
    
    // AXI4 Read Data Channel
    input  logic [WORD_BYTES*8-1:0]               m_axi_rdata,
    input  logic [1:0]                m_axi_rresp,
    input  logic                      m_axi_rlast,
    input  logic                      m_axi_rvalid,
    output logic                      m_axi_rready,
    
    // AXI4 Write Address Channel
    output logic [ADDR_WIDTH-1:0]     m_axi_awaddr,
    output logic [7:0]                m_axi_awlen,
    output logic [2:0]                m_axi_awsize,
    output logic [1:0]                m_axi_awburst,
    output logic                      m_axi_awvalid,
    input  logic                      m_axi_awready,
    
    // AXI4 Write Data Channel
    output logic [WORD_BYTES*8-1:0]               m_axi_wdata,
    output logic [WORD_BYTES-1:0]     m_axi_wstrb,
    output logic                      m_axi_wlast,
    output logic                      m_axi_wvalid,
    input  logic                      m_axi_wready,
    
    // AXI4 Write Response Channel
    input  logic [1:0]                m_axi_bresp,
    input  logic                      m_axi_bvalid,
    output logic                      m_axi_bready,
    
    // SRAM interface
    output logic [SRAM_ADDR_WIDTH-1:0] sram_addr_out,
    output logic [WORD_BYTES*8-1:0]                sram_wdata,
    output logic [WORD_BYTES-1:0]      sram_wstrb,
    output logic                       sram_we,
    input  logic                       sram_write_ready,
    output logic                       sram_re,
    input  logic [DATA_WIDTH-1:0]      sram_rdata
);

    localparam int LANE_BITS = $clog2(WORD_BYTES);
    localparam logic [WORD_BYTES-1:0] FULL_MASK = '1;
    // Aligned interior spans use a full AXI beat. Unaligned heads and
    // short tails use narrow byte beats, without accessing adjacent data.
    // Elastic one-beat load buffer: accept the next R beat on the
    // same edge the prior beat's final masked SRAM write commits.
    // Aligned interiors sustain one accepted beat/edge when both
    // sides are ready. Unaligned SRAM beats use two masked writes.
    typedef enum logic [3:0] {
        IDLE, RD_ADDR, RD_DATA, RD_WRITE_SRAM,
        WR_READ_SRAM, WR_CAPTURE_SRAM, WR_ADDR, WR_DATA, WR_RESP,
        ADVANCE, DONE_STATE, RD_DRAIN
    } state_t;

    state_t state;
    logic [31:0] bytes_remaining;
    logic [SRAM_ADDR_WIDTH-1:0] current_sram_addr;
    logic [ADDR_WIDTH-1:0] current_ddr_addr;
    logic [WORD_BYTES*8-1:0] beat_buffer;
    logic [LANE_BITS-1:0] byte_index;
    logic read_pending, read_wide, second_word, read_commit_last;
    logic [SRAM_ADDR_WIDTH-1:0] read_sram_addr;
    logic [LANE_BITS-1:0] read_ddr_lane, read_sram_lane;
    assign read_sram_lane = read_sram_addr[LANE_BITS-1:0];
    assign read_commit_last = read_pending && sram_write_ready &&
                              (!read_wide || read_sram_lane==0 || second_word);
    logic wide_beat, last_byte;
    logic [LANE_BITS:0] beat_bytes;
    logic fault;
    logic [LANE_BITS-1:0] lane;
    logic [8:0] requested_beats, burst_remaining;
    logic [9:0] boundary_beats;

    assign wide_beat = current_ddr_addr[LANE_BITS-1:0] == '0 && bytes_remaining >= 32'(WORD_BYTES);
    assign beat_bytes = wide_beat ? (LANE_BITS+1)'(WORD_BYTES) : (LANE_BITS+1)'(1);
    assign lane = wide_beat ? byte_index : current_ddr_addr[LANE_BITS-1:0];
    assign last_byte = !wide_beat || byte_index == LANE_BITS'(WORD_BYTES-1);
    assign m_axi_araddr = current_ddr_addr;
    // Use the AXI4 maximum 256 aligned read beats to reduce address
    // channel bubbles, retaining the original 16-beat write policy.
    // Neither direction may cross 4KiB or touch data outside the command.
    assign boundary_beats = 10'(4096/WORD_BYTES) - 10'(current_ddr_addr[11:LANE_BITS]);
    always_comb begin
        requested_beats = 9'd1;
        if (wide_beat) begin
            if (state == RD_ADDR)
                requested_beats = bytes_remaining >= 32'(256*WORD_BYTES) ? 9'd256 : 9'(bytes_remaining >> LANE_BITS);
            else
                requested_beats = bytes_remaining >= 32'(16*WORD_BYTES) ? 9'd16 : 9'(bytes_remaining >> LANE_BITS);
            if (10'(requested_beats) > boundary_beats)
                requested_beats = 9'(boundary_beats);
        end
    end
    assign m_axi_arlen = 8'(requested_beats - 9'd1);
    assign m_axi_arsize = wide_beat ? 3'(LANE_BITS) : 3'd0;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arvalid = (state == RD_ADDR);
    // The buffer is free now or will be free on this very edge.
    // READY depends on registered state and SRAM grant, not RVALID.
    assign m_axi_rready = (state == RD_DATA && (!read_pending || read_commit_last)) ||
                         (state == RD_DRAIN);

    assign m_axi_awaddr = current_ddr_addr;
    assign m_axi_awlen = 8'(requested_beats - 9'd1);
    assign m_axi_awsize = wide_beat ? 3'(LANE_BITS) : 3'd0;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awvalid = (state == WR_ADDR);
    // Hold captured data, address and strobe stable under write backpressure.
    assign m_axi_wdata = beat_buffer;
    assign m_axi_wstrb = wide_beat ? FULL_MASK : WORD_BYTES'(1) << current_ddr_addr[LANE_BITS-1:0];
    assign m_axi_wlast = (burst_remaining == 9'd1);
    assign m_axi_wvalid = (state == WR_DATA);
    assign m_axi_bready = (state == WR_RESP);

    // On WR_CAPTURE_SRAM, consume the previously registered byte while
    // issuing the next address, except after the final byte of the beat.
    always_comb begin
        sram_addr_out = current_sram_addr + SRAM_ADDR_WIDTH'(byte_index) +
                        SRAM_ADDR_WIDTH'(state == WR_CAPTURE_SRAM && !last_byte);
        sram_wdata = '0;
        sram_wstrb = '0;
        if (read_pending) begin
            // Keep data, mask and the buffered address stable until
            // accepted. Next-beat address counters may already advance.
            sram_addr_out = (read_sram_addr & ~SRAM_ADDR_WIDTH'(WORD_BYTES-1)) +
                            (second_word ? SRAM_ADDR_WIDTH'(WORD_BYTES) : SRAM_ADDR_WIDTH'(0));
            if (!read_wide) begin
                sram_wdata = (WORD_BYTES*8)'(beat_buffer[8*read_ddr_lane+:8]) << (8*read_sram_lane);
                sram_wstrb = WORD_BYTES'(1) << read_sram_lane;
            end else if (!second_word) begin
                sram_wdata = beat_buffer << (8*read_sram_lane);
                sram_wstrb = FULL_MASK << read_sram_lane;
            end else begin
                sram_wdata = beat_buffer >> (8*(WORD_BYTES-int'(read_sram_lane)));
                sram_wstrb = FULL_MASK >> (WORD_BYTES-int'(read_sram_lane));
            end
        end
    end
    assign sram_we = read_pending;
    assign sram_re = (state == WR_READ_SRAM) ||
                     (state == WR_CAPTURE_SRAM && !last_byte);
    assign busy = (state != IDLE);
    assign done = (state == DONE_STATE);
    assign error = done && fault;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            bytes_remaining <= '0;
            current_sram_addr <= '0;
            current_ddr_addr <= '0;
            beat_buffer <= '0;
            byte_index <= '0;
            second_word <= 1'b0;
            read_pending <= 1'b0; read_wide <= 1'b0;
            read_sram_addr <= '0; read_ddr_lane <= '0;
            burst_remaining <= '0;
            fault <= 1'b0;
        end else begin
            // A GEMM write can stall either masked word. Retain a
            // pending beat until the last word actually commits.
            if (read_pending && sram_write_ready) begin
                if (read_commit_last) begin
                    read_pending <= 1'b0;
                    second_word <= 1'b0;
                end else second_word <= 1'b1;
            end
            case (state)
                IDLE: if (start) begin
                    bytes_remaining <= byte_count;
                    current_sram_addr <= sram_addr;
                    current_ddr_addr <= ddr_addr;
                    byte_index <= '0;
                    second_word <= 1'b0;
                    read_pending <= 1'b0;
                    burst_remaining <= '0;
                    beat_buffer <= '0;
                    fault <= 1'b0;
                    if (byte_count == 0) state <= DONE_STATE;
                    else state <= direction ? WR_READ_SRAM : RD_ADDR;
                end
                RD_ADDR: if (m_axi_arready) begin
                    burst_remaining <= requested_beats;
                    state <= RD_DATA;
                end
                RD_DATA: if (m_axi_rvalid && m_axi_rready) begin
                    if (m_axi_rresp != 2'b00 || (m_axi_rlast != (burst_remaining == 9'd1))) begin
                        // RREADY ensures any older accepted beat commits
                        // on this edge (or none is pending). Never buffer
                        // the failing beat. Drain through observed RLAST.
                        fault <= 1'b1;
                        state <= m_axi_rlast ? DONE_STATE : RD_DRAIN;
                    end else begin
                        beat_buffer <= m_axi_rdata;
                        read_sram_addr <= current_sram_addr;
                        read_ddr_lane <= current_ddr_addr[LANE_BITS-1:0];
                        read_wide <= wide_beat;
                        read_pending <= 1'b1;
                        second_word <= 1'b0;
                        burst_remaining <= burst_remaining - 9'd1;
                        bytes_remaining <= bytes_remaining - 32'(beat_bytes);
                        current_sram_addr <= current_sram_addr + SRAM_ADDR_WIDTH'(beat_bytes);
                        current_ddr_addr <= current_ddr_addr + ADDR_WIDTH'(beat_bytes);
                        // Do not accept R for a second burst before RLAST.
                        // The next AR may launch while the last good beat
                        // is still pending; the single buffer gates RREADY.
                        if (bytes_remaining == 32'(beat_bytes)) state <= RD_WRITE_SRAM;
                        else if (burst_remaining == 9'd1) state <= RD_ADDR;
                    end
                end
                // Discard remaining response beats without SRAM writes.
                // As with other AXI waits, slave progress is required.
                RD_DRAIN: if (m_axi_rvalid && m_axi_rlast) state <= DONE_STATE;
                // The command is complete only after the final valid beat
                // has committed every masked word, not merely RLAST.
                RD_WRITE_SRAM: if (!read_pending || read_commit_last) state <= DONE_STATE;
                // First request primes the synchronous read pipeline; each
                // following edge captures one byte and may issue another.
                WR_READ_SRAM: state <= WR_CAPTURE_SRAM;
                WR_CAPTURE_SRAM: begin
                    beat_buffer[8*lane +: 8] <= 8'(sram_rdata);
                    // First beat must establish the address transaction;
                    // later beats reuse it and issue only W.
                    if (last_byte) state <= burst_remaining != 0 ? WR_DATA : WR_ADDR;
                    else byte_index <= byte_index + 1'b1;
                end
                WR_ADDR: if (m_axi_awready) begin
                    burst_remaining <= requested_beats;
                    state <= WR_DATA;
                end
                WR_DATA: if (m_axi_wready) begin
                    burst_remaining <= burst_remaining - 9'd1;
                    // Only the final beat awaits the burst response.
                    // After each earlier beat, gather the next SRAM bytes.
                    state <= burst_remaining == 9'd1 ? WR_RESP : ADVANCE;
                end
                WR_RESP: if (m_axi_bvalid) begin
                    if (m_axi_bresp != 2'b00) begin
                        fault <= 1'b1;
                        state <= DONE_STATE;
                    end else state <= ADVANCE;
                end
                ADVANCE: begin
                    bytes_remaining <= bytes_remaining - 32'(beat_bytes);
                    current_ddr_addr <= current_ddr_addr + ADDR_WIDTH'(beat_bytes);
                    current_sram_addr <= current_sram_addr + SRAM_ADDR_WIDTH'(beat_bytes);
                    byte_index <= '0;
                    second_word <= 1'b0;
                    beat_buffer <= '0;
                    if (bytes_remaining == 32'(beat_bytes)) state <= DONE_STATE;
                    else state <= WR_READ_SRAM;
                end
                DONE_STATE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
