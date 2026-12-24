// DMA Engine
// Transfers data between external DDR and on-chip SRAM
// One AXI transaction outstanding; bounded aligned read and write bursts.

`timescale 1ns/1ps

module dma_engine #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 32,     // DDR address width
    parameter SRAM_ADDR_WIDTH = 16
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
    input  logic [63:0]               m_axi_rdata,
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
    output logic [63:0]               m_axi_wdata,
    output logic [7:0]                m_axi_wstrb,
    output logic                      m_axi_wlast,
    output logic                      m_axi_wvalid,
    input  logic                      m_axi_wready,
    
    // AXI4 Write Response Channel
    input  logic [1:0]                m_axi_bresp,
    input  logic                      m_axi_bvalid,
    output logic                      m_axi_bready,
    
    // SRAM interface
    output logic [SRAM_ADDR_WIDTH-1:0] sram_addr_out,
    output logic [63:0]                sram_wdata,
    output logic [7:0]                 sram_wstrb,
    output logic                       sram_we,
    input  logic                       sram_write_ready,
    output logic                       sram_re,
    input  logic [DATA_WIDTH-1:0]      sram_rdata
);

    // Aligned interior spans use a full AXI beat. Unaligned heads and
    // short tails use narrow byte beats, without accessing adjacent data.
    // Buffer the beat for one or two masked 64-bit SRAM writes. Store
    // requests still gather bytes through the synchronous SRAM.
    typedef enum logic [3:0] {
        IDLE, RD_ADDR, RD_DATA, RD_WRITE_SRAM,
        WR_READ_SRAM, WR_CAPTURE_SRAM, WR_ADDR, WR_DATA, WR_RESP,
        ADVANCE, DONE_STATE, RD_DRAIN
    } state_t;

    state_t state;
    logic [31:0] bytes_remaining;
    logic [SRAM_ADDR_WIDTH-1:0] current_sram_addr;
    logic [ADDR_WIDTH-1:0] current_ddr_addr;
    logic write_direction;
    logic [63:0] beat_buffer;
    logic [2:0] byte_index;
    logic second_word;
    logic [2:0] sram_lane;
    assign sram_lane = current_sram_addr[2:0];
    logic wide_beat, last_byte;
    logic [3:0] beat_bytes;
    logic fault;
    logic [2:0] lane;
    logic [4:0] requested_beats, burst_remaining;
    logic [9:0] boundary_beats;

    assign wide_beat = current_ddr_addr[2:0] == 3'd0 && bytes_remaining >= 32'd8;
    assign beat_bytes = wide_beat ? 4'd8 : 4'd1;
    assign lane = wide_beat ? byte_index : current_ddr_addr[2:0];
    assign last_byte = !wide_beat || byte_index == 3'd7;
    assign m_axi_araddr = current_ddr_addr;
    // Up to sixteen aligned beats, without crossing a 4KiB boundary
    // or accessing beyond the command's byte count.
    assign boundary_beats = 10'd512 - {1'b0,current_ddr_addr[11:3]};
    always_comb begin
        requested_beats = 5'd1;
        if (wide_beat) begin
            requested_beats = bytes_remaining >= 32'd128 ? 5'd16 : 5'(bytes_remaining >> 3);
            if (10'(requested_beats) > boundary_beats)
                requested_beats = 5'(boundary_beats);
        end
    end
    assign m_axi_arlen = 8'(requested_beats) - 8'd1;
    assign m_axi_arsize = wide_beat ? 3'd3 : 3'd0;
    assign m_axi_arburst = 2'b01;
    assign m_axi_arvalid = (state == RD_ADDR);
    assign m_axi_rready = (state == RD_DATA) || (state == RD_DRAIN);

    assign m_axi_awaddr = current_ddr_addr;
    assign m_axi_awlen = 8'(requested_beats) - 8'd1;
    assign m_axi_awsize = wide_beat ? 3'd3 : 3'd0;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awvalid = (state == WR_ADDR);
    // Hold captured data, address and strobe stable under write backpressure.
    assign m_axi_wdata = beat_buffer;
    assign m_axi_wstrb = wide_beat ? 8'hff : 8'b1 << current_ddr_addr[2:0];
    assign m_axi_wlast = (burst_remaining == 5'd1);
    assign m_axi_wvalid = (state == WR_DATA);
    assign m_axi_bready = (state == WR_RESP);

    // On WR_CAPTURE_SRAM, consume the previously registered byte while
    // issuing the next address, except after the final byte of the beat.
    always_comb begin
        sram_addr_out = current_sram_addr + SRAM_ADDR_WIDTH'(byte_index) +
                        SRAM_ADDR_WIDTH'(state == WR_CAPTURE_SRAM && !last_byte);
        sram_wdata = '0;
        sram_wstrb = '0;
        if (state == RD_WRITE_SRAM) begin
            // Split unaligned SRAM addresses at the word boundary, even
            // when the AXI beat is aligned. No extra byte is modified.
            sram_addr_out = (current_sram_addr & ~SRAM_ADDR_WIDTH'(7)) +
                            (second_word ? SRAM_ADDR_WIDTH'(8) : SRAM_ADDR_WIDTH'(0));
            if (!wide_beat) begin
                sram_wdata = 64'(beat_buffer[8*lane+:8]) << (8*sram_lane);
                sram_wstrb = 8'b1 << sram_lane;
            end else if (!second_word) begin
                sram_wdata = beat_buffer << (8*sram_lane);
                sram_wstrb = 8'hff << sram_lane;
            end else begin
                sram_wdata = beat_buffer >> (8*(8-int'(sram_lane)));
                sram_wstrb = 8'hff >> (8-int'(sram_lane));
            end
        end
    end
    assign sram_we = (state == RD_WRITE_SRAM);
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
            write_direction <= 1'b0;
            beat_buffer <= '0;
            byte_index <= '0;
            second_word <= 1'b0;
            burst_remaining <= '0;
            fault <= 1'b0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    bytes_remaining <= byte_count;
                    current_sram_addr <= sram_addr;
                    current_ddr_addr <= ddr_addr;
                    write_direction <= direction;
                    byte_index <= '0;
                    second_word <= 1'b0;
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
                RD_DATA: if (m_axi_rvalid) begin
                    if (m_axi_rresp != 2'b00 || (m_axi_rlast != (burst_remaining == 5'd1))) begin
                        // Do not commit this beat. Drain an outstanding
                        // response until its observed RLAST before exposing
                        // fault/done; early RLAST already closed the burst.
                        fault <= 1'b1;
                        state <= m_axi_rlast ? DONE_STATE : RD_DRAIN;
                    end else begin
                        beat_buffer <= m_axi_rdata;
                        burst_remaining <= burst_remaining - 5'd1;
                        state <= RD_WRITE_SRAM;
                    end
                end
                // Discard remaining response beats without SRAM writes.
                // As with other AXI waits, slave progress is required.
                RD_DRAIN: if (m_axi_rvalid && m_axi_rlast) state <= DONE_STATE;
                RD_WRITE_SRAM: if (sram_write_ready) begin
                    // A GEMM result write may temporarily own port A.
                    // Hold the entire buffered beat, lane and address
                    // until the masked write actually commits.
                    if (!wide_beat || sram_lane == 0 || second_word) state <= ADVANCE;
                    else second_word <= 1'b1;
                end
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
                    burst_remaining <= burst_remaining - 5'd1;
                    // Only the final beat awaits the burst response.
                    // After each earlier beat, gather the next SRAM bytes.
                    state <= burst_remaining == 5'd1 ? WR_RESP : ADVANCE;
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
                    else if (write_direction) state <= WR_READ_SRAM;
                    else state <= burst_remaining != 0 ? RD_DATA : RD_ADDR;
                end
                DONE_STATE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
