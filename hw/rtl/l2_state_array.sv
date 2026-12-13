// Behavioral simulation model for the L2 set-state macro (see
// hw/src/main/scala/aurora/L2Array.scala and docs/20-block-elaboration.md
// §4.3). Checked in, not generated; every Verilator flow that elaborates the
// L2 must compile it (scripts/build_sim.sh, tests/l2/run.sh).
//
// The shared L2 keeps one {tag, sector-valid, sector-dirty, age} record per
// way, four ways per set. This module stores the whole set in one wide word so
// a single combinational read returns every way; the L2 has two such read
// ports and one clocked write port that updates a whole set word per cycle.
//
// Contract (exactly what the former Chisel `Reg(Vec(...))` arrays did):
//
//  - `r0_data`/`r1_data` are the current word at `r0_addr`/`r1_addr`. They are
//    always driven, including when the L2 is idle or `we`/`clear` is active.
//  - A write (`we`) updates `mem[waddr]` at the clock edge; a read in the same
//    cycle returns the *previous* word, exactly like a register read in the
//    cycle the register is assigned (read-during-write = read-old).
//  - `clear` drops valid/dirty on every line in one cycle and leaves tags and
//    ages untouched (`L2.invalidate`). It has priority over `we`; the L2 only
//    asserts it when no other state engine can write (`idleNoWork`).
//  - `reset` clears the whole array, matching the old `RegInit(0)` arrays
//    after reset. Verilator also zero-initialises `mem` at time 0, so before
//    reset the state is 0 there and X in a 4-state simulator, as it was for
//    the former registers.
//
// This file is the simulation stand-in for the synthesis macro. The port list
// is the SRAM/register-file contract: SETS x SETW storage with 2R1W and a bulk
// valid/dirty clear. docs/20-block-elaboration.md §4.3 documents the ASIC/FPGA
// mapping and why the macro is in the default build.
//
// Word layout, way w occupying bits [w*WAYW +: WAYW]:
//   [TAGW-1:0]                          tag
//   [TAGW+SECTORS-1:TAGW]               sector valid (bit 0 = low sector)
//   [TAGW+2*SECTORS-1:TAGW+SECTORS]     sector dirty
//   [...+SECTORS*COMPW-1:...]           sector compression tag (0 = raw)
//   [TAGW+AGEW+SECTORS*(2+COMPW)-1:...] age
`timescale 1ns/1ps
module L2StateArray (clock, reset, r0_addr, r0_data, r1_addr, r1_data,
                     we, waddr, wdata, clear);
  parameter SETS = 1024;            // sets (power of two)
  parameter WAYS = 4;               // ways per set
  parameter SECTORS = 2;            // 32 B sectors per 64 B line
  parameter TAGW = 24;              // tag width
  parameter AGEW = 2;               // age width
  parameter COMPW = 2;              // compression tag width per sector
  parameter SETW = WAYS * (TAGW + AGEW + SECTORS * (2 + COMPW));
  parameter SETB = 10;              // set index width

  localparam WAYW = TAGW + AGEW + SECTORS * (2 + COMPW);

  input clock;
  input reset;
  input [SETB-1:0] r0_addr;
  output [SETW-1:0] r0_data;
  input [SETB-1:0] r1_addr;
  output [SETW-1:0] r1_data;
  input we;
  input [SETB-1:0] waddr;
  input [SETW-1:0] wdata;
  input clear;

  reg [SETW-1:0] mem [0:SETS-1];
  integer i;
  integer w;
  integer s;
  integer c;

  assign r0_data = mem[r0_addr];
  assign r1_data = mem[r1_addr];

  always @(posedge clock) begin
    if (reset) begin
      for (i = 0; i < SETS; i = i + 1)
        mem[i] <= {SETW{1'b0}};
    end else if (clear) begin
      for (i = 0; i < SETS; i = i + 1)
        for (w = 0; w < WAYS; w = w + 1)
          for (s = 0; s < SECTORS; s = s + 1) begin
            mem[i][w*WAYW+TAGW+s]             <= 1'b0;  // sector valid
            mem[i][w*WAYW+TAGW+SECTORS+s]     <= 1'b0;  // sector dirty
            for (c = 0; c < COMPW; c = c + 1)
              mem[i][w*WAYW+TAGW+2*SECTORS+s*COMPW+c] <= 1'b0;  // comp tag
          end
    end else if (we) begin
      mem[waddr] <= wdata;
    end
  end
endmodule
