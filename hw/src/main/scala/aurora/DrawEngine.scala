package aurora

import chisel3._
import chisel3.util._

/** Kind of work handed to the [[DrawEngine]].
  *
  * `Dispatch` is a plain compute grid; `Draw` is the VS -> raster -> FS
  * sequence described in `docs/cp-abi.md`.
  */
object DrawKind {
  val Dispatch = 0.U(1.W)
  val Draw = 1.U(1.W)
}

/** A fully decomposed launch request produced by the command processor.
  *
  * The byte-level descriptor layout lives in `docs/cp-abi.md`; this bundle is
  * the internal, already-validated form. For a `Dispatch` only the first six
  * fields and `wgCount` are meaningful. For a `Draw` the code/const/grid/block
  * fields describe the vertex stage and the remaining fields describe the
  * rasterizer and the fragment stage.
  */
class DrawRequest(c: AuroraConfig) extends Bundle {
  val kind = UInt(1.W)
  val codeAddr = UInt(32.W)
  val constAddr = UInt(c.addrBits.W)
  val entryPc = UInt(32.W)
  val gridDim = UInt(16.W)
  val blockDim = UInt(10.W)
  val gridX = UInt(16.W)
  val gridY = UInt(16.W)
  val gridZ = UInt(16.W)
  val blockX = UInt(10.W)
  val blockY = UInt(10.W)
  val blockZ = UInt(10.W)
  val wgCount = UInt(32.W)

  val vertexBase = UInt(c.addrBits.W)
  val triCount = UInt(32.W)
  val fragBase = UInt(c.addrBits.W)
  val countAddr = UInt(c.addrBits.W)
  val widthIn = UInt(16.W)
  val heightIn = UInt(16.W)

  val fsCodeAddr = UInt(32.W)
  val fsConstAddr = UInt(c.addrBits.W)
  val fsEntryPc = UInt(32.W)
  val flags = UInt(32.W) // raw DRAW descriptor flags (for diagnostics)
  // G6.9b: active occlusion-query result address (0 = no active query).
  val queryAddr = UInt(c.addrBits.W)

  // ROP / depth configuration, decoded from DRAW descriptor `flags` word 27.
  val colorBase = UInt(c.addrBits.W)
  val depthBase = UInt(c.addrBits.W)
  val ropDepthEnable = Bool()
  val ropDepthWrite = Bool()
  val ropDepthFunc = UInt(2.W)
  val ropBlendMode = UInt(2.W)
  val ropWriteMask = UInt(4.W)

  /** G7.7 mid-grid resume (internal to the CP/DrawEngine pair).
    *
    * A preempted `Dispatch` is resumed from an already-decoded descriptor, so
    * the command processor re-issues this request with `resume` set and the
    * engine's saved workgroup cursor. A normal request leaves these zero.
    * The saved cursor is the index of the *next* workgroup to launch, which is
    * also the value exposed in `CP_CTX_SAVED_WG`.
    */
  val resume = Bool()
  val startIdx = UInt(32.W)
  val startPhase = UInt(2.W)
  val startLaunchCount = UInt(32.W)
  val startFragCount = UInt(32.W)
  /** A2f: the resumed workgroup is the in-flight workgroup whose full SIMT
    * state was spilled to the context's checkpoint window; the first launch
    * after resume carries `KernelLaunch.checkpointRestore`. */
  val startCkpt = Bool()
}

/** Engine cursor saved at a workgroup boundary (G7.7). */
class DrawEngineCursor extends Bundle {
  val idx = UInt(32.W)
  val phase = UInt(2.W)
  val launchCount = UInt(32.W)
  val fragCount = UInt(32.W)
}

/** Rasterizer control port from the controller's point of view.
  *
  * The field set mirrors `RasterizerIO`: outputs drive the rasterizer, inputs
  * report its status. It deliberately does not contain the rasterizer's memory
  * port, which remains a separate top-level master.
  */
class RasterCtl(c: AuroraConfig) extends Bundle {
  val start = Output(Bool())
  val vertexBase = Output(UInt(c.addrBits.W))
  val triCount = Output(UInt(32.W))
  val fragBase = Output(UInt(c.addrBits.W))
  val countAddr = Output(UInt(c.addrBits.W))
  val widthIn = Output(UInt(16.W))
  val heightIn = Output(UInt(16.W))

  val busy = Input(Bool())
  val done = Input(Bool())
  val fragCount = Input(UInt(32.W))
  val fault = Input(UInt(8.W))
}

/** ROP control port from the controller's point of view.
  *
  * Mirrors `RopConfig`, the `start` pulse and the status outputs of [[ROP]].
  * The ROP's memory port stays a separate top-level graphics master.
  */
class RopCtl(c: AuroraConfig) extends Bundle {
  val start = Output(Bool())
  val fragBase = Output(UInt(c.addrBits.W))
  val colorBase = Output(UInt(c.addrBits.W))
  val depthBase = Output(UInt(c.addrBits.W))
  val fragCount = Output(UInt(32.W))
  val widthIn = Output(UInt(16.W))
  val heightIn = Output(UInt(16.W))
  val depthEnable = Output(Bool())
  val depthWrite = Output(Bool())
  val depthFunc = Output(UInt(2.W))
  val blendMode = Output(UInt(2.W))
  val writeMask = Output(UInt(4.W))
  // G6.3 early-Z pass control (depth-test only, compact survivors in place).
  val earlyZ = Output(Bool())
  val countOut = Output(UInt(c.addrBits.W))
  // G6.9b occlusion query result address for the final ROP job (0 = off).
  val queryAddr = Output(UInt(c.addrBits.W))

  val busy = Input(Bool())
  val done = Input(Bool())
  val fault = Input(UInt(8.W))
  val passed = Input(UInt(32.W))
}

/** Sequences the fixed-function graphics stages for one DRAW command.
  *
  * The engine is a deterministic state machine:
  *
  *  - `Dispatch`: launch `wgCount` workgroups one at a time, waiting for each
  *    `WgDone`.
  *  - `Draw`: launch the VS grid, wait, start the rasterizer, wait, then
  *    launch `ceil(fragCount / 32)` fragment-shader workgroups (32 threads per
  *    workgroup), waiting for each, then run the ROP over the shaded fragment
  *    buffer. Fence/IRQ bookkeeping is done by the command processor after
  *    `done`.
  *
  * Exactly one workgroup is in flight at a time, and the engine holds the
  * launch channel until it is accepted. The command processor owns the overall
  * watchdog; `abort` drops the engine back to idle when that watchdog (or a
  * descriptor fault) stops the command stream.
  */
class DrawEngine(c: AuroraConfig) extends Module {
  require(c.addrBits >= 32 && c.addrBits < 64, "address width must fit a 32-bit code address")

  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new DrawRequest(c)))
    val abort = Input(Bool())
    val busy = Output(Bool())
    val done = Output(Bool())
    val fault = Output(Bool())
    val faultCode = Output(UInt(8.W))
    /** G7.6b: CU first-fault evidence for the last faulted launch. */
    val faultPc = Output(UInt(32.W))
    val faultLane = Output(UInt(6.W))
    val faultWarp = Output(UInt(4.W))
    val faultAddr = Output(UInt(64.W))
    val faultAccess = Output(UInt(2.W))
    val fragCount = Output(UInt(32.W))
    /** A5d.2: the engine is executing the fixed-function graphics stages
      * (rasterizer, early-Z or ROP) and no longer owns the CU launch stream.
      * The command processor can let an independent compute engine make
      * progress while this DrawEngine completes the DRAW on its own. */
    val fixed = Output(Bool())

    /** G7.7: a workgroup completed and at least one more is pending. The CP
      * may stop the grid at this boundary; `cursor` is the next WG index plus
      * the engine phase needed to resume the command without re-decoding it.
      * Nothing is saved inside a workgroup: `boundary` is only asserted after
      * the completion of one WG and before the next launch.
      */
    val boundary = Output(Bool())
    val cursor = Output(new DrawEngineCursor)
    /** G7.4c scoped mid-DRAW graphics checkpoint: stop at the vertex/raster
      * (or early-Z) to fragment stage boundary before launching FS. */
    val preemptReq = Input(Bool())
    val gfxBoundary = Output(Bool())

    val launch = Decoupled(new KernelLaunch(c))
    val wgDone = Flipped(Decoupled(new WgDone))
    val raster = new RasterCtl(c)
    val rop = new RopCtl(c)
  })

  val sIdle :: sLaunch :: sWait :: sRasterStart :: sRasterWait :: sEarlyZStart :: sEarlyZWait :: sRopStart :: sRopWait :: Nil =
    Enum(9)
  val pDispatch :: pVs :: pFs :: Nil = Enum(3)

  val state = RegInit(sIdle)
  val reqReg = Reg(new DrawRequest(c))
  val phase = RegInit(pDispatch)
  val launchIdx = RegInit(0.U(32.W))
  val launchCount = RegInit(0.U(32.W))
  val fsCount = RegInit(0.U(32.W))
  val fragCountReg = RegInit(0.U(32.W))
  val faultReg = RegInit(false.B)
  val faultCodeReg = RegInit(0.U(8.W))
  val faultPcReg = RegInit(0.U(32.W))
  val faultLaneReg = RegInit(0.U(6.W))
  val faultWarpReg = RegInit(0.U(4.W))
  val faultAddrReg = RegInit(0.U(64.W))
  val faultAccessReg = RegInit(0.U(2.W))
  val doneReg = RegInit(false.B)
  // A2f: set for the first launch of a resume that restores a mid-WG
  // checkpoint, cleared once the launch is accepted.
  val ckptRestoreLaunch = RegInit(false.B)

  io.busy := state =/= sIdle
  io.done := doneReg
  io.fault := faultReg
  io.faultCode := faultCodeReg
  io.faultPc := faultPcReg
  io.faultLane := faultLaneReg
  io.faultWarp := faultWarpReg
  io.faultAddr := faultAddrReg
  io.faultAccess := faultAccessReg
  io.fragCount := fragCountReg
  io.fixed := state === sRasterStart || state === sRasterWait ||
    state === sEarlyZStart || state === sEarlyZWait ||
    state === sRopStart || state === sRopWait

  // G7.7 boundary/cursor: visible every cycle, but `boundary` only pulses on
  // the completion of a non-final WG. The CP samples it in its launch-wait
  // state and aborts the engine only after latching the cursor.
  val wgMatch = io.wgDone.valid &&
    io.wgDone.bits.wgId === (launchIdx - 1.U)
  val boundaryNow = state === sWait && wgMatch && !io.wgDone.bits.fault &&
    launchIdx =/= launchCount
  io.boundary := boundaryNow
  io.cursor.idx := launchIdx
  io.cursor.phase := phase
  io.cursor.launchCount := launchCount
  io.cursor.fragCount := fragCountReg

  io.req.ready := state === sIdle && !io.abort

  // ------------------------------------------------------------- launch port
  io.launch.valid := state === sLaunch
  io.launch.bits.codeAddr := Mux(phase === pFs, reqReg.fsCodeAddr, reqReg.codeAddr)
  io.launch.bits.constAddr := Mux(phase === pFs, reqReg.fsConstAddr, reqReg.constAddr)
  io.launch.bits.wgId := launchIdx
  io.launch.bits.gridDim := Mux(phase === pFs, fsCount(15, 0), reqReg.gridDim)
  io.launch.bits.blockDim := Mux(phase === pFs, 32.U(10.W), reqReg.blockDim)
  // The dispatch / vertex stage carries the descriptor's 3-D shape; the
  // derived fragment stage stays the legacy 1-D grid of 32-thread blocks.
  io.launch.bits.gridX := Mux(phase === pFs, fsCount(15, 0), reqReg.gridX)
  io.launch.bits.gridY := Mux(phase === pFs, 1.U(16.W), reqReg.gridY)
  io.launch.bits.gridZ := Mux(phase === pFs, 1.U(16.W), reqReg.gridZ)
  io.launch.bits.blockX := Mux(phase === pFs, 32.U(10.W), reqReg.blockX)
  io.launch.bits.blockY := Mux(phase === pFs, 1.U(10.W), reqReg.blockY)
  io.launch.bits.blockZ := Mux(phase === pFs, 1.U(10.W), reqReg.blockZ)
  io.launch.bits.entryPc := Mux(phase === pFs, reqReg.fsEntryPc, reqReg.entryPc)
  val launchKind = Mux(phase === pDispatch, 1.U(2.W),
    Mux(phase === pVs, 2.U(2.W), 3.U(2.W)))
  io.launch.bits.checkpointRestore :=
    Cat(launchKind, ckptRestoreLaunch && phase === pDispatch)

  io.wgDone.ready := state === sWait

  // ------------------------------------------------------------ raster port
  io.raster.start := (state === sRasterStart) && !io.raster.busy
  io.raster.vertexBase := reqReg.vertexBase
  io.raster.triCount := reqReg.triCount
  io.raster.fragBase := reqReg.fragBase
  io.raster.countAddr := reqReg.countAddr
  io.raster.widthIn := reqReg.widthIn
  io.raster.heightIn := reqReg.heightIn

  // ---------------------------------------------------------------- ROP port
  io.rop.start := ((state === sEarlyZStart) || (state === sRopStart)) &&
    !io.rop.busy
  io.rop.fragBase := reqReg.fragBase
  io.rop.colorBase := reqReg.colorBase
  io.rop.depthBase := reqReg.depthBase
  io.rop.fragCount := fragCountReg
  io.rop.widthIn := reqReg.widthIn
  io.rop.heightIn := reqReg.heightIn
  io.rop.depthEnable := reqReg.ropDepthEnable
  io.rop.depthWrite := reqReg.ropDepthWrite
  io.rop.depthFunc := reqReg.ropDepthFunc
  io.rop.blendMode := reqReg.ropBlendMode
  io.rop.writeMask := reqReg.ropWriteMask
  io.rop.earlyZ := state === sEarlyZStart
  io.rop.countOut := Mux(state === sEarlyZStart, reqReg.countAddr, 0.U)
  // Only the final (late) ROP owns the occlusion counter; the early-Z
  // depth-test-only pass must never advance it.
  io.rop.queryAddr := Mux(state === sEarlyZStart, 0.U, reqReg.queryAddr)

  // The bounded early-Z pass here is the CP DRAW path, which is always 1x
  // with stencil disabled (the host/ICD ROP path supports 1x/4x/8x per-sample
  // early-Z and Hi-Z). The DRAW descriptor carries a 3-bit Vulkan compare
  // (0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER, 4 GREATER, 5 GEQUAL, 6 EQUAL,
  // 7 NOTEQUAL). Early-Z is only correct for the monotone compares: an
  // earlier fragment in the same draw can make a later EQUAL/NOTEQUAL
  // fragment pass, so rejecting it before shading would change the image.
  // NEVER would shade nothing; the host ROP rejects these loudly as well.
  val earlyZEligible: Bool = reqReg.ropDepthEnable &&
    reqReg.ropDepthFunc =/= 3.U &&
    reqReg.ropDepthFunc =/= 6.U &&
    reqReg.ropDepthFunc =/= 7.U

  // G7.4c scoped mid-DRAW graphics checkpoint boundary: after the raster
  // stage (non-early-Z) or after the early-Z pass (early-Z path), before the
  // fragment stage launches. The cursor is the fragment-stage resume point.
  val rasterN = (io.raster.fragCount + 31.U) >> 5
  val earlyZShaded = io.rop.passed
  val earlyZN = (earlyZShaded + 31.U) >> 5
  val gfxRasterBoundary = state === sRasterWait && io.raster.done &&
    io.raster.fault === 0.U && io.preemptReq && rasterN =/= 0.U &&
    !earlyZEligible
  val gfxEarlyZBoundary = state === sEarlyZWait && io.rop.done &&
    io.rop.fault === 0.U && io.preemptReq && earlyZN =/= 0.U
  val gfxBoundaryNow = gfxRasterBoundary || gfxEarlyZBoundary
  io.gfxBoundary := gfxBoundaryNow
  when(gfxRasterBoundary) {
    io.cursor.idx := 0.U
    io.cursor.phase := pFs
    io.cursor.launchCount := rasterN
    io.cursor.fragCount := io.raster.fragCount
  }.elsewhen(gfxEarlyZBoundary) {
    io.cursor.idx := 0.U
    io.cursor.phase := pFs
    io.cursor.launchCount := earlyZN
    io.cursor.fragCount := earlyZShaded
  }

  // ------------------------------------------------------------------- FSM
  doneReg := false.B

  switch(state) {
    is(sIdle) {
      when(io.req.fire) {
        val resuming = io.req.bits.resume
        reqReg := io.req.bits
        // A resumed Dispatch starts at the saved next-WG cursor; a fresh
        // command always starts at zero. Only the opaque descriptor state is
        // restored, never a partially executed workgroup.
        launchIdx := Mux(resuming, io.req.bits.startIdx, 0.U)
        fragCountReg := Mux(resuming, io.req.bits.startFragCount, 0.U)
        faultReg := false.B
        faultCodeReg := 0.U
        faultPcReg := 0.U
        faultLaneReg := 0.U
        faultWarpReg := 0.U
        faultAddrReg := 0.U
        faultAccessReg := 0.U
        phase := Mux(resuming, io.req.bits.startPhase,
          Mux(io.req.bits.kind === DrawKind.Draw, pVs, pDispatch))
        launchCount := Mux(resuming, io.req.bits.startLaunchCount,
          io.req.bits.wgCount)
        ckptRestoreLaunch := resuming && io.req.bits.startCkpt
        when(Mux(resuming,
                 io.req.bits.startIdx >= io.req.bits.startLaunchCount,
                 io.req.bits.wgCount === 0.U)) {
          // Degenerate request: nothing left to launch.
          ckptRestoreLaunch := false.B
          doneReg := true.B
        }.otherwise {
          state := sLaunch
        }
      }
    }

    is(sLaunch) {
      when(io.launch.fire) {
        launchIdx := launchIdx + 1.U
        ckptRestoreLaunch := false.B
        state := sWait
      }
    }

    is(sWait) {
      // A completion must identify the workgroup this engine launched. A
      // stray WgDone is ignored rather than corrupting the sequence.
      when(io.wgDone.valid && io.wgDone.bits.wgId === (launchIdx - 1.U)) {
        when(io.wgDone.bits.fault) {
          faultReg := true.B
          faultCodeReg := Mux(io.wgDone.bits.faultCode === 0.U,
                              CpFault.Launch.U(8.W), io.wgDone.bits.faultCode)
          faultPcReg := io.wgDone.bits.faultPc
          faultLaneReg := io.wgDone.bits.faultLane
          faultWarpReg := io.wgDone.bits.faultWarp
          faultAddrReg := io.wgDone.bits.faultAddr
          faultAccessReg := io.wgDone.bits.faultAccess
          doneReg := true.B
          state := sIdle
        }.elsewhen(launchIdx === launchCount) {
          when(phase === pDispatch) {
            doneReg := true.B
            state := sIdle
          }.elsewhen(phase === pVs) {
            state := sRasterStart
          }.otherwise {
            // Fragment stage complete: run the fixed-function ROP.
            state := sRopStart
          }
        }.otherwise {
          state := sLaunch
        }
      }
    }

    is(sRasterStart) {
      when(!io.raster.busy) { state := sRasterWait }
    }

    is(sRasterWait) {
      when(io.raster.done) {
        when(io.raster.fault =/= 0.U) {
          faultReg := true.B
          faultCodeReg := Mux(io.raster.fault === 4.U,
            CpFault.GfxVm.U(8.W), CpFault.Raster.U(8.W))
          doneReg := true.B
          state := sIdle
        }.otherwise {
          val n = (io.raster.fragCount + 31.U) >> 5
          fragCountReg := io.raster.fragCount
          when(n > 65535.U) {
            faultReg := true.B
            faultCodeReg := CpFault.BadDescriptor.U(8.W)
            doneReg := true.B
            state := sIdle
          }.elsewhen(n === 0.U) {
            // Nothing to shade; the ROP completes immediately on fragCount 0.
            state := sRopStart
          }.elsewhen(earlyZEligible) {
            // Depth-test-only pass first; occluded fragments never reach FS.
            state := sEarlyZStart
          }.otherwise {
            fsCount := n
            launchCount := n
            launchIdx := 0.U
            phase := pFs
            state := sLaunch
          }
        }
      }
    }

    is(sEarlyZStart) {
      when(!io.rop.busy) { state := sEarlyZWait }
    }

    is(sEarlyZWait) {
      when(io.rop.done) {
        when(io.rop.fault =/= 0.U) {
          faultReg := true.B
          faultCodeReg := Mux(io.rop.fault === 4.U,
            CpFault.GfxVm.U(8.W), CpFault.Rop.U(8.W))
          doneReg := true.B
          state := sIdle
        }.otherwise {
          // The early-Z pass compacted the surviving records in place and
          // reports the shaded count. FS now launches only for those.
          val shaded = io.rop.passed
          val n = (shaded + 31.U) >> 5
          fragCountReg := shaded
          when(n === 0.U) {
            state := sRopStart
          }.otherwise {
            fsCount := n
            launchCount := n
            launchIdx := 0.U
            phase := pFs
            state := sLaunch
          }
        }
      }
    }

    is(sRopStart) {
      when(!io.rop.busy) { state := sRopWait }
    }

    is(sRopWait) {
      when(io.rop.done) {
        when(io.rop.fault =/= 0.U) {
          faultReg := true.B
          faultCodeReg := Mux(io.rop.fault === 4.U,
            CpFault.GfxVm.U(8.W), CpFault.Rop.U(8.W))
        }
        doneReg := true.B
        state := sIdle
      }
    }
  }

  when(io.abort) {
    state := sIdle
    doneReg := false.B
    faultReg := false.B
    faultCodeReg := 0.U
    faultPcReg := 0.U
    faultLaneReg := 0.U
    faultWarpReg := 0.U
    faultAddrReg := 0.U
    faultAccessReg := 0.U
    launchIdx := 0.U
    ckptRestoreLaunch := false.B
  }
}
