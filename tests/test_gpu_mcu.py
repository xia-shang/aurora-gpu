#!/usr/bin/env python3
"""Static checks for the GPU firmware processor (GPU MCU) integration.

These run without sbt/Verilator/gem5 and are part of the normal Python suite:

  * the PicoRV32 core is a pinned submodule with the upstream URL and ISC
    license (no vendored core source),
  * the host MCU window offsets agree between the Chisel CSR map
    (Host.scala) and the firmware ABI header (sw/gpu-fw/gpu_mcu.h),
  * the firmware source/build script and the design doc are present.
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST_SCALA = os.path.join(ROOT, "hw", "src", "main", "scala", "aurora", "Host.scala")
FW_HEADER = os.path.join(ROOT, "sw", "gpu-fw", "gpu_mcu.h")
GITMODULES = os.path.join(ROOT, ".gitmodules")
PICO_DIR = os.path.join(ROOT, "thirdparty", "picorv32")
DOC = os.path.join(ROOT, "docs", "11-gpu-mcu.md")
GPU_MCU = os.path.join(ROOT, "hw", "src", "main", "scala", "aurora", "GpuMcu.scala")
SIM = os.path.join(ROOT, "sim", "main.cpp")


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class TestPicoRV32Pin(unittest.TestCase):
    def test_submodule_url(self):
        text = read(GITMODULES)
        m = re.search(
            r'\[submodule "thirdparty/picorv32"\]\s*\n\s*path = .*?\n\s*url = (\S+)',
            text,
        )
        self.assertIsNotNone(m, "thirdparty/picorv32 submodule missing")
        # The G0 baseline pins the private full-history mirror; accept the
        # upstream URL too so a checkout that predates the mirror pin passes.
        self.assertIn(m.group(1), (
            "https://github.com/YosysHQ/picorv32.git",
            "https://github.com/xia-shang/aurora-picorv32.git",
        ))

    def test_no_vendored_core(self):
        if not os.path.isdir(PICO_DIR):
            self.skipTest("picorv32 submodule not initialized")
        self.assertTrue(os.path.isfile(os.path.join(PICO_DIR, "picorv32.v")))
        # The submodule is a git checkout, not a copied file in the parent.
        git = subprocess.run(
            ["git", "-C", PICO_DIR, "rev-parse", "HEAD"],
            capture_output=True, text=True,
        )
        self.assertEqual(git.returncode, 0, "thirdparty/picorv32 is not a git checkout")
        self.assertRegex(git.stdout.strip(), r"^[0-9a-f]{40}$")

    def test_isc_license(self):
        if not os.path.isdir(PICO_DIR):
            self.skipTest("picorv32 submodule not initialized")
        copying = read(os.path.join(PICO_DIR, "COPYING"))
        self.assertIn("ISC License", copying)


class TestHostMcpWindow(unittest.TestCase):
    """The host window is the contract between RTL, firmware and gem5."""

    NAMES = [
        "CTL", "STATUS", "HEARTBEAT", "MBOX_IN", "MBOX_IN_CTL",
        "MBOX_OUT", "MBOX_OUT_CTL", "IRQ_STATUS", "IRQ_MASK", "RAM_ADDR",
        "RAM_DATA", "RAM_WE", "MEM_BASE_LO", "MEM_BASE_HI", "CONTEXT",
        "PREEMPT",
    ]

    def test_rtl_offsets(self):
        text = read(HOST_SCALA)
        values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (MCU_\w+) = (0x[0-9a-fA-F]+)", text
            )
        }
        for name in self.NAMES:
            key = "MCU_" + name
            self.assertIn(key, values, f"{key} missing from Host.scala")
        # The window is contiguous, 4 bytes per register, and ends at 0x300.
        base = values["MCU_CTL"]
        self.assertEqual(base, 0x02C0)
        for i, name in enumerate(self.NAMES):
            self.assertEqual(values["MCU_" + name], base + 4 * i, name)
        self.assertEqual(values["MCU_END"], base + 4 * len(self.NAMES))
        self.assertEqual(values["MCU_END"], 0x0300)

    def test_firmware_header_offsets(self):
        text = read(FW_HEADER)
        values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"#define\s+(MCU_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", text
            )
        }
        for name in self.NAMES:
            key = "MCU_HOST_" + name
            self.assertIn(key, values, f"{key} missing from gpu_mcu.h")
        base = values["MCU_HOST_CTL"]
        self.assertEqual(base, 0x02C0)
        for i, name in enumerate(self.NAMES):
            self.assertEqual(values["MCU_HOST_" + name], base + 4 * i, name)

    def test_mcu_internal_window(self):
        text = read(FW_HEADER)
        self.assertIn("#define MCU_MMIO_BASE       0x00004000u", text)
        self.assertIn("#define MCU_APERTURE_BASE   0x80000000u", text)
        self.assertIn("#define MCU_RAM_BYTES       0x00004000u", text)
        # Required command ABI entries.
        for op in ("MCU_CMD_CTX_CONFIG", "MCU_CMD_DOORBELL",
                   "MCU_CMD_FENCE_WAIT", "MCU_CMD_PREEMPT",
                   "MCU_CMD_LAUNCH", "MCU_CMD_IRQ_MODE",
                   "MCU_CMD_IRQ_STATS", "MCU_CMD_IRQ_HOLD",
                   "MCU_CMD_BOOT_INFO", "MCU_CMD_UPDATE_CHECK",
                   "MCU_CMD_SCHED_CONFIG", "MCU_CMD_SCHED_DOORBELL",
                   "MCU_CMD_SCHED_PREEMPT", "MCU_CMD_SCHED_QUERY",
                   "MCU_CMD_SCHED_RESET", "MCU_CMD_SCHED_MODE",
                   "MCU_CMD_SCHED_STATUS", "MCU_CMD_SCHED_RESUME",
                   "MCU_CMD_SCHED_QUANTUM",
                   "MCU_CMD_PWR_CTL", "MCU_CMD_PWR_STATUS",
                   "MCU_CMD_SVC_BOOT_INFO", "MCU_CMD_SVC_UPDATE_CHECK"):
            self.assertIn("#define " + op, text)

    def test_mcu_ext_window(self):
        """G7.4 idle/IRQ evidence window agrees between RTL and firmware."""
        rtl = read(GPU_MCU)
        rtl_values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (PWR_\w+|IRQ_STATS[01]|IRQ_ORDER|BOOT_INFO) = (0x[0-9a-fA-F]+)",
                rtl,
            )
        }
        # The window constants live in Host.scala; check them there.
        hosts = read(HOST_SCALA)
        ext = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (MCU_EXT_\w+) = (0x[0-9a-fA-F]+)", hosts
            )
        }
        self.assertIn("MCU_EXT_IDLE_CTL", ext)
        self.assertIn("MCU_EXT_BOOT_INFO", ext)
        self.assertLess(ext["MCU_EXT_IDLE_CTL"], ext["MCU_EXT_END"])
        self.assertEqual(ext["MCU_EXT_IDLE_CTL"], 0x1520)
        hdr = read(FW_HEADER)
        hdr_ext = {
            name: int(value, 16)
            for name, value in re.findall(
                r"#define\s+(MCU_HOST_EXT_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        for name, value in hdr_ext.items():
            key = name.replace("MCU_HOST_", "MCU_", 1)
            self.assertIn(key, ext, f"{key} missing from Host.scala")
            self.assertEqual(ext[key], value, f"{key} offset mismatch")
        # Firmware-visible power/IRQ registers must match the RTL MMIO map.
        for name, value in rtl_values.items():
            key = "MCU_REG_" + name
            self.assertIn("#define " + key, hdr, f"{key} missing from gpu_mcu.h")
            self.assertEqual(
                int(re.search(
                    r"#define\s+" + key + r"\s+(0x[0-9a-fA-F]+)u", hdr
                ).group(1), 16),
                value, f"{key} offset mismatch")


class TestA2bWindows(unittest.TestCase):
    def test_a2b_host_and_mmio_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (A2B_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_a2b = {
            name: value
            for name, value in re.findall(
                r"#define\s+(A2B_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        for name, value in hdr_a2b.items():
            key = name.replace("A2B_HOST_", "A2B_", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        rtl = read(GPU_MCU)
        rtl_regs = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val ((?:CYCLE_COUNT|DOORBELL_\w+|A2B_\w+)) = (0x[0-9a-fA-F]+)",
                rtl,
            )
        }
        for name, value in rtl_regs.items():
            if name.startswith("DOORBELL_"):
                continue  # host doorbell names live in the host A2B block
            key = "MCU_REG_" + name
            m = re.search(
                r"#define\s+" + key + r"\s+(0x[0-9a-fA-F]+)u", hdr
            )
            self.assertIsNotNone(m, f"{key} missing from gpu_mcu.h")
            self.assertEqual(int(m.group(1), 16), value, key)
        for name in ("CYCLE_COUNT", "DOORBELL_PENDING", "DOORBELL_SEL",
                     "DOORBELL_INFO", "DOORBELL_ACK"):
            key = "MCU_REG_" + name
            self.assertIn("#define " + key, hdr, key)


class TestA2cWindows(unittest.TestCase):
    def test_a2c_host_and_mmio_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (A2C_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_host = {
            name: value
            for name, value in re.findall(
                r"#define\s+(A2C_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(host_regs)
        for name, value in hdr_host.items():
            key = name.replace("A2C_HOST_", "A2C_", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        rtl = read(GPU_MCU)
        mmio = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (PKT_\w+|BOOT_\w+) = (0x[0-9a-fA-F]+)", rtl
            )
        }
        for name in ("PKT_JOBS", "PKT_BUILT", "PKT_HEAD", "PKT_FENCE",
                     "BOOT_SLOT0", "BOOT_SLOT1", "BOOT_ROLLBACK_CTR",
                     "BOOT_ROLLBACK_COUNT", "BOOT_LAST_STATUS", "BOOT_COUNT"):
            self.assertIn(name, mmio, name)
            key = "MCU_REG_" + name
            m = re.search(
                r"#define\s+" + key + r"\s+(0x[0-9a-fA-F]+)u", hdr
            )
            self.assertIsNotNone(m, f"{key} missing from gpu_mcu.h")
            self.assertEqual(int(m.group(1), 16), mmio[name], key)
        self.assertIn("MCU_MMIO_BYTES      0x00000400u", hdr)
        for op in ("MCU_CMD_PKT_JOB", "MCU_CMD_SVC_BOOT_ROLLBACK",
                   "MCU_UPD_BAD_HASH", "MCU_UPD_BAD_VERSION",
                   "MCU_CMD_SVC_UPDATE_PREPARE",
                   "MCU_CMD_SVC_UPDATE_PAYLOAD",
                   "MCU_CMD_SVC_UPDATE_VERIFY",
                   "MCU_CMD_SVC_UPDATE_COMMIT",
                   "MCU_CMD_SVC_UPDATE_ACTIVATE",
                   "MCU_UPD_INCOMPLETE", "MCU_UPD_UNVERIFIED",
                   "MCU_UPD_UNCOMMITTED", "MCU_UPD_RECOVERED",
                   "MCU_UPD_NOT_READY", "MCU_BOOT_F_PHASE_MASK",
                   "MCU_BOOT_F_PREPARED", "MCU_BOOT_F_PAYLOAD",
                   "MCU_BOOT_F_VERIFIED", "MCU_BOOT_F_COMMITTED"):
            self.assertIn("#define " + op, hdr)


class TestA2dWindows(unittest.TestCase):
    def test_a2d_host_and_mmio_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (A2D_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_host = {
            name: value
            for name, value in re.findall(
                r"#define\s+(A2D_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(host_regs)
        for name, value in hdr_host.items():
            key = name.replace("A2D_HOST_", "A2D_", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        rtl = read(GPU_MCU)
        mmio = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (PERSIST_\w+|CQ_\w+) = (0x[0-9a-fA-F]+)", rtl
            )
        }
        for name in ("PERSIST_CTL", "PERSIST_GSTATE", "PERSIST_QUANTUM",
                     "PERSIST_STATUS", "PERSIST_WIPE_COUNT",
                     "PERSIST_SLOT_BASE", "CQ_BASE_LO", "CQ_LAST_RECORD",
                     "PERSIST_RESTORED", "PERSIST_RESTORE_FAULTS",
                     "PERSIST_LAST_FAULT"):
            self.assertIn(name, mmio, name)
            key = "MCU_REG_" + name
            m = re.search(
                r"#define\s+" + key + r"\s+(0x[0-9a-fA-F]+)u", hdr
            )
            self.assertIsNotNone(m, f"{key} missing from gpu_mcu.h")
            self.assertEqual(int(m.group(1), 16), mmio[name], key)
        for tok in ("MCU_CMD_SCHED_PERSIST", "MCU_CMD_CQ_CONFIG",
                    "KCMD_OP_CQ_CONFIG", "KCMD_ERR_CQ",
                    "MCU_CQ_MAGIC", "MCU_PERSIST_META_VALID",
                    "MCU_PERSIST_SLOT_STRIDE"):
            self.assertIn("#define " + tok, hdr, tok)
        # The top-level MCU host-window decoder must route the A2d window.
        top = read(os.path.join(ROOT, "hw", "src", "main", "scala", "aurora",
                                "AuroraTop.scala"))
        sel = top[top.index("val mcuSel ="):top.index("mcu.io.host.valid")]
        self.assertIn("HostRegs.A2D_BASE", sel)
        self.assertIn("HostRegs.A2D_END", sel)


class TestG74ServiceSplit(unittest.TestCase):
    def test_g74_host_and_header_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (G74_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_host = {
            name: value
            for name, value in re.findall(
                r"#define\s+(MCU_HOST_G74_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(host_regs)
        self.assertTrue(hdr_host)
        for name, value in hdr_host.items():
            key = name.replace("MCU_HOST_", "", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        for op in ("MCU_CMD_SVC_CLAIM", "MCU_CMD_SVC_AUTH",
                   "MCU_CMD_SVC_RELEASE", "MCU_CMD_SVC_QUERY",
                   "MCU_CMD_SVC_CLEAR", "MCU_SVC_ERR_AUTH",
                   "MCU_SVC_ERR_OWNER", "MCU_SVC_ERR_LOCKED"):
            self.assertIn("#define " + op, hdr, op)
        self.assertIn("#define MCU_HOST_G74_CAP            0x2780u", hdr)
        self.assertIn("#define MCU_HOST_G74_END            0x27e0u", hdr)
        self.assertIn("#define MCU_G74_CAP_VALUE           0x0008A201u", hdr)

    def test_g75b_live_update_protocol_contract(self):
        # The G7.5b protocol adds no host MMIO window: it reuses the A2c boot
        # slot/floor registers, existing SEC service opcodes 0x63..0x67 and
        # the G74 front-end evidence. Check the firmware/RTL/script contract.
        hdr = read(FW_HEADER)
        for name in ("MCU_CMD_SVC_UPDATE_PREPARE",
                     "MCU_CMD_SVC_UPDATE_PAYLOAD",
                     "MCU_CMD_SVC_UPDATE_VERIFY",
                     "MCU_CMD_SVC_UPDATE_COMMIT",
                     "MCU_CMD_SVC_UPDATE_ACTIVATE",
                     "MCU_UPD_INCOMPLETE", "MCU_UPD_UNVERIFIED",
                     "MCU_UPD_UNCOMMITTED", "MCU_UPD_RECOVERED",
                     "MCU_UPD_NOT_READY",
                     "MCU_BOOT_F_PHASE_MASK", "MCU_BOOT_F_COMMITTED"):
            self.assertIn("#define " + name, hdr, name)
        rtl = read(GPU_MCU)
        self.assertIn("svcInFlightOp >= 0x60.U && svcInFlightOp <= 0x6f.U",
                      rtl)
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        for tok in ("do_update_proto", "boot_check_slot", "boot_apply_slot",
                    "MCU_UPD_RECOVERED", "MCU_UPD_NOT_READY",
                    "MCU_BOOT_F_PHASE_MASK", "MCU_BOOT_F_COMMITTED"):
            self.assertIn(tok, main_c, tok)
        # Existing legacy path and exact A2C/G74 window sizes are preserved.
        self.assertIn("MCU_CMD_UPDATE_CHECK", main_c)
        self.assertIn("MCU_CMD_SVC_UPDATE_CHECK", hdr)
        hosts = read(HOST_SCALA)
        self.assertIn("val A2C_BASE = 0x17a0", hosts)
        self.assertIn("val A2C_END = 0x1850", hosts)
        self.assertIn("val G74_END = 0x27e0", hosts)
        script = os.path.join(ROOT, "tests", "run_fwpwr_sim.py")
        self.assertTrue(os.path.isfile(script), script)
        text = read(script)
        for tok in ("UPDATE_PREPARE", "UPDATE_PAYLOAD", "UPDATE_VERIFY",
                    "UPDATE_COMMIT", "UPDATE_ACTIVATE", "boot_reload",
                    "UPD_INCOMPLETE", "UPD_UNVERIFIED", "UPD_UNCOMMITTED",
                    "UPD_RECOVERED", "UPD_NOT_READY"):
            self.assertIn(tok, text, tok)

    def test_g74_rtl_decode_and_service_model(self):
        rtl = read(GPU_MCU)
        for tok in ("hostG74Sel", "g74ReadData", "svcGateReject",
                    "svcGateAccept", "svcCtlCommand", "svcRecordReject",
                    "svcRecordAccept"):
            self.assertIn(tok, rtl, tok)
        top = read(os.path.join(ROOT, "hw", "src", "main", "scala",
                                "aurora", "AuroraTop.scala"))
        sel = top[top.index("val mcuSel ="):top.index("mcu.io.host.valid")]
        self.assertIn("HostRegs.G74_BASE", sel)
        self.assertIn("HostRegs.G74_END", sel)
        sim = read(SIM)
        for token in ("MCU_CMD_SVC_CLAIM", "MCU_CMD_SVC_AUTH",
                      "MCU_CMD_SVC_RELEASE", "MCU_CMD_SVC_QUERY",
                      "MCU_CMD_SVC_CLEAR", "REG_G74_CAP",
                      "REG_G74_PM_STATE", "REG_G74_SEC_STATE"):
            self.assertIn(token, sim, token)


class TestA2eWindows(unittest.TestCase):
    def test_a2e_host_and_mmio_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (HWCQ_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_host = {
            name: value
            for name, value in re.findall(
                r"#define\s+(HWCQ_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(host_regs)
        for name, value in hdr_host.items():
            key = name.replace("HWCQ_HOST_", "HWCQ_", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        for name in ("MCU_HWCQ_BASE", "MCU_REG_HWCQ_CTL",
                     "MCU_REG_HWCQ_CMD", "MCU_REG_HWCQ_STATUS",
                     "MCU_REG_HWCQ_TAIL", "MCU_REG_HWCQ_COUNT",
                     "MCU_REG_HWCQ_SEQ", "MCU_REG_HWCQ_IRQ_STATUS",
                     "MCU_REG_HWCQ_EV_W1", "MCU_REG_HWCQ_EV_SUBMIT",
                     "MCU_HWCQ_STATUS_ENABLED", "MCU_HWCQ_STATUS_EVENT_DONE",
                     "MCU_HWCQ_ERR_DMA"):
            self.assertIn("#define " + name, hdr, name)
        # The push side must be at 0x5000 absolute (MCU_MMIO offset 0x1000)
        # and the top-level decoder must route the new host window.
        rtl = read(GPU_MCU)
        self.assertIn("isHwcq", rtl)
        self.assertIn("0x5000.U(32.W)", rtl)
        self.assertIn("0x5100.U(32.W)", rtl)
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        for tok in ("hw_cq_write_record", "MCU_REG_HWCQ_STATUS",
                    "MCU_REG_HWCQ_EV_SUBMIT"):
            self.assertIn(tok, main_c, tok)
        top = read(os.path.join(ROOT, "hw", "src", "main", "scala", "aurora",
                                "AuroraTop.scala"))
        sel = top[top.index("val mcuSel ="):top.index("mcu.io.host.valid")]
        self.assertIn("HostRegs.HWCQ_BASE", sel)
        self.assertIn("HostRegs.HWCQ_END", sel)


class TestA2gWindows(unittest.TestCase):
    def test_a2g_event_queue_host_and_mmio_offsets_match(self):
        hosts = read(HOST_SCALA)
        host_regs = dict(re.findall(
            r"val (EVQ_\w+) = (0x[0-9a-fA-F]+)", hosts))
        hdr = read(FW_HEADER)
        hdr_host = {
            name: value
            for name, value in re.findall(
                r"#define\s+(EVQ_HOST_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(host_regs)
        self.assertTrue(hdr_host)
        for name, value in hdr_host.items():
            key = name.replace("EVQ_HOST_", "EVQ_", 1)
            self.assertIn(key, host_regs, f"{key} missing from Host.scala")
            self.assertEqual(int(host_regs[key], 16), int(value, 16), key)
        for name in ("MCU_HWCQ_STATUS_FULL", "MCU_HWCQ_ERR_FULL"):
            self.assertIn("#define " + name, hdr, name)
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        for tok in ("MCU_HWCQ_STATUS_FULL", "hw_cq_wait_drain",
                    "MCU_REG_HWCQ_EV_SUBMIT"):
            self.assertIn(tok, main_c, tok)
        top = read(os.path.join(ROOT, "hw", "src", "main", "scala", "aurora",
                                "AuroraTop.scala"))
        sel = top[top.index("val mcuSel ="):top.index("mcu.io.host.valid")]
        self.assertIn("HostRegs.EVQ_BASE", sel)
        self.assertIn("HostRegs.EVQ_END", sel)
        rtl = read(GPU_MCU)
        self.assertIn("evqReadData", rtl)
        self.assertIn("hwCqFifoW1", rtl)


class TestFirmwareSources(unittest.TestCase):
    def test_firmware_files(self):
        for path in ("link.ld", "start.S", "main.c", "gpu_mcu.h"):
            self.assertTrue(
                os.path.isfile(os.path.join(ROOT, "sw", "gpu-fw", path)), path
            )
        script = os.path.join(ROOT, "scripts", "build_gpu_fw.sh")
        self.assertTrue(os.path.isfile(script))
        self.assertTrue(os.access(script, os.X_OK), "build_gpu_fw.sh not executable")

    def test_firmware_has_scheduler(self):
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        for token in ("program_cp", "context_switch", "do_preempt",
                      "MCU_REG_CP_RING_TAIL", "MCU_REG_CP_FENCE_ACK_LO",
                      "submit_dispatch", "MCU_APERTURE(LAUNCH_DESC_ADDR",
                      "sched_tick", "sched_dispatch", "struct hw_queue",
                      "MCU_CMD_SCHED_CONFIG", "MCU_CMD_SCHED_QUERY",
                      "MCU_REG_CP_CTX_PREEMPT_STATUS",
                      "SR_QSTATE_E", "MCU_REG_CYCLE_COUNT",
                      "MCU_REG_DOORBELL_PENDING", "MCU_REG_DOORBELL_INFO",
                      "MCU_REG_DOORBELL_ACK", "doorbell_service",
                      "sched_quantum", "MCU_CMD_SCHED_QUANTUM",
                      "MCU_REG_A2B_SCHED_QUANTUM"):
            self.assertIn(token, main_c)
        for token in ("sha256", "pkt_job_cmd", "MCU_CMD_PKT_JOB",
                      "MCU_PKT_KIND_DISPATCH", "MCU_PKT_KIND_DRAW",
                      "MCU_PKT_KIND_COPY", "MCU_PKT_KIND_FILL",
                      "MCU_PKT_COPY_MODE_LIST",
                      "boot_start", "MCU_CMD_SVC_BOOT_ROLLBACK",
                      "MCU_BOOT_F_PENDING", "MCU_UPD_BAD_HASH",
                      "MCU_UPD_BAD_VERSION", "PKT_BUILT_E",
                      "MCU_REG_BOOT_ROLLBACK_CTR", "persist_save_q",
                      "persist_restore", "cq_write_record",
                      "MCU_CMD_SCHED_PERSIST", "MCU_CMD_CQ_CONFIG",
                      "MCU_REG_PERSIST_SLOT_BASE", "KCMD_OP_CQ_CONFIG"):
            self.assertIn(token, main_c)

    def test_firmware_nested_irq_and_idle(self):
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        for token in ("irq_service_nested", "irq_nest_max",
                      "MCU_REG_PWR_STATE", "MCU_REG_PWR_CTL",
                      "MCU_CMD_IRQ_HOLD", "MCU_CMD_UPDATE_CHECK"):
            self.assertIn(token, main_c)
        start_s = read(os.path.join(ROOT, "sw", "gpu-fw", "start.S"))
        # Nested delivery needs the q0..q3 return/EOI state saved and restored.
        self.assertIn("getq t0, q0", start_s)
        self.assertIn("setq q0, t0", start_s)
        self.assertIn("addi    sp, sp, -80", start_s)

    def test_firmware_consumes_command_before_handling(self):
        """The shared valid bit must be cleared before the reply is produced.

        MBOX_IN_ACK is a W1P clear shared with the host.  If the firmware acks
        after respond(), a host that has seen the reply can post its next
        command before the late ack arrives and lose that command.
        """
        main_c = read(os.path.join(ROOT, "sw", "gpu-fw", "main.c"))
        ack = main_c.index("MCU_MMIO(MCU_REG_MBOX_IN_ACK) = 1;")
        handle = main_c.index("handle_command(ctl);")
        self.assertLess(ack, handle, "firmware must ack the command before handling it")

    def test_aperture_requests_are_line_aligned(self):
        """The aperture must translate the exact IOVA but issue a line address.

        The IOMMU fault address is the word IOVA, so the request handed to the
        IOMMU must keep the low offset bits; the physical request that reaches
        the arbiter must be aligned down to the 64-byte line.
        """
        text = read(GPU_MCU)
        self.assertIn("extAddr(27, 0)", text)
        self.assertIn("extPaddr(c.addrBits - 1, 6)", text)
        self.assertIn("extPaddrLine", text)

    def test_mcu_test_is_complete(self):
        sim = read(SIM)
        self.assertNotIn("CP/context stages WIP", sim)
        for stage in (
            "mcu-mailbox-echo", "mcu-mailbox-heartbeat",
            "mcu-mem-aperture", "mcu-iommu-selftest", "mcu-iommu-status",
            "mcu-iommu-remap", "mcu-iommu-remap-ro",
            "mcu-iommu-fault-read", "mcu-iommu-fault-status",
            "mcu-iommu-fault-addr", "mcu-iommu-clear", "mcu-iommu-cleared",
            "mcu-ctx-config", "mcu-cp-doorbell",
            "mcu-cp-fence", "mcu-cp-head", "mcu-cp-timestamp",
            "mcu-preempt", "mcu-preempt-hook", "mcu-context-restore",
            "mcu-ring2-fence", "mcu-dispatch-launch", "mcu-dispatch-output",
            "mcu-irq-armed", "mcu-irq-ping", "mcu-irq-count",
            "mcu-irq-nested-hold", "mcu-irq-nested-ping",
            "mcu-irq-nest-max", "mcu-irq-lost",
            "mcu-idle-enter", "mcu-idle-wake-ping",
            "mcu-idle-wake-doorbell", "mcu-idle-latency",
            "mcu-boot-info", "mcu-update-good",
            "mcu-a2c-pkt-control-job", "mcu-a2c-pkt-dispatch-done",
            "mcu-a2c-boot-pending", "mcu-a2c-update-applied",
            "mcu-a2c-explicit-rollback", "mcu-a2c-downgrade-rejected",
            "mcu-a2c-bad-payload", "mcu-a2c-boot-rollback",
            "mcu-a2c-recovery-update", "mcu-a2c-recovery-ping",
            "mcu-a2d-cq-config", "mcu-a2d-cq-record-complete",
            "mcu-a2d-cq-record-fault", "mcu-a2d-cq-record-preempt",
            "mcu-a2d-persist-restore", "mcu-a2d-rearm-done",
            "mcu-a2d-persist-wipe", "mcu-a2d-host-wipe",
            "mcu-a2d-inflight-fault", "mcu-a2d-final-ping",
            "mcu-g74-init", "mcu-svc-claim-pm",
            "mcu-svc-claim-locked", "mcu-svc-pm-unauth",
            "mcu-svc-sec-unauth", "mcu-svc-auth-pm",
            "mcu-svc-pm-oneshot", "mcu-svc-sec-fail",
            "mcu-svc-clear-sec", "mcu-svc-clear-pm",
            "mcu-svc-reset-clear", "mcu-svc-open-after-reset",
        ):
            self.assertIn(f'"{stage}"', sim)

    def test_iommu_offsets(self):
        """The MCU IOMMU MMIO map agrees between RTL and firmware ABI."""
        rtl = read(GPU_MCU)
        rtl_values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (IOMMU_\w+) = (0x[0-9a-fA-F]+)", rtl
            )
        }
        hdr = read(FW_HEADER)
        hdr_values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"#define\s+(MCU_REG_IOMMU_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(rtl_values, "GpuMcu has no IOMMU MMIO registers")
        for name, value in rtl_values.items():
            key = "MCU_REG_" + name
            self.assertIn(key, hdr_values, f"{key} missing from gpu_mcu.h")
            self.assertEqual(hdr_values[key], value, f"{key} offset mismatch")
        # The block is contiguous, 4 bytes per register.
        offsets = sorted(rtl_values.values())
        self.assertEqual(offsets[0], 0xA4)
        self.assertEqual(offsets, [0xA4 + 4 * i for i in range(len(offsets))])
        # The two firmware commands are part of the same ABI.
        for op in ("MCU_CMD_IOMMU_REG", "MCU_CMD_IOMMU_CLEAR"):
            self.assertIn("#define " + op, hdr)

    def test_scheduler_ext_offsets(self):
        """A2 extended MCU MMIO and host evidence offsets agree."""
        rtl = read(GPU_MCU)
        rtl_values = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (CP_CTX_RING_MODE|CP_CTX_PREEMPT_STATUS|"
                r"CP_CTX_PREEMPT_CYCLES|CP_CTX_RESUME|CP_CTX_WG_PROGRESS|"
                r"CP_CTX_SAVED_WG|SCHED_STATE|SCHED_SUBMITS|"
                r"SCHED_DISPATCHES|SCHED_COMPLETIONS|SCHED_PREEMPTIONS|"
                r"SCHED_FAULTS|SCHED_QSTATE|SCHED_ORDER|SCHED_CP_IRQS|"
                r"SCHED_LAST_FAULT|SCHED_PREEMPT_INFO|"
                r"SCHED_PREEMPT_CYCLES) = (0x[0-9a-fA-F]+)", rtl)
        }
        # Only the extended McuMmio object uses these scheduler names; the old
        # LEGACY_SCRATCH was renamed out of the way.
        self.assertIn("SCHED_STATE", rtl_values)
        self.assertEqual(rtl_values["CP_CTX_RING_MODE"], 0x100)
        self.assertEqual(rtl_values["SCHED_STATE"], 0x120)
        self.assertEqual(rtl_values["SCHED_PREEMPT_CYCLES"], 0x14c)
        hdr = read(FW_HEADER)
        for name in rtl_values:
            key = "MCU_REG_" + name
            self.assertIn("#define " + key, hdr, f"{key} missing")
        hosts = read(HOST_SCALA)
        ext = {
            name: int(value, 16)
            for name, value in re.findall(
                r"val (MCU_SCHED_\w+) = (0x[0-9a-fA-F]+)", hosts)
        }
        for name in ("MCU_SCHED_BASE", "MCU_SCHED_STATE",
                     "MCU_SCHED_PREEMPT_CYCLES", "MCU_SCHED_END"):
            self.assertIn(name, ext)
        self.assertEqual(ext["MCU_SCHED_BASE"], 0x1680)

    def test_doc_present(self):
        self.assertTrue(os.path.isfile(DOC))
        text = read(DOC)
        for token in ("PicoRV32", "ISC", "0x02c0", "Context descriptor",
                      "limitations", "nested", "idle", "0x1520",
                      "queue scheduler", "0x1680"):
            self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()
