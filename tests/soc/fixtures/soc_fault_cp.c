/* SoC V2 matrix row: scripted CP ring/descriptor/CU/CP-VM faults + recovery.
 *
 * Each stage deliberately drives a supported fault path and checks the
 * architecture-visible fault code, per-context first-fault evidence, CU
 * window, and CP-VM walker record.  Recovery is either in-place repair plus
 * clearFault at the saved head, or explicit per-context reset, followed by a
 * clean legacy vecadd rerun.  All waits are bounded polls. */
#include "soc_fw_common.h"
#include "vecadd_kernel.h"
#include "cp_fault_kernel.h"

#define R_CP_CTX_SEL 0x1350u
#define R_CP_CTX_ENABLE 0x1354u
#define R_CP_CTX_BASE_LO 0x1358u
#define R_CP_CTX_BASE_HI 0x135cu
#define R_CP_CTX_SIZE 0x1360u
#define R_CP_CTX_TAIL 0x1364u
#define R_CP_CTX_HEAD 0x1368u
#define R_CP_CTX_FENCE_SEQ_LO 0x136cu
#define R_CP_CTX_FENCE_SEQ_HI 0x1370u
#define R_CP_CTX_FENCE_ACK_LO 0x1374u
#define R_CP_CTX_FENCE_ACK_HI 0x1378u
#define R_CP_CTX_IRQ_STATUS 0x137cu
#define R_CP_CTX_IRQ_MASK 0x1380u
#define R_CP_CTX_FAULT 0x1384u
#define R_CP_CTX_STATUS 0x1388u
#define R_CP_CTX_CLEAR_FAULT 0x138cu
#define R_CP_CTX_IRQ_CLEAR 0x1390u
#define R_CP_CTX_RESET 0x1394u
#define R_CP_CTX_PRIORITY 0x1398u
#define R_CP_CTX_PREEMPT 0x139cu
#define R_CP_CTX_COUNT 0x13a8u
#define R_CP_CTX_WATCHDOG 0x13ecu
#define R_CP_CTX_PT_ENABLE 0x13b0u
#define R_CP_CTX_PT_SATP_LO 0x13b4u
#define R_CP_CTX_PT_SATP_HI 0x13b8u
#define R_CP_CTX_PT_VMID 0x13bcu
#define R_CP_CTX_FAULT_PC 0x1410u
#define R_CP_CTX_FAULT_ADDR_LO 0x1414u
#define R_CP_CTX_FAULT_ADDR_HI 0x1418u
#define R_CP_CTX_FAULT_OPCODE 0x141cu
#define R_CP_CTX_FAULT_INFO 0x1420u
#define R_CU_FAULT 0x1424u
#define R_CU_FAULT_PC 0x1428u
#define R_CU_FAULT_ADDR_LO 0x142cu
#define R_CU_FAULT_ADDR_HI 0x1430u
#define R_CP_VM_LAST_FAULT_CODE 0x1620u
#define R_CP_VM_LAST_FAULT_ADDR_LO 0x1624u
#define R_CP_VM_LAST_FAULT_ADDR_HI 0x1628u
#define R_CP_VM_FLUSH 0x162cu

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_FAULT_CODE 0x00041000u
#define GPU_ELEMS 32u
#define CP_RING_PHYS 0x00030000u
#define CP_DESC_PHYS 0x00031000u
#define CP_PT_ROOT 0x00050000u
#define CP_PT_L1 0x00051000u
#define CP_PT_L0 0x00052000u
#define CP_RING_VA 0x40000000u
#define CP_DESC_VA 0x40001000u
#define CP_PT_ASID 2u
#define CP_PT_VMID 0x30u
#define RUN1_C_COPY 0x00018000u
#define RUN2_C_COPY 0x00018100u
#define RUN3_C_COPY 0x00018200u
#define FAULT_CP_EVIDENCE_ADDR 0x00003500u

#define PTE_V 0x001u
#define PTE_R 0x002u
#define PTE_W 0x004u
#define PTE_X 0x008u
#define PTE_A 0x040u
#define PTE_D 0x080u
#define PTE_RW (PTE_V | PTE_R | PTE_W | PTE_A | PTE_D)
#define PTE_RWX (PTE_RW | PTE_X)

struct fault_obs {
    u32 code;
    u32 head;
    u32 pc;
    u32 op;
    u32 addr_lo;
    u32 addr_hi;
    u32 info;
};

static void cp_cmd(u32 base, u32 off, u32 opcode, u32 flags, u32 size,
                   u32 lo, u32 hi) {
    vu32 *p = (vu32 *)(base + off);
    p[0] = opcode;
    p[1] = flags | (size << 16);
    p[2] = lo;
    p[3] = hi;
}

static void cp_ctx_select(u32 id) {
    GPU_REG(R_CP_CTX_SEL) = id;
}

static void cp_ctx_disable(u32 id) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = 0u;
}

static void cp_ctx_config(u32 id, u32 base, u32 size, u32 seq) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = 0u;
    GPU_REG(R_CP_CTX_BASE_LO) = base;
    GPU_REG(R_CP_CTX_BASE_HI) = 0u;
    GPU_REG(R_CP_CTX_SIZE) = size;
    GPU_REG(R_CP_CTX_TAIL) = 0u;
    GPU_REG(R_CP_CTX_FENCE_SEQ_LO) = seq;
    GPU_REG(R_CP_CTX_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_CP_CTX_IRQ_MASK) = 7u;
    GPU_REG(R_CP_CTX_IRQ_CLEAR) = 1u;
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
    GPU_REG(R_CP_CTX_RESET) = 1u;
    GPU_REG(R_CP_CTX_PRIORITY) = 0u;
    GPU_REG(R_CP_CTX_PREEMPT) = 0u;
    GPU_REG(R_CP_CTX_WATCHDOG) = 0u;
    GPU_REG(R_CP_CTX_PT_ENABLE) = 0u;
}

static void cp_ctx_pt_program(u32 id, u32 root, u32 asid, u32 vmid) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_PT_SATP_LO) = root >> 12;
    GPU_REG(R_CP_CTX_PT_SATP_HI) = (8u << 28) | ((asid & 0x1ffu) << 12);
    GPU_REG(R_CP_CTX_PT_VMID) = vmid & 0xffu;
    GPU_REG(R_CP_CTX_PT_ENABLE) = 1u;
}

static void cp_ctx_doorbell(u32 id, u32 tail) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_TAIL) = tail;
}

static void cp_ctx_enable(u32 id, u32 en) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = en;
}

static void cp_ctx_clear_fault(u32 id) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
}

static void cp_dispatch_desc(u32 addr, u32 code, u32 grid, u32 block) {
    vu32 *d = (vu32 *)addr;
    d[0] = code;
    d[1] = 0u;
    d[2] = 0x400u;
    d[3] = 0u;
    d[4] = 0u;
    d[5] = 0u;
    d[6] = 0u;
    d[7] = 0u;
    d[8] = grid;
    d[9] = 1u;
    d[10] = 1u;
    d[11] = block;
    d[12] = 1u;
    d[13] = 1u;
    d[14] = 32u;
    d[15] = 0u;
}

static void cp_take_fault(u32 id, u32 limit, struct fault_obs *o) {
    u32 i;
    for (i = 0u; i < limit; ++i) {
        cp_ctx_select(id);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            o->code = GPU_REG(R_CP_CTX_FAULT);
            o->head = GPU_REG(R_CP_CTX_HEAD);
            o->pc = GPU_REG(R_CP_CTX_FAULT_PC);
            o->op = GPU_REG(R_CP_CTX_FAULT_OPCODE);
            o->addr_lo = GPU_REG(R_CP_CTX_FAULT_ADDR_LO);
            o->addr_hi = GPU_REG(R_CP_CTX_FAULT_ADDR_HI);
            o->info = GPU_REG(R_CP_CTX_FAULT_INFO);
            return;
        }
    }
    fail(id == 0u ? 0x40u : 0x41u, GPU_REG(R_CP_CTX_STATUS));
}

static void cp_wait_drain(u32 id, u32 seq, u32 head, u32 limit) {
    u32 i;
    for (i = 0u; i < limit; ++i) {
        cp_ctx_select(id);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x42u, GPU_REG(R_CP_CTX_FAULT));
        }
        if (GPU_REG(R_CP_CTX_HEAD) == head &&
            GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= seq) {
            return;
        }
    }
    fail(0x43u, GPU_REG(R_CP_CTX_STATUS));
}

static void fill_buffers(u32 a_base, u32 b_base) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i + a_base;
        B[i] = i + b_base;
        C[i] = 0xdeadbeefu;
    }
}

static u32 count_c_errors(u32 sum_offset) {
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    u32 errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        if (C[i] != ((i << 2) + sum_offset)) {
            ++errors;
        }
    }
    return errors;
}

static void save_c(u32 addr) {
    vu32 *dst = (vu32 *)addr;
    vu32 *src = (vu32 *)GPU_C;
    u32 i;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        dst[i] = src[i];
    }
}

static void pt_set(u32 table, u32 index, u64 pte) {
    vu32 *p = (vu32 *)table;
    p[index * 2u] = (u32)(pte & 0xffffffffu);
    p[index * 2u + 1u] = (u32)(pte >> 32);
}

static u64 pte_leaf(u32 pa, u32 flags) {
    return (((u64)(pa >> 12)) << 10) | (u64)flags;
}

static u64 pte_ptr(u32 pa) {
    return (((u64)(pa >> 12)) << 10) | 1ull;
}

static void pt_build(u32 ring_valid, u32 desc_valid) {
    /* Only entries touched by the CP-VM walker are initialized; the SRAM
     * powers up zeroed in the Verilator model and these pages are otherwise
     * unused by this fixture. */
    pt_set(CP_PT_ROOT, 0u, (u64)(0u << 10) | PTE_RWX);
    pt_set(CP_PT_ROOT, 1u, pte_ptr(CP_PT_L1));
    pt_set(CP_PT_L1, 0u, pte_ptr(CP_PT_L0));
    pt_set(CP_PT_L0, 0u, ring_valid != 0u
           ? pte_leaf(CP_RING_PHYS, PTE_RW) : (u64)0);
    pt_set(CP_PT_L0, 1u, desc_valid != 0u
           ? pte_leaf(CP_DESC_PHYS, PTE_RW) : (u64)0);
}

static void cp_vm_flush(void) {
    GPU_REG(R_CP_VM_FLUSH) = 1u;
}

static void legacy_launch_and_wait(u32 fence, u32 limit) {
    u32 i;
    u32 status;
    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence;
    GPU_REG(R_CONTROL) = 0x3u;
    for (i = 0u; i < limit; ++i) {
        status = GPU_REG(R_STATUS);
        if ((status & STATUS_FAULT) != 0u) {
            fail(0x44u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            if (GPU_REG(R_FENCE_ACK) < fence) {
                fail(0x45u, GPU_REG(R_FENCE_ACK));
            }
            return;
        }
    }
    fail(0x46u, status);
}

int main(void) {
    vu32 *ev = (vu32 *)FAULT_CP_EVIDENCE_ADDR;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    vu32 *fcode = (vu32 *)GPU_FAULT_CODE;
    struct fault_obs cfg, cmd, desc, vmr, vmd, cu;
    u32 i;
    u32 cp_count;
    u32 cfg_recover_head, cfg_recover_fence;
    u32 cmd_recover_head, cmd_recover_fence;
    u32 desc_c_errors, desc_recover_head, desc_recover_fence;
    u32 vmr_addr_lo, vmr_mmu_code, vmr_mmu_addr;
    u32 vmr_recover_head, vmr_recover_fence;
    u32 vmd_addr_lo, vmd_mmu_code, vmd_mmu_addr;
    u32 vmd_recover_head, vmd_recover_fence, vmd_c_errors;
    u32 cu_window, cu_window_pc, cu_reset_errors;
    u32 cu_reset_head, cu_reset_fence;
    u32 legacy_errors, legacy_fence;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x20u, GPU_REG(R_MAGIC));
    }
    cp_count = GPU_REG(R_CP_CTX_COUNT);
    if (cp_count != 4u) {
        fail(0x21u, cp_count);
    }
    uart_puts("fault-cp: scripted CP ring/descriptor/CU/CP-VM faults\n");

    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    for (i = 0u; i < CP_FAULT_KERNEL_WORDS; ++i) {
        fcode[i] = cp_fault_kernel[i];
    }

    /* ---- 1. bad ring configuration (0x42) + repair/recovery ------------ */
    cp_ctx_config(0u, 0x00030010u, 0x100u, 0x90u);
    cp_cmd(CP_RING_PHYS, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x90u, 0u);
    cp_ctx_select(0u);
    GPU_REG(R_CP_CTX_TAIL) = 0x10u;
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 200000u, &cfg);
    if (cfg.code != 0x42u || cfg.head != 0u || cfg.op != 0u ||
        cfg.info != 0x1u || cfg.addr_lo != 0u || cfg.addr_hi != 0u ||
        cfg.pc != 0u) {
        fail(0x22u, cfg.code);
    }
    cp_ctx_disable(0u);
    cp_ctx_config(0u, CP_RING_PHYS, 0x100u, 0x90u);
    cp_cmd(CP_RING_PHYS, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x90u, 0u);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_wait_drain(0u, 0x90u, 0x20u, 4000000u);
    cp_ctx_select(0u);
    cfg_recover_head = GPU_REG(R_CP_CTX_HEAD);
    cfg_recover_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 2. bad command opcode (0x40) + in-place repair/clear ---------- */
    cp_ctx_disable(0u);
    cp_ctx_config(0u, CP_RING_PHYS, 0x100u, 0x90u);
    cp_cmd(CP_RING_PHYS, 0x00u, 0xeeu, 0u, 0u, 0u, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x90u, 0u);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 200000u, &cmd);
    if (cmd.code != 0x40u || cmd.head != 0u || cmd.op != 0xeeu ||
        cmd.info != 0x1u || cmd.addr_lo != 0u || cmd.addr_hi != 0u ||
        cmd.pc != 0u) {
        fail(0x23u, cmd.code);
    }
    cp_cmd(CP_RING_PHYS, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_ctx_clear_fault(0u);
    cp_wait_drain(0u, 0x90u, 0x20u, 4000000u);
    cp_ctx_select(0u);
    cmd_recover_head = GPU_REG(R_CP_CTX_HEAD);
    cmd_recover_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 3. bad descriptor address (0x41) + repair + kernel recovery --- */
    cp_ctx_disable(0u);
    cp_ctx_config(0u, CP_RING_PHYS, 0x100u, 0x90u);
    cp_dispatch_desc(CP_DESC_PHYS, GPU_KERNEL_CODE, 1u, 32u);
    cp_cmd(CP_RING_PHYS, 0x00u, 1u, 0u, 64u, CP_DESC_PHYS + 8u, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x90u, 0u);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 200000u, &desc);
    if (desc.code != 0x41u || desc.head != 0u || desc.op != 1u ||
        desc.info != 0x1u || desc.addr_lo != 0u || desc.addr_hi != 0u ||
        desc.pc != 0u) {
        fail(0x24u, desc.code);
    }
    cp_cmd(CP_RING_PHYS, 0x00u, 1u, 0u, 64u, CP_DESC_PHYS, 0u);
    fill_buffers(1u, 11u);
    cp_ctx_clear_fault(0u);
    cp_wait_drain(0u, 0x90u, 0x20u, 4000000u);
    desc_c_errors = count_c_errors(12u);
    if (desc_c_errors != 0u) {
        fail(0x25u, desc_c_errors);
    }
    save_c(RUN1_C_COPY);
    cp_ctx_select(0u);
    desc_recover_head = GPU_REG(R_CP_CTX_HEAD);
    desc_recover_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 4. CP-VM ring header translation fault (0x49, code 2) -------- */
    cp_ctx_disable(0u);
    pt_build(0u, 0u);
    cp_cmd(CP_RING_PHYS, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x91u, 0u);
    cp_ctx_config(0u, CP_RING_VA, 0x100u, 0x91u);
    cp_ctx_pt_program(0u, CP_PT_ROOT, CP_PT_ASID, CP_PT_VMID);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 400000u, &vmr);
    cp_ctx_select(0u);
    vmr_addr_lo = GPU_REG(R_CP_CTX_FAULT_ADDR_LO);
    vmr_mmu_code = GPU_REG(R_CP_VM_LAST_FAULT_CODE);
    vmr_mmu_addr = GPU_REG(R_CP_VM_LAST_FAULT_ADDR_LO);
    if (vmr.code != 0x49u || vmr.head != 0u || vmr.op != 0u ||
        vmr.info != 0x00048001u || vmr.addr_lo != CP_RING_VA ||
        vmr.addr_hi != 0u || vmr_addr_lo != CP_RING_VA ||
        vmr_mmu_code != 0x102u || vmr_mmu_addr != CP_RING_VA ||
        GPU_REG(R_CP_VM_LAST_FAULT_ADDR_HI) != 0u) {
        fail(0x26u, vmr.code);
    }
    pt_set(CP_PT_L0, 0u, pte_leaf(CP_RING_PHYS, PTE_RW));
    cp_vm_flush();
    cp_ctx_clear_fault(0u);
    cp_wait_drain(0u, 0x91u, 0x20u, 4000000u);
    cp_ctx_select(0u);
    vmr_recover_head = GPU_REG(R_CP_CTX_HEAD);
    vmr_recover_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 5. CP-VM descriptor translation fault (0x4a, code 2) ---------- */
    cp_ctx_disable(0u);
    pt_build(1u, 0u);
    cp_dispatch_desc(CP_DESC_PHYS, GPU_KERNEL_CODE, 1u, 32u);
    cp_cmd(CP_RING_PHYS, 0x00u, 1u, 0u, 64u, CP_DESC_VA, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x92u, 0u);
    cp_ctx_config(0u, CP_RING_VA, 0x100u, 0x92u);
    cp_ctx_pt_program(0u, CP_PT_ROOT, CP_PT_ASID, CP_PT_VMID);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 400000u, &vmd);
    cp_ctx_select(0u);
    vmd_addr_lo = GPU_REG(R_CP_CTX_FAULT_ADDR_LO);
    vmd_mmu_code = GPU_REG(R_CP_VM_LAST_FAULT_CODE);
    vmd_mmu_addr = GPU_REG(R_CP_VM_LAST_FAULT_ADDR_LO);
    if (vmd.code != 0x4au || vmd.head != 0u || vmd.op != 1u ||
        vmd.info != 0x00048001u || vmd.addr_lo != CP_DESC_VA ||
        vmd.addr_hi != 0u || vmd_addr_lo != CP_DESC_VA ||
        vmd_mmu_code != 0x102u || vmd_mmu_addr != CP_DESC_VA ||
        GPU_REG(R_CP_VM_LAST_FAULT_ADDR_HI) != 0u) {
        fail(0x27u, vmd.code);
    }
    pt_set(CP_PT_L0, 1u, pte_leaf(CP_DESC_PHYS, PTE_RW));
    cp_vm_flush();
    fill_buffers(2u, 13u);
    cp_ctx_clear_fault(0u);
    cp_wait_drain(0u, 0x92u, 0x20u, 4000000u);
    vmd_c_errors = count_c_errors(15u);
    if (vmd_c_errors != 0u) {
        fail(0x28u, vmd_c_errors);
    }
    save_c(RUN2_C_COPY);
    cp_ctx_select(0u);
    vmd_recover_head = GPU_REG(R_CP_CTX_HEAD);
    vmd_recover_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 6. CU ISA trap fault (code 6) + precise records + reset ------- */
    cp_ctx_disable(0u);
    cp_ctx_config(0u, CP_RING_PHYS, 0x100u, 0x93u);
    cp_dispatch_desc(CP_DESC_PHYS, GPU_FAULT_CODE, 1u, 32u);
    cp_cmd(CP_RING_PHYS, 0x00u, 1u, 0u, 64u, CP_DESC_PHYS, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x93u, 0u);
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);
    cp_take_fault(0u, 400000u, &cu);
    cp_ctx_select(0u);
    cu_window = GPU_REG(R_CU_FAULT);
    cu_window_pc = GPU_REG(R_CU_FAULT_PC);
    if (cu.code != 6u || cu.head != 0u || cu.pc != (GPU_FAULT_CODE + 8u) ||
        cu.op != 1u || cu.info != 0x1u || cu.addr_lo != 0u ||
        cu.addr_hi != 0u || cu_window != 0x00060001u ||
        cu_window_pc != (GPU_FAULT_CODE + 8u) ||
        GPU_REG(R_CU_FAULT_ADDR_LO) != 0u ||
        GPU_REG(R_CU_FAULT_ADDR_HI) != 0u) {
        fail(0x29u, cu.code);
    }
    cp_ctx_disable(0u);
    cp_ctx_select(0u);
    GPU_REG(R_CP_CTX_RESET) = 1u;
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
    cp_ctx_config(0u, CP_RING_PHYS, 0x100u, 0x93u);
    cp_dispatch_desc(CP_DESC_PHYS, GPU_KERNEL_CODE, 1u, 32u);
    cp_cmd(CP_RING_PHYS, 0x00u, 1u, 0u, 64u, CP_DESC_PHYS, 0u);
    cp_cmd(CP_RING_PHYS, 0x10u, 5u, 0u, 0u, 0x93u, 0u);
    cp_ctx_doorbell(0u, 0x20u);
    fill_buffers(4u, 19u);
    cp_ctx_enable(0u, 1u);
    cp_wait_drain(0u, 0x93u, 0x20u, 4000000u);
    cu_reset_errors = count_c_errors(23u);
    if (cu_reset_errors != 0u) {
        fail(0x2au, cu_reset_errors);
    }
    save_c(RUN3_C_COPY);
    cp_ctx_select(0u);
    cu_reset_head = GPU_REG(R_CP_CTX_HEAD);
    cu_reset_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);

    /* ---- 7. clean legacy rerun after all CP/CU faults ------------------ */
    for (i = 0u; i < 4u; ++i) {
        cp_ctx_disable(i);
    }
    fill_buffers(9u, 17u);
    legacy_launch_and_wait(0x44u, 500000u);
    legacy_errors = count_c_errors(26u);
    if (legacy_errors != 0u) {
        fail(0x2bu, legacy_errors);
    }
    legacy_fence = GPU_REG(R_FENCE_ACK);

    ev[0] = 0x47384202u;
    ev[1] = cp_count;
    ev[2] = cfg.code;
    ev[3] = cfg.head;
    ev[4] = cfg.info;
    ev[5] = cfg.op;
    ev[6] = cfg.addr_lo;
    ev[7] = cfg.addr_hi;
    ev[8] = cfg_recover_head;
    ev[9] = cfg_recover_fence;
    ev[10] = cmd.code;
    ev[11] = cmd.head;
    ev[12] = cmd.op;
    ev[13] = cmd.info;
    ev[14] = cmd.addr_lo;
    ev[15] = cmd.addr_hi;
    ev[16] = cmd_recover_head;
    ev[17] = cmd_recover_fence;
    ev[18] = desc.code;
    ev[19] = desc.head;
    ev[20] = desc.op;
    ev[21] = desc.info;
    ev[22] = desc.addr_lo;
    ev[23] = desc.addr_hi;
    ev[24] = desc_recover_head;
    ev[25] = desc_recover_fence;
    ev[26] = desc_c_errors;
    ev[27] = vmr.code;
    ev[28] = vmr.head;
    ev[29] = vmr.op;
    ev[30] = vmr.info;
    ev[31] = vmr.addr_lo;
    ev[32] = vmr.addr_hi;
    ev[33] = vmr_mmu_code;
    ev[34] = vmr_mmu_addr;
    ev[35] = vmr_recover_head;
    ev[36] = vmr_recover_fence;
    ev[37] = vmd.code;
    ev[38] = vmd.head;
    ev[39] = vmd.op;
    ev[40] = vmd.info;
    ev[41] = vmd.addr_lo;
    ev[42] = vmd.addr_hi;
    ev[43] = vmd_mmu_code;
    ev[44] = vmd_mmu_addr;
    ev[45] = vmd_recover_head;
    ev[46] = vmd_recover_fence;
    ev[47] = vmd_c_errors;
    ev[48] = cu.code;
    ev[49] = cu.head;
    ev[50] = cu.pc;
    ev[51] = cu.op;
    ev[52] = cu.info;
    ev[53] = cu.addr_lo;
    ev[54] = cu.addr_hi;
    ev[55] = cu_window;
    ev[56] = cu_window_pc;
    ev[57] = cu_reset_errors;
    ev[58] = cu_reset_head;
    ev[59] = cu_reset_fence;
    ev[60] = legacy_errors;
    ev[61] = legacy_fence;
    ev[62] = 0xc0deu;
    ev[63] = 0u;

    uart_puts("FAULT CP OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
