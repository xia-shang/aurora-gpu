/*
 * Internal state and transport interface for the Aurora bounded driver shim.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef AURORA_SHIM_INTERNAL_H
#define AURORA_SHIM_INTERNAL_H

#include "aurora_shim.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Host-visible CP/context and A2H register offsets (existing RTL only). */
#define REG_CP_CTX_SEL 0x1350u
#define REG_CP_CTX_ENABLE 0x1354u
#define REG_CP_CTX_BASE_LO 0x1358u
#define REG_CP_CTX_BASE_HI 0x135Cu
#define REG_CP_CTX_SIZE 0x1360u
#define REG_CP_CTX_TAIL 0x1364u
#define REG_CP_CTX_HEAD 0x1368u
#define REG_CP_CTX_FENCE_SEQ_LO 0x136Cu
#define REG_CP_CTX_FENCE_SEQ_HI 0x1370u
#define REG_CP_CTX_FENCE_ACK_LO 0x1374u
#define REG_CP_CTX_FENCE_ACK_HI 0x1378u
#define REG_CP_CTX_IRQ_STATUS 0x137Cu
#define REG_CP_CTX_IRQ_MASK 0x1380u
#define REG_CP_CTX_FAULT 0x1384u
#define REG_CP_CTX_STATUS 0x1388u
#define REG_CP_CTX_CLEAR_FAULT 0x138Cu
#define REG_CP_CTX_IRQ_CLEAR 0x1390u
#define REG_CP_CTX_RESET 0x1394u
#define REG_CP_CTX_PRIORITY 0x1398u
#define REG_CP_CTX_PREEMPT 0x139Cu
#define REG_CP_CTX_COUNT 0x13A8u
#define REG_CP_CTX_PUBLISHED 0x13ACu
#define REG_CP_CTX_PT_ENABLE 0x13B0u
#define REG_CP_CTX_PT_SATP_LO 0x13B4u
#define REG_CP_CTX_PT_SATP_HI 0x13B8u
#define REG_CP_CTX_PT_VMID 0x13BCu
#define REG_CP_CTX_WATCHDOG 0x13ECu
#define REG_CP_CTX_FAULT_ADDR_LO 0x1414u
#define REG_CP_CTX_FAULT_ADDR_HI 0x1418u
#define REG_CP_CTX_FAULT_OPCODE 0x141Cu
#define REG_CP_CTX_FAULT_INFO 0x1420u
#define REG_CP_CTX_RING_MODE 0x1648u
#define REG_CP_CTX_ENGINE 0x1740u

#define REG_CP_VM_FLUSH_ALL_COUNT 0x161Cu
#define REG_CP_VM_FLUSH 0x162Cu

#define REG_L2_POLICY_CTL 0x1980u
#define REG_L2_POLICY_STATUS 0x1984u

#define REG_A2H_CAP 0x24E0u
#define REG_A2H_CTL 0x24E4u
#define REG_A2H_STATUS 0x24E8u
#define REG_A2H_FAULTS 0x24ECu
#define REG_A2H_LAST_FAULT 0x24F0u
#define REG_A2H_FAULT_ADDR_LO 0x24F4u
#define REG_A2H_FAULT_ADDR_HI 0x24F8u
#define REG_A2H_FAULT_DATA 0x24FCu
#define REG_A2H_Q_SEL 0x2500u
#define REG_A2H_Q_BASE_LO 0x2504u
#define REG_A2H_Q_SIZE 0x2508u
#define REG_A2H_Q_OWNER 0x250Cu
#define REG_A2H_Q_ATTR 0x2510u
#define REG_A2H_Q_ARM 0x2514u
#define REG_A2H_Q_STATE 0x2518u
#define REG_A2H_DB_RING 0x251Cu
#define REG_A2H_DB_ACCEPTED 0x2520u
#define REG_A2H_MSI_ADDR_LO 0x2524u
#define REG_A2H_MSI_ADDR_HI 0x2528u
#define REG_A2H_MSI_DATA 0x252Cu
#define REG_A2H_MSI_MASK 0x2530u
#define REG_A2H_MSI_PENDING 0x2534u
#define REG_A2H_MSI_ACK 0x2538u
#define REG_A2H_MSI_DELIVERED 0x253Cu

/* Existing A2h.2 multi-vector MSI-X table window (0x26c0..0x271f). */
#define REG_A2H_MV_CAP 0x26C0u
#define REG_A2H_MV_CTL 0x26C4u
#define REG_A2H_MV_STATUS 0x26C8u
#define REG_A2H_MV_FAULTS 0x26CCu
#define REG_A2H_MV_LAST_FAULT 0x26D0u
#define REG_A2H_MV_FAULT_ADDR_LO 0x26D4u
#define REG_A2H_MV_FAULT_ADDR_HI 0x26D8u
#define REG_A2H_MV_FAULT_DATA 0x26DCu
#define REG_A2H_MV_VEC_SEL 0x26E0u
#define REG_A2H_MV_VEC_ADDR_LO 0x26E4u
#define REG_A2H_MV_VEC_ADDR_HI 0x26E8u
#define REG_A2H_MV_VEC_DATA 0x26ECu
#define REG_A2H_MV_VEC_ENABLE 0x26F0u
#define REG_A2H_MV_VEC_MASK 0x26F4u
#define REG_A2H_MV_VEC_PENDING 0x26F8u
#define REG_A2H_MV_VEC_ACK 0x26FCu
#define REG_A2H_MV_VEC_DELIVERED 0x2700u
#define REG_A2H_MV_VEC_STATE 0x2704u
#define REG_A2H_MV_SRC_ROUTE 0x2708u
#define REG_A2H_MV_SRC_MASK 0x270Cu
#define REG_A2H_MV_DELIVERED_TOTAL 0x2710u
#define REG_A2H_MV_LAST_VEC 0x2714u
#define REG_A2H_MV_LAST_SOURCE 0x2718u
#define REG_A2H_MV_RESERVED 0x271Cu

#define REG_MAGIC 0x0000u
#define REG_VERSION 0x0004u

#define AURORA_A2H_CAP_EXPECTED 0x00070801u
#define AURORA_A2H_MV_CAP_EXPECTED 0x070A0801u
#define SHIM_MAX_QUEUE_SLOTS AURORA_IOCTL_MAX_QUEUES_TOTAL
#define AURORA_MAGIC_EXPECTED 0x4155524Fu
#define AURORA_SIM_DEFAULT_MAX_CYCLES 2000000ull
#define AURORA_SIM_WAIT_CYCLES 1000000ull

struct shim_context;
struct shim_queue;

struct shim_bo_cpu_map {
    bool used;
    uint64_t offset;
    uint64_t size;
};

struct shim_process {
    bool used;
    uint32_t id;
    uint32_t owner_key;
    uint32_t generation;
    uint32_t fault_code;
    uint32_t fault_count;
    uint64_t fault_addr;
};

struct shim_bo {
    bool used;
    uint32_t id;
    uint32_t domain;
    uint64_t addr;
    uint64_t size;
    uint64_t reserved_size;
    uint32_t flags;
    uint32_t cache_policy;
    uint32_t owner_context_id;
    uint32_t vm_count;
    struct shim_bo_cpu_map maps[AURORA_IOCTL_MAX_BO_CPU_MAPS];
};

struct shim_vm_map {
    bool used;
    uint64_t va;
    uint64_t size;
    uint64_t bo_offset;
    uint32_t bo_slot;
    uint32_t flags;
    uint32_t cache_policy;
};

struct shim_queue {
    bool used;
    uint32_t id;
    uint32_t domain;
    uint32_t context_id;
    uint32_t hw_context;
    uint64_t ring_base; /* logical/VA ring base programmed into CP_CTX_* */
    uint64_t ring_pa;   /* physical backing base in the flat device image */
    uint32_t ring_size;
    uint32_t priority;
    uint32_t engine;
    uint32_t flags;
    uint32_t owner;
    uint32_t doorbell_slot;
    uint32_t generation;
    bool doorbell_armed;
    uint32_t ring_head;
    uint32_t ring_tail;
    uint32_t reset_count;
    uint64_t submitted;
    uint64_t completed;
    uint64_t last_fence;
    uint64_t doorbell_accepted;
    uint32_t doorbell_last_reason;
    uint32_t doorbell_faults;
    uint32_t doorbell_last_fault;
    uint32_t doorbell_fault_source;
    uint64_t doorbell_fault_addr;
    uint32_t doorbell_fault_data;
    bool faulted;
};

struct shim_context {
    bool used;
    uint32_t id;
    uint32_t domain;
    uint32_t hw_context;
    uint32_t asid;
    uint32_t reset_count;
    bool faulted;
    uint32_t fault_code;
    uint64_t fault_addr;
    uint64_t timeline_seq;
    uint64_t completed_seq;
    uint32_t queue_id; /* primary/first queue id (0 = none) */

    /* G7.5c per-context virtual memory (default disabled = physical path). */
    bool vm_enabled;
    uint64_t pt_root;
    uint32_t pt_size;
    uint32_t vm_vmid;
    uint32_t vm_cache_policy;
    uint32_t vm_mapping_count;
    struct shim_vm_map vm_maps[AURORA_IOCTL_MAX_VM_MAPPINGS];
    uint64_t pt_pages[AURORA_IOCTL_MAX_VM_PT_PAGES];
    uint32_t pt_page_count;
};

struct shim_msix {
    bool initialized;
    bool enabled;
    bool fault_latched;
    uint32_t vec_enable;
    uint32_t vec_mask;
    uint32_t src_mask;
    uint32_t src_route;
    uint32_t vec_addr[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t vec_data[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t vec_owner[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t pending;
    uint32_t sent;
    uint32_t delivered_vec[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t delivered_total;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_addr_lo;
    uint32_t fault_addr_hi;
    uint32_t fault_data;
    uint32_t last_vec;
    uint32_t last_source;
    uint32_t clear_fault_req;
};

struct shim_msi {
    bool configured;
    uint64_t address;
    uint32_t data;
    uint32_t mask;
    uint32_t enable_doorbell;
    uint32_t enable_msi;
    bool fault_latched;
    uint32_t pending;
    uint32_t delivered;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_source;
    uint64_t fault_addr;
    uint32_t fault_data;
};

struct shim_submit_result {
    uint32_t cp_head;
    uint32_t cp_fault_code;
    uint32_t cp_status;
    uint32_t cp_irq_status;
    uint64_t cp_fault_addr;
    uint64_t fence_ack;
    bool fence_ack_valid;
    uint32_t doorbell_accepted_delta;
    uint32_t doorbell_faults_delta;
    uint32_t doorbell_last_fault;
    uint32_t doorbell_fault_source;
    uint64_t doorbell_fault_addr;
    uint32_t doorbell_fault_data;
    uint32_t doorbell_last_reason;
    uint32_t doorbell_q_state;
    uint32_t msi_pending_new;
    uint32_t msi_delivered_delta;
    uint32_t msi_status;
    uint32_t mv_used;
    uint32_t mv_pending_mask;
    uint32_t mv_delivered[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t mv_delivered_total;
    uint32_t mv_faults_delta;
};

struct shim_doorbell_result {
    uint32_t accepted;
    uint32_t last_reason;
    uint32_t fault_code;
    uint32_t fault_source;
    uint64_t fault_addr;
    uint32_t fault_data;
    uint32_t faults_delta;
    uint32_t q_state;
    uint32_t msi_pending_new;
    uint32_t msi_delivered_delta;
    uint32_t msi_status;
    uint32_t mv_used;
    uint32_t mv_pending_mask;
    uint32_t mv_delivered[AURORA_IOCTL_MAX_MSIX_VECTORS];
    uint32_t mv_delivered_total;
    uint32_t mv_faults_delta;
};

struct shim_msix_result {
    uint32_t status;
    uint32_t pending;
    uint32_t delivered_total;
    uint32_t delivered_vec;
    uint32_t faults_delta;
    uint32_t last_fault;
    uint32_t fault_addr_lo;
    uint32_t fault_addr_hi;
    uint32_t fault_data;
    uint32_t last_vec;
    uint32_t last_source;
    uint32_t hw_events_pending;
    uint32_t hw_delivered_delta;
};

struct shim_msi_result {
    uint32_t pending_new;
    uint32_t delivered_delta;
    uint32_t status;
    uint32_t faults_delta;
    uint32_t last_fault;
    uint32_t fault_source;
    uint64_t fault_addr;
    uint32_t fault_data;
};

struct shim_backend_ops {
    const char *name;
    int (*query_version)(aurora_shim *s, struct aurora_ioctl_version *out);
    int (*ctx_reset)(aurora_shim *s, struct shim_context *ctx);
    int (*queue_arm)(aurora_shim *s, struct shim_queue *q);
    int (*queue_reset)(aurora_shim *s, struct shim_queue *q);
    int (*doorbell_arm)(aurora_shim *s, struct shim_queue *q,
                        uint32_t new_generation);
    int (*queue_submit)(aurora_shim *s, struct shim_queue *q,
                        const uint8_t cmd[16], uint32_t new_tail,
                        uint64_t seq, bool fence_requested,
                        uint64_t payload_pa,
                        struct shim_submit_result *out);
    int (*doorbell_ring)(aurora_shim *s, struct shim_queue *q,
                         uint32_t generation, uint32_t owner, uint32_t tail,
                         struct shim_doorbell_result *out);
    int (*msi_config)(aurora_shim *s, struct shim_msi_result *out);
    int (*msi_ack)(aurora_shim *s, uint32_t mask,
                   struct shim_msi_result *out);
    int (*vm_program)(aurora_shim *s, struct shim_context *ctx);
    int (*msix_config)(aurora_shim *s, uint32_t vector,
                       struct shim_msix_result *out);
    int (*msix_ack)(aurora_shim *s, uint32_t vector, uint32_t mask,
                    struct shim_msix_result *out);
    int (*msix_query)(aurora_shim *s, uint32_t vector,
                      struct shim_msix_result *out);
};

struct aurora_shim {
    const struct shim_backend_ops *ops;
    void *backend_data;

    uint8_t *mem; /* flat 256 MiB bring-up device image */
    uint64_t mem_high; /* highest byte written/flushed (sim image extent) */
    char *workdir;
    bool workdir_owned;

    struct shim_process processes[AURORA_IOCTL_MAX_PROCESSES];
    uint32_t active_process_id; /* 0 = legacy/root domain */

    struct shim_context contexts[AURORA_IOCTL_MAX_CONTEXTS];
    struct shim_queue queues[SHIM_MAX_QUEUE_SLOTS];
    struct shim_bo bos[AURORA_IOCTL_MAX_BUFFER_OBJECTS];
    uint8_t *page_used; /* one byte per 4 KiB page of the flat device image */
    uint32_t next_context_id;
    uint32_t next_queue_id;
    uint32_t next_bo_id;
    uint32_t next_doorbell_slot;
    uint32_t next_asid;
    struct shim_msi msi;
    struct shim_msix msix;

    int last_error;
    char last_error_string[512];
};

/* Shared memory helpers (implemented in aurora_shim.c). */
void aurora_shim_touch(struct aurora_shim *s, uint64_t end);
uint32_t aurora_shim_read_u32(const uint8_t *p);
uint64_t aurora_shim_read_u64(const uint8_t *p);
void aurora_shim_write_u32(uint8_t *p, uint32_t v);
void aurora_shim_write_u64(uint8_t *p, uint64_t v);
uint64_t aurora_shim_make_satp(uint64_t root, uint32_t asid);
int aurora_shim_set_error(aurora_shim *s, int code, const char *fmt, ...);
void aurora_shim_clear_error(aurora_shim *s);

/* Lookup helpers shared with backends. */
struct shim_context *aurora_shim_live_context(aurora_shim *s, uint32_t id);
struct shim_queue *aurora_shim_live_queue(aurora_shim *s, uint32_t ctx_id,
                                          uint32_t queue_id);
uint32_t aurora_shim_any_doorbell_armed(const aurora_shim *s);
uint32_t aurora_shim_msi_status(const aurora_shim *s);
int aurora_shim_current_domain(const aurora_shim *s);
int aurora_shim_msix_mock_pump(aurora_shim *s);
void aurora_shim_msix_mock_event(aurora_shim *s, uint32_t source);

/* Backend constructors/destructors. */
const struct shim_backend_ops *aurora_shim_backend_mock(void);
int aurora_shim_backend_mock_open(aurora_shim *s, const char *sim_path,
                                  const char *workdir);
void aurora_shim_backend_mock_close(aurora_shim *s);

const struct shim_backend_ops *aurora_shim_backend_sim(void);
int aurora_shim_backend_sim_open(aurora_shim *s, const char *sim_path,
                                 const char *workdir);
void aurora_shim_backend_sim_close(aurora_shim *s);

/* Parser/format helpers exported for tests. */
struct sim_reg_read {
    uint16_t addr;
    uint32_t value;
};

#endif /* AURORA_SHIM_INTERNAL_H */
