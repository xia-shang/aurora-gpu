"""Per-process domain policy wrapper over the A2h/A2h.2 hardware models.

Enforces the bounded driver/transport domain ownership, queue/vector masks and
MMIO/MSI apertures; underlying hardware owner/generation, multi-vector
routing/masking/coalescing and fault delivery are delegated to
multi_vector_irq.MultiVectorDoorbellModel.
"""
from __future__ import annotations
import multi_vector_irq as mvm
import protected_doorbell as pdm

class ProcessDomainError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code

class ProcessDomainModel:
    def __init__(self, mem: bytearray | None = None):
        self.hw = mvm.MultiVectorDoorbellModel(mem)
        self.procs = {}
        self.next_pid = 1

    def create_process(self, owner_key, queue_mask, vector_mask,
                       mmio_base=0, mmio_size=0, msi_base=0, msi_size=0):
        if owner_key == 0 or owner_key > 255 or queue_mask == 0 or \
           queue_mask & ~0xff or vector_mask & ~0xff:
            raise ProcessDomainError(22, "invalid process domain arguments")
        if mmio_size and (mmio_size < 4 or mmio_size > 256 or
                          (mmio_size & 3) or (mmio_base & 3) or
                          mmio_base + mmio_size > 0x10000):
            raise ProcessDomainError(22, "invalid MMIO window")
        if msi_size and (msi_size < 4 or (msi_size & 3) or (msi_base & 3) or
                         msi_base + msi_size > 0x10000000):
            raise ProcessDomainError(22, "invalid MSI aperture")
        pid = self.next_pid
        self.next_pid += 1
        p = dict(pid=pid, owner=owner_key, queue_mask=queue_mask,
                 vector_mask=vector_mask, mmio_base=mmio_base,
                 mmio_size=mmio_size, msi_base=msi_base, msi_size=msi_size,
                 domain=(pid - 1) & 3, generation=1, mmio=[0] * 64)
        self.procs[pid] = p
        return p

    def destroy_process(self, pid, live_queues=0):
        if pid not in self.procs:
            raise ProcessDomainError(2, "unknown process")
        if live_queues:
            raise ProcessDomainError(16, "process still owns queues")
        del self.procs[pid]

    def mmio_access(self, pid, offset, write=False, data=0, width=4):
        p = self.procs.get(pid)
        if p is None:
            raise ProcessDomainError(2, "unknown process")
        if width != 4 or offset & 3 or offset >= 0x10000 or write not in (False, True):
            raise ProcessDomainError(22, "invalid MMIO access")
        if not p['mmio_size'] or offset < p['mmio_base'] or \
           offset + 4 > p['mmio_base'] + p['mmio_size']:
            raise ProcessDomainError(1, "MMIO outside process window")
        idx = (offset - p['mmio_base']) // 4
        if write:
            p['mmio'][idx] = data & 0xffffffff
            return 0
        return p['mmio'][idx]

    def msix_config(self, pid, vector, address, data, enable=0, mask=0,
                    enable_engine=0, clear_fault=0, src_route=None,
                    src_mask=None):
        p = self.procs.get(pid) if pid else None
        if pid and p is None:
            raise ProcessDomainError(2, "unknown process")
        hw = self.hw
        if vector >= 8:
            raise ProcessDomainError(34, "vector out of range")
        if p is not None:
            if not (p['vector_mask'] & (1 << vector)):
                raise ProcessDomainError(1, "vector outside process mask")
            if p['msi_size'] and not (p['msi_base'] <= address and
                                      address + 4 <= p['msi_base'] + p['msi_size']):
                raise ProcessDomainError(1, "MSI target outside aperture")
        if address == 0 or (address & 3) or (address >> 32) or \
           address >= 0x10000000:
            raise ProcessDomainError(14, "invalid MSI-X target address")
        if src_route is not None and (src_route >> 30):
            raise ProcessDomainError(22, "reserved source route bits")
        if src_mask is not None and (src_mask >> 10):
            raise ProcessDomainError(22, "reserved source mask bits")
        if clear_fault:
            hw.write(mvm.MV_CTL, 2)
        ws = lambda a, v: hw.write(a, v & 0xffffffff)
        ws(mvm.MV_VEC_SEL, vector)
        ws(mvm.MV_VEC_ADDR_LO, address)
        ws(mvm.MV_VEC_ADDR_HI, address >> 32)
        ws(mvm.MV_VEC_DATA, data)
        if src_route is not None:
            ws(mvm.MV_SRC_ROUTE, src_route)
        if src_mask is not None:
            ws(mvm.MV_SRC_MASK, src_mask)
        # enable bit update preserving others
        new_en = (hw.mv_vec_enable & ~(1 << vector)) | ((1 if enable else 0) << vector)
        ws(mvm.MV_VEC_ENABLE, new_en)
        new_mask = (hw.mv_vec_mask & ~(1 << vector)) | ((1 if mask else 0) << vector)
        ws(mvm.MV_VEC_MASK, new_mask)
        ws(mvm.MV_CTL, 1 if enable_engine else 0)
        hw.settle()
        return self.msix_query(pid, vector)

    def msix_ack(self, pid, vector, ack_mask):
        if pid and pid not in self.procs:
            raise ProcessDomainError(2, "unknown process")
        self.hw.write(mvm.MV_VEC_SEL, vector)
        self.hw.write(mvm.MV_VEC_ACK, ack_mask & 0xff)
        self.hw.settle()
        return self.msix_query(pid, vector)

    def msix_query(self, pid, vector):
        if pid and pid not in self.procs:
            raise ProcessDomainError(2, "unknown process")
        hw = self.hw
        hw.write(mvm.MV_VEC_SEL, vector)
        return dict(address=hw.read(mvm.MV_VEC_ADDR_LO),
                    data=hw.read(mvm.MV_VEC_DATA),
                    vec_enable=hw.read(mvm.MV_VEC_ENABLE),
                    vec_mask=hw.read(mvm.MV_VEC_MASK),
                    pending=hw.read(mvm.MV_VEC_PENDING),
                    delivered=hw.read(mvm.MV_VEC_DELIVERED),
                    delivered_total=hw.read(mvm.MV_DELIVERED_TOTAL),
                    faults=hw.read(mvm.MV_FAULTS),
                    last_fault=hw.read(mvm.MV_LAST_FAULT),
                    status=hw.read(mvm.MV_STATUS))

    def arm_queue(self, pid, qid, base, size, owner, engine=0):
        p = self.procs.get(pid)
        if p is None:
            raise ProcessDomainError(2, "unknown process")
        if qid >= 8 or not (p['queue_mask'] & (1 << qid)):
            raise ProcessDomainError(1, "queue slot outside process mask")
        if owner != p['owner']:
            raise ProcessDomainError(1, "owner mismatch")
        hw = self.hw
        hw.write(pdm.Q_SEL, qid)
        hw.write(pdm.Q_BASE_LO, base)
        hw.write(pdm.Q_SIZE, size)
        hw.write(pdm.Q_OWNER, owner)
        hw.write(pdm.Q_ATTR, engine)
        hw.write(pdm.Q_ARM, 1)
        hw.write(pdm.CTL, 1)  # enable protected doorbell engine
        hw.settle()
        hw.write(pdm.Q_SEL, qid)
        state = hw.read(pdm.Q_STATE)
        return (state >> 4) & 0xf

    def doorbell(self, pid, qid, generation, owner, tail):
        p = self.procs.get(pid)
        if p is None:
            raise ProcessDomainError(2, "unknown process")
        if qid >= 8 or not (p['queue_mask'] & (1 << qid)):
            raise ProcessDomainError(1, "queue slot outside process mask")
        if owner != p['owner']:
            raise ProcessDomainError(1, "owner mismatch")
        word = (qid & 0xf) | ((generation & 0xf) << 4) | \
               ((owner & 0xff) << 8) | ((tail & 0xffff) << 16)
        self.hw.write(pdm.Q_SEL, qid)
        self.hw.write(pdm.DB_RING, word)
        self.hw.settle()
        return dict(reason=(self.hw.read(pdm.Q_STATE) >> 8) & 0xff,
                    accepted=self.hw.read(pdm.DB_ACCEPTED),
                    faults=self.hw.read(pdm.FAULTS),
                    last_fault=self.hw.read(pdm.LAST_FAULT))
