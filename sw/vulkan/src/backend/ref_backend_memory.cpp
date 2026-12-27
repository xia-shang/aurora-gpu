// RefBackend device-memory (Memory) implementation.
// (split from sw/vulkan/src/backend/ref_backend.cpp; see ref_backend_internal.hpp.)
#include "ref_backend_internal.hpp"

namespace aurora {

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

Memory::~Memory() {
    for (auto& b : blocks_) {
        if (b.second.mapped) {
            if (b.second.ptr && b.second.size)
                (void)munmap(b.second.ptr, b.second.size);
            if (b.second.fd >= 0) (void)close(b.second.fd);
        } else {
            std::free(b.second.ptr);
        }
    }
}

void Memory::use_image_address_space(uint64_t base, uint64_t limit) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    image_addresses_ = true;
    image_base_ = base;
    image_limit_ = limit;
}

uint64_t Memory::choose_base_for_allocation(void* ptr, size_t bytes,
                                            size_t align,
                                            std::string* error) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (image_addresses_) {
        // First-fit allocation in the flat simulator image address range.
        // Keep device addresses deterministic and inside [base, limit); the
        // host pointer stays private to Memory.
        const uint64_t mask = static_cast<uint64_t>(align) - 1;
        if (bytes > image_limit_ || image_base_ > image_limit_ - bytes) {
            if (error)
                *error = "device allocation of " + std::to_string(bytes) +
                         " bytes does not fit in the simulator image address "
                         "space";
            return 0;
        }
        uint64_t candidate = (image_base_ + mask) & ~mask;
        for (const auto& kv : regions_) {
            const uint64_t rbase = kv.first;
            const uint64_t rend = rbase + kv.second.size;
            if (candidate + bytes <= rbase) break;
            if (candidate < rend) {
                if (rend > image_limit_ || mask > image_limit_ - rend) {
                    candidate = image_limit_;
                    break;
                }
                candidate = (rend + mask) & ~mask;
            }
        }
        if (candidate > image_limit_ || bytes > image_limit_ - candidate) {
            if (error)
                *error = "simulator image address space exhausted (" +
                         std::to_string(bytes) + " bytes requested)";
            return 0;
        }
        return candidate;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(ptr);
    // A fresh mapping can in principle overlap a tracked range after
    // free/realloc; tracked regions are erased on release, so only live
    // ranges exist.  Reject accidental overlap to keep resolution
    // unambiguous.
    auto next = regions_.lower_bound(base);
    if (next != regions_.end() && base + bytes > next->first) {
        if (error) *error = "device address collision";
        return 0;
    }
    if (next != regions_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second.size > base) {
            if (error) *error = "device address collision";
            return 0;
        }
    }
    return base;
}

uint64_t Memory::allocate(size_t bytes, size_t alignment, std::string* error,
                           bool protected_memory, bool internal) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0 || !ptr) {
        if (error) *error = "out of host memory for " + std::to_string(bytes) +
                            " device bytes";
        return 0;
    }
    std::memset(ptr, 0, bytes);
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        std::free(ptr);
        return 0;
    }
    regions_[base] = Region{bytes, 0, protected_memory, internal};
    blocks_[base] = Block{ptr, bytes, -1, false, 0};
    live_bytes_ += bytes;
    return base;
}

void Memory::mark_protected(uint64_t base, bool protected_memory) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = regions_.find(base);
    if (it != regions_.end()) it->second.protected_memory = protected_memory;
}

void Memory::mark_internal(uint64_t base, bool internal) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = regions_.find(base);
    if (it != regions_.end()) it->second.internal = internal;
}

bool Memory::check_protected_access(uint64_t addr, size_t bytes, bool write,
                                    bool protected_operation,
                                    std::string* error) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (bytes == 0) return true;
    const uint64_t end = addr + bytes;
    if (end < addr) {
        if (error) *error = "invalid device access range";
        return false;
    }
    auto it = regions_.upper_bound(addr);
    if (it != regions_.begin()) --it;
    for (; it != regions_.end() && it->first < end; ++it) {
        const uint64_t rbase = it->first;
        const Region& r = it->second;
        if (rbase + r.size <= addr) continue;
        if (!protected_operation && r.protected_memory) {
            if (error)
                *error = "unprotected operation accesses protected device "
                         "memory at " + to_hex(addr) + "+" +
                         std::to_string(bytes);
            return false;
        }
        if (protected_operation && write &&
            !(r.protected_memory || r.internal)) {
            if (error)
                *error = "protected operation writes unprotected device "
                         "memory at " + to_hex(addr) + "+" +
                         std::to_string(bytes);
            return false;
        }
    }
    return true;
}

uint64_t Memory::allocate_shared(size_t bytes, size_t alignment,
                                 std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    int fd = -1;
#ifdef SYS_memfd_create
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
    fd = static_cast<int>(syscall(SYS_memfd_create, "aurora-external-memory",
                                  MFD_CLOEXEC));
#endif
    if (fd < 0) {
        if (error)
            *error = std::string("memfd_create failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
        if (error)
            *error = std::string("ftruncate failed: ") +
                     std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        if (error)
            *error = std::string("fstat failed: ") + std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    const uint64_t alias_key = shared_file_alias_key(st);
    void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        if (error)
            *error = std::string("mmap failed: ") + std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & (align - 1)) != 0) {
        if (error)
            *error = "shared mapping alignment exceeds page alignment";
        (void)munmap(ptr, bytes);
        (void)close(fd);
        return 0;
    }
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        (void)munmap(ptr, bytes);
        (void)close(fd);
        return 0;
    }
    regions_[base] = Region{bytes, 0, false, false};
    blocks_[base] = Block{ptr, bytes, fd, true, alias_key};
    live_bytes_ += bytes;
    return base;
}

uint64_t Memory::allocate_imported(int fd, size_t bytes, size_t alignment,
                                   std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    if (fd < 0) {
        if (error) *error = "invalid file descriptor";
        return 0;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        if (error)
            *error = std::string("fstat on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if (!S_ISREG(st.st_mode)) {
        if (error)
            *error = "external fd is not a regular file or memfd";
        return 0;
    }
    if (st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(bytes)) {
        if (error)
            *error = "external fd size " + std::to_string(st.st_size) +
                     " does not match allocationSize " +
                     std::to_string(bytes);
        return 0;
    }
    const uint64_t alias_key = shared_file_alias_key(st);
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0) {
        if (error)
            *error = std::string("fcntl on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if ((flags & O_ACCMODE) != O_RDWR) {
        if (error) *error = "external fd must be opened read/write";
        return 0;
    }
    void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        if (error)
            *error = std::string("mmap on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & (align - 1)) != 0) {
        if (error)
            *error = "imported mapping alignment exceeds page alignment";
        (void)munmap(ptr, bytes);
        return 0;
    }
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        (void)munmap(ptr, bytes);
        return 0;
    }
    // The application transfers ownership of `fd` to the implementation only
    // after a successful import. Keep a private duplicate so double-close or
    // reuse of the application's descriptor cannot corrupt our state, then
    // close the transferred descriptor.
    const int owned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (owned < 0) {
        if (error)
            *error = std::string("duplicating external fd failed: ") +
                     std::strerror(errno);
        (void)munmap(ptr, bytes);
        return 0;
    }
    (void)close(fd);
    regions_[base] = Region{bytes, 0, false, false};
    blocks_[base] = Block{ptr, bytes, owned, true, alias_key};
    live_bytes_ += bytes;
    return base;
}

int Memory::export_fd(uint64_t base, std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = blocks_.find(base);
    if (it == blocks_.end()) {
        if (error) *error = "export of unknown device address";
        return -1;
    }
    if (it->second.fd < 0 || !it->second.mapped) {
        if (error) *error = "allocation is not shared/exportable";
        return -1;
    }
    const int fd = fcntl(it->second.fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) {
        if (error)
            *error = std::string("duplicating shared fd failed: ") +
                     std::strerror(errno);
        return -1;
    }
    return fd;
}

bool Memory::is_shared(uint64_t base) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = blocks_.find(base);
    return it != blocks_.end() && it->second.fd >= 0 && it->second.mapped;
}

bool Memory::release(uint64_t base, std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = blocks_.find(base);
    if (it == blocks_.end()) {
        if (error) *error = "release of unknown device address";
        return false;
    }
    regions_.erase(base);
    live_bytes_ -= it->second.size;
    if (it->second.mapped) {
        if (it->second.ptr && it->second.size)
            (void)munmap(it->second.ptr, it->second.size);
        if (it->second.fd >= 0) (void)close(it->second.fd);
    } else {
        std::free(it->second.ptr);
    }
    blocks_.erase(it);
    return true;
}

bool Memory::locate(uint64_t addr, size_t bytes, uint8_t** out,
                    std::string* error) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (bytes == 0 || addr + bytes < addr) {
        if (error) *error = "invalid device access range";
        return false;
    }
    auto it = regions_.upper_bound(addr);
    if (it == regions_.begin()) {
        if (error) *error = "unmapped device address " + to_hex(addr);
        return false;
    }
    --it;
    const uint64_t base = it->first;
    const size_t size = it->second.size;
    if (addr - base > size || bytes > size - (addr - base)) {
        if (error)
            *error = "device access " + to_hex(addr) + "+" +
                     std::to_string(bytes) + " outside allocation [" +
                     to_hex(base) + ", +" + std::to_string(size) + ")";
        return false;
    }
    *out = static_cast<uint8_t*>(blocks_.at(base).ptr) + (addr - base);
    return true;
}

bool Memory::contains(uint64_t addr, size_t bytes) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    uint8_t* p = nullptr;
    std::string err;
    return locate(addr, bytes, &p, &err);
}

bool Memory::read(uint64_t addr, void* dst, size_t bytes, std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return false;
    std::memcpy(dst, p, bytes);
    return true;
}

bool Memory::write(uint64_t addr, const void* src, size_t bytes,
                   std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return false;
    std::memcpy(p, src, bytes);
    return true;
}

void* Memory::host_pointer(uint64_t addr, size_t bytes, std::string* error) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return nullptr;
    return p;
}

size_t Memory::allocation_size(uint64_t base) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = regions_.find(base);
    return it == regions_.end() ? 0 : it->second.size;
}

std::vector<Memory::RegionInfo> Memory::regions() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    // regions_ is keyed by base address, so iteration is already sorted.
    std::vector<RegionInfo> out;
    out.reserve(regions_.size());
    for (const auto& kv : regions_) {
        const auto bit = blocks_.find(kv.first);
        const uint64_t alias_key =
            bit == blocks_.end() ? 0 : bit->second.alias_key;
        out.push_back({kv.first, kv.second.size, alias_key,
                       kv.second.protected_memory, kv.second.internal});
    }
    return out;
}


}  // namespace aurora
