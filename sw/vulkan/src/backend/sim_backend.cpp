// SimBackend: execute AISA kernels on the Verilator RTL model.
//
// The ICD's device memory is ordinary host memory (see backend.hpp); the RTL
// model instead sees a flat 256 MiB little-endian image behind a 40-bit
// address port.  Each dispatch therefore:
//
//   1. relocates every live device allocation into the image (sorted by device
//      address, starting at 2 MiB, so the mapping is deterministic per
//      dispatch and all addresses fit in 32 bits),
//   2. rewrites the descriptor-table entries in the constant bank so the
//      shader sees image addresses (the shader itself is unchanged),
//   3. writes the kernel code at 1 MiB and the 64 KiB constant bank at
//      1.5 MiB, emits a one-line simulator script (`L code grid block const
//      entry`) and runs
//        aurora_sim --image image.bin --script script.sim --save device.bin
//   4. reloads the full 256 MiB `device.bin` and copies each allocation back
//      into host memory.
//
// Only the compute path is supported: the RTL build has no rasterizer/ROP.
// The RTL AISA subset also lacks the 64-bit ALU ops, so the backend reports
// requires_narrow_addresses() and the compiler emits 32-bit address
// arithmetic for kernels targeting it.
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"

#if defined(AURORA_VK_SIM_BACKEND) && !AURORA_VK_SIM_BACKEND

namespace aurora {

std::unique_ptr<AuroraBackend> make_sim_backend(std::string* error) {
    if (error)
        *error =
            "the simulator backend was disabled at build time "
            "(-DAURORA_VK_SIM_BACKEND=OFF); reconfigure with that option ON";
    return nullptr;
}

}  // namespace aurora

#else

namespace aurora {
namespace {

// ---------------------------------------------------------------------------
// Simulator image layout
// ---------------------------------------------------------------------------

constexpr uint64_t kImageBytes = 256ull << 20;      // RTL testbench store
constexpr uint64_t kCodeBase = 0x00100000ull;       // 1 MiB
constexpr uint64_t kConstBase = 0x00180000ull;      // 1.5 MiB, 64 KiB bank
constexpr uint64_t kCodeLimit = kConstBase;         // code region ends here
constexpr uint64_t kBufferBase = 0x00200000ull;     // 2 MiB
constexpr uint64_t kAllocAlign = 16;
constexpr uint32_t kMaxThreads = 128;   // warpsPerCU * lanes in the RTL config
constexpr uint32_t kMaxGrid = 65535;    // GRID register low 16 bits
constexpr uint64_t kMaxSmemBytes = 32ull * 1024ull;
constexpr uint32_t kDefaultTimeoutMs = 300000;

std::string hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%llx",
                  static_cast<unsigned long long>(v));
    return buf;
}

bool is_executable(const std::string& path) {
    return !path.empty() && access(path.c_str(), X_OK) == 0;
}

std::string default_sim_path() {
#ifdef AURORA_SIM_DEFAULT_PATH
    return AURORA_SIM_DEFAULT_PATH;
#else
    return std::string();
#endif
}

// Resolves the simulator as documented in docs/vulkan-rtl-backend.md.
bool resolve_simulator(std::string* out, std::string* error) {
    std::vector<std::string> tried;
    const char* env = std::getenv("AURORA_SIM");
    if (env && env[0] != '\0') {
        if (is_executable(env)) {
            *out = env;
            return true;
        }
        if (error) {
            *error = std::string("AURORA_SIM is set to '") + env +
                     "' but that file is missing or not executable";
        }
        return false;
    }
    tried.push_back("build/obj_dir/aurora_sim");  // $PWD/build/obj_dir
    const std::string configured = default_sim_path();
    if (!configured.empty()) tried.push_back(configured);
    for (const std::string& candidate : tried) {
        if (is_executable(candidate)) {
            *out = candidate;
            return true;
        }
    }
    if (error) {
        std::string msg = "no Aurora simulator found (looked for ";
        for (size_t i = 0; i < tried.size(); ++i) {
            if (i) msg += ", ";
            msg += tried[i];
        }
        msg +=
            "). Build it with 'make sim' (or 'cmake --build <build> --target "
            "aurora_sim_rtl') or set AURORA_SIM=/path/to/aurora_sim";
        *error = msg;
    }
    return false;
}

bool make_workdir(const std::string& dir, bool* owned, std::string* error) {
    if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        if (error)
            *error = "cannot create simulator workdir '" + dir +
                     "': " + std::strerror(errno);
        return false;
    }
    *owned = true;
    return true;
}

bool make_temp_workdir(std::string* out, bool* owned, std::string* error) {
    const char* tmp = std::getenv("TMPDIR");
    std::string base = (tmp && tmp[0] != '\0') ? tmp : "/tmp";
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string tmpl = base + "/aurora-vk-sim-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* dir = mkdtemp(buf.data());
    if (!dir) {
        if (error)
            *error = std::string("cannot create a temporary simulator workdir "
                                 "under '") +
                     base + "': " + std::strerror(errno);
        return false;
    }
    *out = dir;
    *owned = true;
    return true;
}

struct SimPaths {
    std::string sim;
    std::string workdir;
    bool owned_workdir = false;
    bool keep = false;
    std::string image;
    std::string script;
    std::string device;
    std::string log;
};

bool init_paths(SimPaths* p, std::string* error) {
    if (!resolve_simulator(&p->sim, error)) return false;
    const char* keep = std::getenv("AURORA_SIM_KEEP");
    p->keep = keep && keep[0] != '\0' && keep[0] != '0';
    const char* dir_env = std::getenv("AURORA_SIM_WORKDIR");
    if (dir_env && dir_env[0] != '\0') {
        p->workdir = dir_env;
        if (!make_workdir(p->workdir, &p->owned_workdir, error)) return false;
        p->owned_workdir = false;  // user-supplied: never remove the directory
    } else if (!make_temp_workdir(&p->workdir, &p->owned_workdir, error)) {
        return false;
    }
    p->image = p->workdir + "/image.bin";
    p->script = p->workdir + "/script.sim";
    p->device = p->workdir + "/device.bin";
    p->log = p->workdir + "/sim.log";
    return true;
}

// ---------------------------------------------------------------------------
// File and process helpers
// ---------------------------------------------------------------------------

bool write_all(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool write_file(const std::string& path, const void* data, size_t len,
                std::string* error) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        if (error)
            *error = "cannot create '" + path + "': " + std::strerror(errno);
        return false;
    }
    const bool ok = write_all(fd, data, len);
    const int saved = errno;
    if (close(fd) != 0 && ok) {
        if (error)
            *error = "cannot write '" + path + "': " + std::strerror(errno);
        return false;
    }
    if (!ok) {
        if (error)
            *error = "cannot write '" + path + "': " + std::strerror(saved);
        return false;
    }
    return true;
}

uint32_t sim_timeout_ms() {
    const char* env = std::getenv("AURORA_SIM_TIMEOUT_MS");
    if (env && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0' && v > 0 && v <= 0xFFFFFFFFul)
            return static_cast<uint32_t>(v);
    }
    return kDefaultTimeoutMs;
}

// Runs argv[0] with stdout/stderr redirected to `log_path`.  Returns 0, or
// -1 on an I/O/exec error (with *error set), or 1 on a wall-clock timeout.
int run_process(const std::vector<std::string>& args,
                const std::string& log_path, uint32_t timeout_ms,
                int* exit_code, int* term_signal, std::string* error) {
    *exit_code = -1;
    *term_signal = 0;
    int log_fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (log_fd < 0) {
        if (error)
            *error = "cannot create '" + log_path + "': " + std::strerror(errno);
        return -1;
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& a : args)
        argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        const int saved = errno;
        close(log_fd);
        if (error)
            *error = std::string("cannot fork: ") + std::strerror(saved);
        return -1;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        if (dup2(log_fd, STDOUT_FILENO) < 0 || dup2(log_fd, STDERR_FILENO) < 0)
            _exit(127);
        close(log_fd);
        execv(argv[0], argv.data());
        std::fprintf(stderr, "cannot exec '%s': %s\n", argv[0],
                     std::strerror(errno));
        _exit(127);
    }
    close(log_fd);

    const struct timespec pause = {0, 10 * 1000 * 1000};  // 10 ms
    uint64_t waited_ms = 0;
    int status = 0;
    for (;;) {
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) break;
        if (r < 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            if (error)
                *error = std::string("waitpid failed: ") + std::strerror(saved);
            return -1;
        }
        if (waited_ms >= timeout_ms) {
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return 1;
        }
        nanosleep(&pause, nullptr);
        waited_ms += 10;
    }
    if (WIFEXITED(status))
        *exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status))
        *term_signal = WTERMSIG(status);
    return 0;
}

bool read_file(const std::string& path, std::string* out, std::string* error) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (error)
            *error = "cannot open '" + path + "': " + std::strerror(errno);
        return false;
    }
    char buf[4096];
    for (;;) {
        const ssize_t n = read(fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            const int saved = errno;
            close(fd);
            if (error)
                *error = "cannot read '" + path + "': " + std::strerror(saved);
            return false;
        }
        if (n == 0) break;
        out->append(buf, static_cast<size_t>(n));
    }
    close(fd);
    return true;
}

std::string one_line_tail(const std::string& text, size_t max_len) {
    std::string s = text.size() > max_len ? text.substr(text.size() - max_len)
                                          : text;
    for (char& c : s)
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    return s;
}

bool find_u64_after(const std::string& text, const std::string& key,
                    uint64_t* out) {
    size_t pos = std::string::npos;
    size_t search = 0;
    while (true) {
        const size_t at = text.find(key, search);
        if (at == std::string::npos) break;
        pos = at;
        search = at + key.size();
    }
    if (pos == std::string::npos) return false;
    pos += key.size();
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text.c_str() + pos, &end, 10);
    if (end == text.c_str() + pos) return false;
    *out = v;
    return true;
}

bool last_status(const std::string& text, uint32_t* out) {
    const size_t pos = text.rfind("status=0x");
    if (pos == std::string::npos) return false;
    char* end = nullptr;
    const unsigned long v = std::strtoul(text.c_str() + pos + 9, &end, 16);
    if (end == text.c_str() + pos + 9) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

// ---------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------

class SimBackendImpl : public AuroraBackend {
public:
    explicit SimBackendImpl(SimPaths paths) : p_(std::move(paths)) {}
    ~SimBackendImpl() override {
        if (!p_.keep) {
            (void)unlink(p_.image.c_str());
            (void)unlink(p_.script.c_str());
            (void)unlink(p_.device.c_str());
            (void)unlink(p_.log.c_str());
            if (p_.owned_workdir) (void)rmdir(p_.workdir.c_str());
        }
    }

    const char* name() const override { return "AISA SimBackend (Verilator RTL)"; }
    bool requires_narrow_addresses() const override { return true; }
    bool supports_graphics() const override { return false; }

    DispatchResult dispatch(const Kernel& kernel, Memory& memory) override;

private:
    struct Placement {
        uint64_t image_offset = 0;
        size_t size = 0;
    };

    DispatchResult failure(FaultCode code, const std::string& msg) const;
    // Rejects programs the RTL will fault on, before paying for a simulator
    // run.  Mirrors the unimplemented cases in SIMTCore.scala.
    bool validate_program(const Kernel& kernel, std::string* why) const;

    SimPaths p_;
};

DispatchResult SimBackendImpl::failure(FaultCode code,
                                       const std::string& msg) const {
    Fault fault;
    fault.code = code;
    fault.message = msg;
    return DispatchResult::failure(fault);
}

bool SimBackendImpl::validate_program(const Kernel& kernel,
                                      std::string* why) const {
    auto reject = [&](size_t word, const char* what) {
        *why = std::string(what) + " at code word " + std::to_string(word) +
               " (pc " + std::to_string(word * 8) + ")";
        return false;
    };
    for (size_t i = 0; i < kernel.code.size(); ++i) {
        const aisa::Instr in = aisa::Instr::decode(kernel.code[i]);
        switch (in.cls) {
            case aisa::CLS_ALU:
                if (in.op_base() == aisa::alu::IMAD_WIDE)
                    return reject(i,
                                  "IMAD.WIDE is not implemented by the RTL "
                                  "(the compiler's narrow-address mode avoids "
                                  "it)");
                if (in.op_base() == aisa::alu::IADD64 ||
                    in.op_base() == aisa::alu::ISUB64 ||
                    in.op_base() == aisa::alu::SETP_EQ64)
                    return reject(i, "a 64-bit ALU op is not implemented by "
                                     "the RTL");
                break;
            case aisa::CLS_MEM:
                if (in.typ == aisa::TYP_U64 || in.typ == aisa::TYP_128)
                    return reject(i, "a 64/128-bit memory access is not "
                                     "implemented by the RTL");
                break;
            case aisa::CLS_TEX:
                return reject(i, "a texture instruction is not implemented by "
                                 "the RTL");
            case aisa::CLS_MMA:
                return reject(i, "an MMA instruction is not implemented by the "
                                 "RTL build");
            case aisa::CLS_SYS:
                return reject(i, "a SYS instruction is not implemented by the "
                                 "RTL");
            default:
                break;
        }
    }
    return true;
}

DispatchResult SimBackendImpl::dispatch(const Kernel& kernel, Memory& memory) {
    // ---- Validate the launch against what the RTL build can execute ---------
    if (kernel.code.empty())
        return failure(FaultCode::IllegalInstruction, "kernel has no code");
    const uint64_t code_bytes = kernel.code.size() * sizeof(uint64_t);
    if (code_bytes > kCodeLimit - kCodeBase) {
        return failure(FaultCode::IllegalInstruction,
                       "kernel code is " + std::to_string(code_bytes) +
                           " bytes; the simulator reserves " +
                           std::to_string(kCodeLimit - kCodeBase) +
                           " bytes at 1 MiB");
    }
    if (kernel.entry_pc % 8 != 0 ||
        static_cast<uint64_t>(kernel.entry_pc) >= code_bytes) {
        return failure(FaultCode::IllegalInstruction,
                       "kernel entry_pc " + std::to_string(kernel.entry_pc) +
                           " is outside the code (8-byte aligned entries only)");
    }
    if (kernel.smem_bytes > kMaxSmemBytes) {
        return failure(FaultCode::IllegalInstruction,
                       "shared memory request " +
                           std::to_string(kernel.smem_bytes) +
                           " exceeds the RTL 32 KiB limit");
    }
    if (kernel.constants.empty())
        return failure(FaultCode::IllegalInstruction,
                       "kernel constant bank is empty");
    std::string isa_error;
    if (!validate_program(kernel, &isa_error))
        return failure(FaultCode::IllegalInstruction, isa_error);

    uint32_t grid[3], block[3];
    for (int n = 0; n < 3; ++n) {
        grid[n] = kernel.launch.grid[n] ? kernel.launch.grid[n] : 1;
        block[n] = kernel.launch.block[n] ? kernel.launch.block[n] : 1;
    }
    if (grid[1] != 1 || grid[2] != 1) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL host-launch path is 1-D: dispatch grid " +
                           std::to_string(grid[0]) + "x" +
                           std::to_string(grid[1]) + "x" +
                           std::to_string(grid[2]) + " is not supported");
    }
    if (block[1] != 1 || block[2] != 1) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL launch path is 1-D: workgroup " +
                           std::to_string(block[0]) + "x" +
                           std::to_string(block[1]) + "x" +
                           std::to_string(block[2]) + " is not supported");
    }
    if (block[0] > kMaxThreads) {
        return failure(FaultCode::IllegalInstruction,
                       "workgroup size " + std::to_string(block[0]) +
                           " exceeds the RTL's " + std::to_string(kMaxThreads) +
                           " threads (4 warps x 32 lanes); larger blocks "
                           "silently drop workgroups");
    }
    if (grid[0] > kMaxGrid) {
        return failure(FaultCode::IllegalInstruction,
                       "grid " + std::to_string(grid[0]) +
                           " exceeds the RTL 16-bit GRID register");
    }
    // ---- Relocate every live allocation into the simulator image -----------
    const std::vector<Memory::RegionInfo> live = memory.regions();
    std::map<uint64_t, Placement> placements;  // device base -> image placement
    uint64_t cursor = kBufferBase;
    for (const Memory::RegionInfo& r : live) {
        cursor = (cursor + (kAllocAlign - 1)) & ~(kAllocAlign - 1);
        Placement p;
        p.image_offset = cursor;
        p.size = r.size;
        placements[r.base] = p;
        cursor += r.size;
        if (cursor > kImageBytes) {
            return failure(FaultCode::PageFault,
                           "device memory does not fit in the 256 MiB "
                           "simulator image (" +
                               std::to_string(live.size()) + " allocations)");
        }
    }
    uint64_t extent = kConstBase + abi::CONST_BANK_BYTES;
    if (cursor > extent) extent = cursor;
    if (extent > kImageBytes)
        return failure(FaultCode::PageFault,
                       "simulator image extent exceeds 256 MiB");

    std::vector<uint8_t> image(static_cast<size_t>(extent), 0);

    // Copy the host contents of every live allocation into the image and
    // rewrite the descriptor table to image addresses.
    std::vector<uint8_t> constants = kernel.constants;
    if (constants.size() < abi::CONST_BANK_BYTES)
        constants.resize(abi::CONST_BANK_BYTES, 0);

    for (const Memory::RegionInfo& r : live) {
        std::string err;
        void* host = memory.host_pointer(r.base, r.size, &err);
        if (!host) {
            return failure(FaultCode::PageFault,
                           "cannot read device allocation " + hex64(r.base) +
                               ": " + err);
        }
        std::memcpy(image.data() + placements[r.base].image_offset, host,
                    r.size);
    }

    for (uint32_t slot = 0; slot < abi::DESCRIPTOR_MAX_SLOTS; ++slot) {
        const uint32_t off =
            abi::DESCRIPTOR_TABLE + slot * abi::DESCRIPTOR_SLOT_BYTES;
        if (off + abi::DESCRIPTOR_SLOT_BYTES > abi::GRAPHICS_ABI) break;
        uint64_t addr = 0, range = 0;
        std::memcpy(&addr, constants.data() + off, 8);
        std::memcpy(&range, constants.data() + off + 8, 8);
        if (addr == 0) continue;  // slot not written by the ICD
        auto it = placements.upper_bound(addr);
        if (it == placements.begin()) {
            return failure(FaultCode::PageFault,
                           "descriptor slot " + std::to_string(slot) +
                               " address " + hex64(addr) +
                               " is not a live device allocation");
        }
        --it;
        const uint64_t base = it->first;
        const uint64_t alloc = it->second.size;
        const uint64_t within = addr - base;
        if (within > alloc || range > alloc - within) {
            return failure(FaultCode::PageFault,
                           "descriptor slot " + std::to_string(slot) +
                               " range " + hex64(addr) + "+" +
                               std::to_string(range) +
                               " is outside allocation " + hex64(base) + "+" +
                               std::to_string(alloc));
        }
        const uint64_t mapped = it->second.image_offset + within;
        std::memcpy(constants.data() + off, &mapped, 8);
    }

    std::memcpy(image.data() + kConstBase, constants.data(),
                abi::CONST_BANK_BYTES);
    std::memcpy(image.data() + kCodeBase, kernel.code.data(),
                static_cast<size_t>(code_bytes));

    // ---- Write the image and the one-line simulator script -----------------
    std::string err;
    if (!write_file(p_.image, image.data(), image.size(), &err))
        return failure(FaultCode::PageFault, err);

    std::string script = "L " + hex64(kCodeBase) + " " +
                         std::to_string(grid[0]) + " " +
                         std::to_string(block[0]) + " " + hex64(kConstBase) +
                         " " + std::to_string(kernel.entry_pc) + "\n";
    if (!write_file(p_.script, script.data(), script.size(), &err))
        return failure(FaultCode::PageFault, err);

    std::vector<std::string> args = {p_.sim, "--image", p_.image,
                                     "--script", p_.script,
                                     "--save", p_.device};
    if (const char* max_cycles = std::getenv("AURORA_SIM_MAX_CYCLES")) {
        if (max_cycles[0] != '\0') {
            args.push_back("--max-cycles");
            args.push_back(max_cycles);
        }
    }

    int exit_code = -1;
    int term_signal = 0;
    // Never trust a device.bin left over from a previous dispatch.
    (void)unlink(p_.device.c_str());
    const int run = run_process(args, p_.log, sim_timeout_ms(), &exit_code,
                                &term_signal, &err);

    std::string log;
    (void)read_file(p_.log, &log, nullptr);
    if (const char* verbose = std::getenv("AURORA_SIM_VERBOSE")) {
        if (verbose[0] != '\0' && verbose[0] != '0' && !log.empty())
            std::fprintf(stderr, "--- aurora_sim log ---\n%s\n", log.c_str());
    }

    if (run < 0)
        return failure(FaultCode::Trap,
                       "cannot run the simulator: " + err);
    // Keep image/script/log on any failure so the reported log path is useful.
    // AURORA_SIM_KEEP=1 additionally keeps them for successful runs.
    if (run > 0) {
        p_.keep = true;
        return failure(FaultCode::WatchdogTimeout,
                       "simulator exceeded " +
                           std::to_string(sim_timeout_ms()) +
                           " ms (AURORA_SIM_TIMEOUT_MS); log " + p_.log +
                           ": " + one_line_tail(log, 800));
    }
    if (term_signal != 0) {
        p_.keep = true;
        return failure(FaultCode::Trap,
                       "simulator killed by signal " +
                           std::to_string(term_signal) + ": " +
                           one_line_tail(log, 800));
    }

    uint32_t status = 0;
    const bool have_status = last_status(log, &status);
    if (exit_code != 0 || !have_status || (status & 0x2u) == 0 ||
        (status & 0x4u) != 0) {
        p_.keep = true;
        FaultCode code = FaultCode::Trap;
        if (exit_code == 2 || log.find("TIMEOUT") != std::string::npos)
            code = FaultCode::WatchdogTimeout;
        std::string what = "simulator script failed (exit " +
                           std::to_string(exit_code) + ")";
        if (term_signal == 0 && have_status)
            what += ", status=" + hex64(status);
        return failure(code, what + ": " + one_line_tail(log, 800));
    }

    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: kernel done in ", &cycles)) {
        uint64_t total = 0;
        if (find_u64_after(log, "cycles=", &total)) cycles = total;
    }

    // ---- Reload --save device.bin and copy allocations back -----------------
    const int fd = open(p_.device.c_str(), O_RDONLY);
    if (fd < 0) {
        return failure(FaultCode::PageFault,
                       "the simulator did not write '" + p_.device +
                           "' (does it implement --save?)");
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 0 ||
        static_cast<uint64_t>(sb.st_size) != kImageBytes) {
        close(fd);
        return failure(FaultCode::PageFault,
                       "'" + p_.device + "' is not a full 256 MiB image");
    }
    void* mapping = mmap(nullptr, static_cast<size_t>(kImageBytes), PROT_READ,
                         MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) {
        return failure(FaultCode::PageFault,
                       "cannot map the saved simulator image: " +
                           std::string(std::strerror(errno)));
    }
    const uint8_t* saved = static_cast<const uint8_t*>(mapping);
    for (const Memory::RegionInfo& r : live) {
        std::string host_err;
        void* host = memory.host_pointer(r.base, r.size, &host_err);
        if (!host) {
            munmap(mapping, static_cast<size_t>(kImageBytes));
            return failure(FaultCode::PageFault,
                           "cannot write back device allocation " +
                               hex64(r.base) + ": " + host_err);
        }
        std::memcpy(host, saved + placements[r.base].image_offset, r.size);
    }
    munmap(mapping, static_cast<size_t>(kImageBytes));

    std::fprintf(stderr,
                 "aurora-sim: kernel '%s': %u workgroup(s) x %u thread(s), "
                 "cycles=%llu, image=%zu bytes\n",
                 kernel.name.empty() ? "<unnamed>" : kernel.name.c_str(),
                 grid[0], block[0], static_cast<unsigned long long>(cycles),
                 image.size());

    DispatchResult result = DispatchResult::success(cycles, grid[0]);
    result.cycles = cycles;
    return result;
}

}  // namespace

std::unique_ptr<AuroraBackend> make_sim_backend(std::string* error) {
    SimPaths paths;
    if (!init_paths(&paths, error)) return nullptr;
    return std::unique_ptr<AuroraBackend>(
        new SimBackendImpl(std::move(paths)));
}

}  // namespace aurora

#endif  // AURORA_VK_SIM_BACKEND
