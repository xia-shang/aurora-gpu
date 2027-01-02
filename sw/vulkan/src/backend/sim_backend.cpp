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
// The RTL implements the bounded 64-bit integer ALU slice, the bounded
// narrow-address scalar 64-bit memory slice (aligned non-atomic global/shared
// LDG/STG/LDS/STS), bounded 128-bit global vector memory (LDG/STG/LD/ST with
// typ=7 on naturally 16-byte-aligned addresses), 64-bit shared compiler
// lowering and 64-bit atomics (all selectors on global ATOM/RED and shared
// ATOMS); 16-byte atomics, shared/constant 128-bit accesses, malformed windows
// and unsupported encodings are still rejected before launching the
// simulator.  The backend
// reports requires_narrow_addresses() and the compiler emits 32-bit address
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

#include "astc_decode.h"
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "aurora/tex_formats.hpp"
#include "aurora/format_info.hpp"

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
// Scratch command ring for the CP TIMESTAMP script command.  It lives below
// the code region (1 MiB) and outside every device allocation.
constexpr uint64_t kTimestampRing = 0x00080000ull;  // 512 KiB
// 16 x 64-byte viewport/scissor slot table for multiViewport jobs. It lives
// below the code region and outside every relocated device allocation.
constexpr uint64_t kViewportTable = 0x00040000ull;  // 256 KiB (16 slots)
// 64-byte placement: the RTL rasterizer/ROP address 64-byte lines, so their
// staging buffers must stay 64-byte aligned after relocation.
// Place every non-direct allocation at 128-byte alignment so 8x RGBA32F
// (128 bytes/pixel) ROP attachment bases remain aligned after relocation.
constexpr uint64_t kAllocAlign = 128;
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

struct Placement {
    uint64_t image_offset = 0;
    size_t size = 0;
    bool protected_memory = false;
    bool internal = false;
};

// Snapshot of the live device allocations placed in the simulator image.
// Device base -> placement, sorted by device address (a std::map).
struct Relocated {
    std::vector<uint8_t> image;
    std::map<uint64_t, Placement> placements;
};

// RTL PipelineStats host-register window (Host.scala PS_*).
constexpr uint16_t kPsAddr = 0x2c00;
constexpr uint16_t kPsMask = 0x2c04;
constexpr uint16_t kPsKind = 0x2c08;
constexpr uint16_t kPsCmd = 0x2c0c;
constexpr uint16_t kPsStatus = 0x2c14;
constexpr uint16_t kPsZeroWords = 0x2c10;
constexpr uint32_t kPsCmdAdd = 1u;
constexpr uint32_t kPsCmdZero = 2u;
constexpr uint32_t kPsStatusDoneNoFault = 0x6u;  // mask bits done(1)+fault(2)
constexpr uint32_t kPsStatusWantDone = 0x2u;

uint32_t popcount_mask(uint32_t mask) {
    uint32_t n = 0;
    for (; mask; mask &= mask - 1) ++n;
    return n;
}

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
    bool rtl_graphics() const override { return true; }
    bool supports_graphics() const override { return true; }

    DispatchResult dispatch(const Kernel& kernel, Memory& memory) override;
    DispatchResult rasterize(const RasterJob& job, Memory& memory) override;
    DispatchResult shade(const ShadeJob& job, Memory& memory) override;
    DispatchResult rop(const RopJob& job, Memory& memory) override;
    bool write_timestamp(Memory& memory, uint64_t dest,
                         std::string* error) override;
    bool query_begin(Memory& memory, uint64_t result_addr,
                     std::string* error) override;
    bool query_end(Memory& memory, uint64_t result_addr,
                   std::string* error) override;
    bool pipeline_stats_begin(Memory& memory, uint64_t result_addr,
                              uint32_t words, std::string* error) override;
    bool conditional_begin(Memory& memory, uint64_t predicate_addr,
                           bool invert, bool* run,
                           std::string* error) override;
    bool conditional_end(Memory& memory, std::string* error) override;
    bool signal_timeline(uint64_t value, std::string* error) override;

private:
    DispatchResult failure(FaultCode code, const std::string& msg) const;
    // Rejects programs the RTL will fault on, before paying for a simulator
    // run.  Mirrors the unimplemented cases in SIMTCore.scala.
    bool validate_program(const Kernel& kernel, std::string* why) const;
    // Relocates every live allocation (and only those) into a fresh image.
    bool build_relocated(Memory& memory, Relocated* rel,
                         std::string* error) const;
    // Translates a device address range to its image address.
    bool map_address(const Relocated& rel, uint64_t addr, uint64_t len,
                     uint64_t* image_addr, std::string* error) const;
    // Rewrites descriptor-table entries and the graphics staging bases in a
    // constant bank from device addresses to image addresses.
    bool relocate_constant_addresses(std::vector<uint8_t>* constants,
                                     const Relocated& rel,
                                     std::string* error) const;
    // Writes image + script, runs the simulator, checks the completion status
    // and copies every live allocation back into device memory.
    bool run_script(Memory& memory, Relocated* rel, const std::string& script,
                    FaultCode* code, std::string* log, std::string* error);
    // Programs the RTL top-level ProtectedMemory range table/filter for the
    // current invocation (protected application allocations plus internal
    // staging for protected operations, or protected allocations alone for
    // unprotected operations).  Returns false loudly when the table budget is
    // exceeded or a range cannot be represented.
    bool protected_prelude(const Relocated& rel, bool protected_operation,
                           std::string* out, bool* active,
                           std::string* error) const;
    static std::string protected_postlude();
    bool check_protected_faults(const std::string& log, std::string* error) const;

    SimPaths p_;
    // Each simulator invocation starts its CP cycle counter at zero, but the
    // emulated device is one timeline.  Carry the last emitted tick so a
    // timestamp never goes backwards across invocations.
    uint64_t last_timestamp_ = 0;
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
                // v1 64-bit ALU words (IMAD.WIDE, IADD64, ISUB64,
                // SETP.EQ64) and the class-7 64-bit slice below are
                // implemented by SIMTCore.  Unsupported encodings still
                // fault in hardware with ILLEGAL_INSTRUCTION.
                break;
            case aisa::CLS_MEM: {
                const uint8_t mop = in.op_base();
                if (in.typ == aisa::TYP_128) {
                    // G2.10 bounded 128-bit global vector memory.  Only the
                    // ordinary global LDG/STG/LD/ST forms with even-base
                    // four-register GPR (or stores: UR) windows are
                    // implemented; shared/constant 128-bit forms, atomics,
                    // async copies and malformed windows reject loudly.
                    const bool global128 =
                        mop == aisa::mem::LDG || mop == aisa::mem::STG ||
                        mop == aisa::mem::LD || mop == aisa::mem::ST;
                    if (!global128)
                        return reject(i, "128-bit memory is supported only "
                                         "for global LDG/STG/LD/ST loads and "
                                         "stores (shared/constant 128-bit and "
                                         "16-byte atomics are not supported by "
                                         "the RTL subset)");
                    const bool is_store128 =
                        mop == aisa::mem::STG || mop == aisa::mem::ST;
                    if ((in.ra & 1) != 0 ||
                        (in.ra_uni ? in.ra > 14 : in.ra > 30))
                        return reject(i, "128-bit global address pair must be "
                                         "an aligned even GPR/UR pair in "
                                         "range");
                    if (is_store128) {
                        if ((in.rb & 1) != 0 ||
                            (in.rb_uni ? in.rb > 12 : in.rb > 28))
                            return reject(i, "128-bit store source window "
                                             "must be an aligned even "
                                             "four-register GPR/UR window");
                    } else {
                        if (in.rd_uni || (in.rd & 1) != 0 || in.rd > 28)
                            return reject(i, "128-bit load destination window "
                                             "must be an aligned even "
                                             "four-register GPR window");
                    }
                }
                if (in.typ == aisa::TYP_U64) {
                    // Scalar 64-bit global/shared loads and stores
                    // (LDG/STG/LD/ST, LDS/STS, LDS.64/STS.64 and LDC), plus
                    // 64-bit atomics with all eight selectors on global
                    // ATOM/RED and shared ATOMS.  The signed `.S64`
                    // modifier (sat bit) is valid only for MIN/MAX.
                    const bool scalar64 =
                        mop == aisa::mem::LDG || mop == aisa::mem::STG ||
                        mop == aisa::mem::LD || mop == aisa::mem::ST ||
                        mop == aisa::mem::LDS || mop == aisa::mem::STS ||
                        mop == aisa::mem::LDS64 || mop == aisa::mem::STS64 ||
                        mop == aisa::mem::LDC;
                    const uint8_t asel =
                        static_cast<uint8_t>(in.imm18 & 7);
                    const bool atom64 = mop == aisa::mem::ATOM ||
                                        mop == aisa::mem::RED ||
                                        mop == aisa::mem::ATOMS;
                    if (atom64 && in.sat &&
                        asel != aisa::atom::MIN &&
                        asel != aisa::atom::MAX)
                        return reject(i, "64-bit atomic signed modifier is "
                                         "defined only for MIN/MAX");
                    if (!scalar64 && !atom64)
                        return reject(i, "64-bit atomic/async memory access "
                                         "is not implemented by the RTL "
                                         "subset (scalar LDG/STG/LDS/STS and "
                                         "ATOM/RED/ATOMS)");
                }
                break;
            }
            case aisa::CLS_TEX:
                // G6.6f/G6.6o: the RTL TMU implements TEX, TXL, TLD,
                // TEX.GRAD and TEX.CUBE (implicit-LOD cube shadow compare).
                // Everything else in class 5 (bias/query/reserved) still fails
                // loudly.
                if (in.op_base() != aisa::tex::TEX &&
                    in.op_base() != aisa::tex::TXL &&
                    in.op_base() != aisa::tex::TLD &&
                    in.op_base() != aisa::tex::TEX_GRAD &&
                    in.op_base() != aisa::tex::TEX_CUBE)
                    return reject(i, "this class-5 texture op is not "
                                     "implemented by the RTL (TEX/TXL/TLD/"
                                     "TEX.GRAD/TEX.CUBE only)");
                break;
            case aisa::CLS_MMA:
                return reject(i, "an MMA instruction is not implemented by the "
                                 "RTL build");
            case aisa::CLS_SYS:
                if (in.op_base() == aisa::sys::LEA64 ||
                    (in.op_base() >= aisa::sys::AND64 &&
                     in.op_base() <= aisa::sys::MOV64) ||
                    in.op_base() == aisa::sys::WIDE64)
                    break;
                return reject(i, "this SYS instruction is not implemented by "
                                 "the RTL (LEA.64, the 64-bit integer ALU "
                                 "slice 21..30 and the wide-binary op 31)");
            default:
                break;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Relocation, script execution and write-back (shared by compute and the RTL
// graphics jobs)
// ---------------------------------------------------------------------------

bool SimBackendImpl::build_relocated(Memory& memory, Relocated* rel,
                                     std::string* error) const {
    rel->image.clear();
    rel->placements.clear();
    const std::vector<Memory::RegionInfo> live = memory.regions();
    const bool direct_image = memory.uses_image_address_space();
    uint64_t cursor = kBufferBase;
    uint64_t max_end = kConstBase + abi::CONST_BANK_BYTES;
    // Multiple VkDeviceMemory objects in one device may alias the same shared
    // memfd payload (for example, two imports of one exported handle). Place
    // every alias at one image offset so RTL reads/writes observe one payload
    // and writeback never clobbers a newer alias copy with an older one.
    std::map<uint64_t, uint64_t> alias_offsets;
    for (const Memory::RegionInfo& r : live) {
        const bool aliased =
            r.alias_key != 0 && alias_offsets.count(r.alias_key) != 0;
        Placement p;
        p.protected_memory = r.protected_memory;
        p.internal = r.internal;
        if (direct_image) {
            // G5.xb: allocations already carry deterministic image addresses,
            // so buffer device addresses taken through vkGetBufferDeviceAddress
            // need no translation in shader-visible memory.
            if (r.base < kBufferBase || r.size > kImageBytes ||
                r.base > kImageBytes - r.size) {
                if (error)
                    *error = "device allocation " + hex64(r.base) + "+" +
                             std::to_string(r.size) +
                             " is outside the simulator image address space";
                return false;
            }
            p.image_offset =
                aliased ? alias_offsets[r.alias_key] : r.base;
            p.size = r.size;
            if (!aliased && r.alias_key != 0)
                alias_offsets[r.alias_key] = p.image_offset;
            if (r.base + r.size > max_end) max_end = r.base + r.size;
        } else if (aliased) {
            p.image_offset = alias_offsets[r.alias_key];
            p.size = r.size;
        } else {
            cursor = (cursor + (kAllocAlign - 1)) & ~(kAllocAlign - 1);
            p.image_offset = cursor;
            p.size = r.size;
            if (r.alias_key != 0) alias_offsets[r.alias_key] = p.image_offset;
            cursor += r.size;
            if (cursor > kImageBytes) {
                if (error)
                    *error = "device memory does not fit in the 256 MiB "
                             "simulator image (" +
                             std::to_string(live.size()) + " allocations)";
                return false;
            }
            if (cursor > max_end) max_end = cursor;
        }
        rel->placements[r.base] = p;
    }
    const uint64_t extent = max_end;
    if (extent > kImageBytes) {
        if (error) *error = "simulator image extent exceeds 256 MiB";
        return false;
    }
    rel->image.assign(static_cast<size_t>(extent), 0);
    for (const Memory::RegionInfo& r : live) {
        std::string host_err;
        void* host = memory.host_pointer(r.base, r.size, &host_err);
        if (!host) {
            if (error)
                *error = "cannot read device allocation " + hex64(r.base) +
                         ": " + host_err;
            return false;
        }
        std::memcpy(rel->image.data() + rel->placements[r.base].image_offset,
                    host, r.size);
    }
    return true;
}

bool SimBackendImpl::protected_prelude(const Relocated& rel,
                                        bool protected_operation,
                                        std::string* out, bool* active,
                                        std::string* error) const {
    *active = false;
    out->clear();
    struct Range {
        uint64_t start;
        uint64_t end;
    };
    std::vector<Range> ranges;
    for (const auto& kv : rel.placements) {
        const Placement& p = kv.second;
        if (!(p.protected_memory ||
              (protected_operation && p.internal)))
            continue;
        if (p.size == 0) continue;
        if (p.image_offset + p.size < p.image_offset) {
            if (error)
                *error = "protected range image offset overflow";
            return false;
        }
        uint64_t start = p.image_offset & ~63ull;
        uint64_t raw_end = p.image_offset + p.size;
        uint64_t end = (raw_end + 63ull) & ~63ull;
        if (end < raw_end) {
            if (error) *error = "protected range image end overflow";
            return false;
        }
        if (start < 0x10000ull || end > kImageBytes ||
            end - start > 0xFFFFFFFFull || end <= start) {
            if (error)
                *error = "protected range is outside the simulator image or "
                         "exceeds the 32-bit hardware size field";
            return false;
        }
        ranges.push_back({start, end});
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const Range& a, const Range& b) {
                  return a.start < b.start || (a.start == b.start && a.end < b.end);
              });
    std::vector<Range> merged;
    for (const Range& r : ranges) {
        if (!merged.empty() && r.start <= merged.back().end) {
            if (r.end > merged.back().end) merged.back().end = r.end;
        } else {
            merged.push_back(r);
        }
    }
    if (merged.size() > 64) {
        if (error)
            *error = "the RTL ProtectedMemory engine has 64 ranges but the "
                     "invocation needs " + std::to_string(merged.size());
        return false;
    }
    if (!protected_operation && merged.empty()) return true; // engine stays disabled
    *active = true;
    for (size_t i = 0; i < merged.size(); ++i) {
        const uint64_t base = merged[i].start;
        const uint64_t size = merged[i].end - merged[i].start;
        *out += "W 0x2f20 " + hex64(i) + "\n";
        *out += "W 0x2f24 " + hex64(base & 0xFFFFFFFFull) + "\n";
        *out += "W 0x2f28 " + hex64(base >> 32) + "\n";
        *out += "W 0x2f2c " + hex64(size) + "\n";
        *out += "W 0x2f30 1\n";
    }
    const uint64_t ctl = 1ull | (protected_operation ? 2ull : 0ull);
    *out += "W 0x2f04 " + hex64(ctl) + "\n";
    return true;
}

std::string SimBackendImpl::protected_postlude() {
    return "RG 0x2f0c\nRG 0x2f10\nRG 0x2f14\n";
}

bool SimBackendImpl::check_protected_faults(const std::string& log,
                                            std::string* error) const {
    const std::string needle = "reg[0x2f0c]=0x";
    const size_t pos = log.rfind(needle);
    if (pos == std::string::npos) {
        if (error)
            *error = "RTL ProtectedMemory fault count was not reported";
        return false;
    }
    const uint64_t faults =
        std::strtoull(log.c_str() + pos + needle.size(), nullptr, 16);
    if (faults == 0) return true;
    uint64_t last = 0, addr = 0;
    const std::string last_needle = "reg[0x2f10]=0x";
    if (const size_t lp = log.rfind(last_needle);
        lp != std::string::npos)
        last = std::strtoull(log.c_str() + lp + last_needle.size(), nullptr,
                             16);
    const std::string addr_needle = "reg[0x2f14]=0x";
    if (const size_t ap = log.rfind(addr_needle);
        ap != std::string::npos)
        addr = std::strtoull(log.c_str() + ap + addr_needle.size(), nullptr,
                             16);
    if (error)
        *error = "RTL ProtectedMemory access violation: faults=" +
                 std::to_string(faults) + " last_fault=" + hex64(last) +
                 " fault_addr_lo=" + hex64(addr);
    return false;
}

bool SimBackendImpl::map_address(const Relocated& rel, uint64_t addr,
                                 uint64_t len, uint64_t* image_addr,
                                 std::string* error) const {
    auto it = rel.placements.upper_bound(addr);
    if (it == rel.placements.begin()) {
        if (error)
            *error = "address " + hex64(addr) +
                     " is not a live device allocation";
        return false;
    }
    --it;
    const uint64_t base = it->first;
    const uint64_t alloc = it->second.size;
    const uint64_t within = addr - base;
    if (within > alloc || len > alloc - within) {
        if (error)
            *error = "range " + hex64(addr) + "+" + std::to_string(len) +
                     " is outside allocation " + hex64(base) + "+" +
                     std::to_string(alloc);
        return false;
    }
    *image_addr = it->second.image_offset + within;
    return true;
}

bool SimBackendImpl::relocate_constant_addresses(
    std::vector<uint8_t>* constants, const Relocated& rel,
    std::string* error) const {
    for (uint32_t slot = 0; slot < abi::DESCRIPTOR_MAX_SLOTS; ++slot) {
        const uint32_t off =
            abi::DESCRIPTOR_TABLE + slot * abi::DESCRIPTOR_SLOT_BYTES;
        if (off + abi::DESCRIPTOR_SLOT_BYTES > abi::GRAPHICS_ABI) break;
        uint64_t addr = 0, range = 0;
        std::memcpy(&addr, constants->data() + off, 8);
        std::memcpy(&range, constants->data() + off + 8, 8);
        if (addr == 0) continue;  // slot not written by the ICD
        uint64_t mapped = 0;
        if (!map_address(rel, addr, range, &mapped, error)) {
            if (error)
                *error = "descriptor slot " + std::to_string(slot) + ": " +
                         *error;
            return false;
        }
        std::memcpy(constants->data() + off, &mapped, 8);
    }
    // G5.4 robust buffer access / null descriptors publish two 64-byte device
    // scratch pointers; relocate those constant-bank u64 addresses as well.
    const uint32_t robust_fields[2] = {abi::ROBUST_NULL_LOAD_ADDR,
                                       abi::ROBUST_NULL_STORE_ADDR};
    for (uint32_t off : robust_fields) {
        if (static_cast<uint64_t>(off) + 8 > constants->size()) continue;
        uint64_t addr = 0;
        std::memcpy(&addr, constants->data() + off, 8);
        if (addr == 0) continue;
        uint64_t mapped = 0;
        if (!map_address(rel, addr, abi::ROBUST_NULL_SCRATCH_BYTES, &mapped,
                         error)) {
            if (error)
                *error = "robust scratch pointer at constant offset " +
                         std::to_string(off) + ": " + *error;
            return false;
        }
        std::memcpy(constants->data() + off, &mapped, 8);
    }
    // Sampled-image descriptors live at TEXTURE_DESCRIPTOR_TABLE + slot*48.
    // Only the u64 texel base is a device address; relocate it so the shader's
    // constant-bank LDC/TEX path sees the image address.
    for (uint32_t slot = 0; slot < abi::TEXTURE_DESCRIPTOR_MAX; ++slot) {
        const uint32_t off =
            abi::TEXTURE_DESCRIPTOR_TABLE + slot * abi::TEXTURE_DESCRIPTOR_BYTES;
        if (off + abi::TEXTURE_DESCRIPTOR_BYTES > constants->size()) break;
        uint64_t base = 0;
        uint32_t width = 0, height = 0, pitch = 0, format = 0;
        uint32_t mip_word = 0, flags = 0;
        std::memcpy(&base, constants->data() + off + abi::TEXTURE_TEXEL_BASE, 8);
        std::memcpy(&width, constants->data() + off + abi::TEXTURE_WIDTH, 4);
        std::memcpy(&height, constants->data() + off + abi::TEXTURE_HEIGHT, 4);
        std::memcpy(&pitch, constants->data() + off + abi::TEXTURE_ROW_PITCH, 4);
        std::memcpy(&format, constants->data() + off + abi::TEXTURE_FORMAT, 4);
        std::memcpy(&mip_word, constants->data() + off + abi::TEXTURE_MIP_COUNT, 4);
        std::memcpy(&flags, constants->data() + off + abi::TEXTURE_FLAGS, 4);
        if (base == 0) continue;
        uint32_t mip_stride_word = 0;
        std::memcpy(&mip_stride_word,
                    constants->data() + off + abi::TEXTURE_MIP_STRIDE, 4);
        const uint32_t mip_low = mip_word & 0xffffu;
        const bool layer_stride_mode =
            (mip_low & abi::TEXTURE_MIP_COUNT_LAYER_STRIDE) != 0;
        const uint32_t mips_raw =
            mip_low & abi::TEXTURE_MIP_COUNT_VALUE_MASK;
        const uint32_t mips = mips_raw <= 1 ? 1u : mips_raw;
        const bool arrayed = (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
        const bool cube = (flags & abi::TEXTURE_FLAG_CUBE) != 0;
        const bool volume = (flags & abi::TEXTURE_FLAG_VOLUME) != 0;
        const uint32_t depth = volume ? (mip_word >> 16) : 1u;
        const uint32_t layers =
            (arrayed || cube) ? (mip_word >> 16) : 1u;
        const bool astc_fmt = tex::is_astc_format(format);
        const bool astc_hdr_f16 = tex::is_astc_hdr_f16_format(format);
        const bool astc_any = astc_fmt || astc_hdr_f16;
        // Additive generic descriptor IDs 128..166 use the shared bpp
        // metadata (UNORM/SNORM/UINT/SINT/SFLOAT texel sizes).
        const bool generic_fmt = aurora::texfmt::is_generic_id(format);
        const bool compressed = !generic_fmt &&
            ((format >= 4 && format <= 11) || astc_any);
        const bool ycbcr_fmt =
            !generic_fmt && ycbcr::texture_is_ycbcr_format(format);
        uint32_t bw = 4, bh = 4, block_bytes = 0, bpp = 4;
        if (generic_fmt) {
            bpp = aurora::texfmt::generic_bpp(format);
        } else if (ycbcr_fmt) {
            bpp = ycbcr::texture_ycbcr_bytes_per_sample(format);
        } else if (format >= 4 && format <= 11) {
            block_bytes = (format == 6 || format == 7 || format == 8 ||
                           format == 9 || format == 11) ? 16u : 8u;
        } else if (astc_any) {
            block_bytes = 16;
            tex::astc_block_dims(format, &bw, &bh);
        } else if (format == abi::TEXTURE_FORMAT_R8_UNORM) {
            bpp = 1;
        } else if (format == abi::TEXTURE_FORMAT_R16_UNORM ||
                   format == abi::TEXTURE_FORMAT_D16_UNORM) {
            bpp = 2;
        } else if (abi::texture_format_is_input_depth_stencil(format)) {
            bpp = abi::texture_format_input_bytes(format);
        } else if (abi::texture_format_is_vulkan_magic(format)) {
            const VkFormat vf = static_cast<VkFormat>(
                abi::texture_format_vulkan_payload(format));
            const uint32_t fbpp = aurora::fmt::bytes_per_texel(vf);
            if (fbpp != 0) bpp = fbpp;
        }
        uint64_t layer_bytes = 0;
        for (uint32_t m = 0; m < mips; ++m) {
            const uint32_t w = std::max(1u, width >> m);
            const uint32_t h = std::max(1u, height >> m);
            const uint32_t d =
                volume ? std::max(1u, depth >> m) : 1u;
            const uint32_t row_pitch =
                m == 0 ? pitch
                       : (compressed
                              ? ((w + bw - 1) / bw) * block_bytes
                              : w * bpp);
            const uint32_t rows =
                compressed ? (h + bh - 1) / bh : h;
            layer_bytes += static_cast<uint64_t>(row_pitch) * rows * d;
        }
        const uint64_t ycbcr_raw_bytes =
            ycbcr_fmt ? ycbcr::texture_ycbcr_image_bytes(format, width, height,
                                                         pitch)
                      : 0ull;
        if (ycbcr_fmt) {
            layer_bytes = ycbcr_raw_bytes;
        }
        uint64_t range;
        if (ycbcr_fmt) {
            if (arrayed) {
                // Arrayed YCbCr image layers are padded to 64-byte alignment
                // in the ICD image layout; a single-layer view uses the raw
                // layer size from its shifted base.
                const uint64_t aligned = (ycbcr_raw_bytes + 63ull) & ~63ull;
                const uint64_t span_layers =
                    layers ? static_cast<uint64_t>(layers - 1) : 0ull;
                range = span_layers * aligned + ycbcr_raw_bytes;
            } else {
                range = ycbcr_raw_bytes;
            }
        } else if (layer_stride_mode && mip_stride_word != 0 &&
            (arrayed || cube) && !volume) {
            // Layer-stride mode: the view base points at its base mip inside
            // the first view layer; layers are `mip_stride_word` bytes apart
            // and the view's packed mips end within the final view layer.
            const uint64_t span_layers =
                layers ? static_cast<uint64_t>(layers - 1) : 0ull;
            range = span_layers * static_cast<uint64_t>(mip_stride_word) +
                    layer_bytes;
        } else {
            range =
                layer_bytes * (layers ? static_cast<uint64_t>(layers) : 1ull);
        }
        uint64_t mapped = 0;
        if (!map_address(rel, base, range, &mapped, error)) {
            if (error)
                *error = "texture descriptor slot " + std::to_string(slot) +
                         ": " + *error;
            return false;
        }
        std::memcpy(constants->data() + off + abi::TEXTURE_TEXEL_BASE, &mapped,
                    8);
    }
    // Storage-image descriptors live at STORAGE_IMAGE_DESCRIPTOR_TABLE +
    // slot*32 and carry the texel base in their first u64.
    for (uint32_t slot = 0; slot < abi::STORAGE_IMAGE_DESCRIPTOR_MAX; ++slot) {
        const uint32_t off = abi::STORAGE_IMAGE_DESCRIPTOR_TABLE +
                             slot * abi::STORAGE_IMAGE_DESCRIPTOR_BYTES;
        if (off + abi::STORAGE_IMAGE_DESCRIPTOR_BYTES > constants->size())
            break;
        uint64_t base = 0;
        uint32_t pitch = 0, height = 0, depth = 0;
        std::memcpy(&base, constants->data() + off + abi::STORAGE_IMAGE_BASE,
                    8);
        std::memcpy(&pitch,
                    constants->data() + off + abi::STORAGE_IMAGE_ROW_PITCH, 4);
        std::memcpy(&height,
                    constants->data() + off + abi::STORAGE_IMAGE_HEIGHT, 4);
        std::memcpy(&depth,
                    constants->data() + off + abi::STORAGE_IMAGE_DEPTH, 4);
        if (base == 0) continue;
        const uint64_t range = static_cast<uint64_t>(pitch) * height *
                               (depth ? depth : 1u);
        uint64_t mapped = 0;
        if (!map_address(rel, base, range, &mapped, error)) {
            if (error)
                *error = "storage-image descriptor slot " +
                         std::to_string(slot) + ": " + *error;
            return false;
        }
        std::memcpy(constants->data() + off + abi::STORAGE_IMAGE_BASE,
                    &mapped, 8);
    }
    // Graphics stages carry the staging bases in the constant bank; they are
    // device addresses for the ICD and image addresses for the RTL.
    const uint32_t graphics_bases[2] = {abi::GRAPHICS_IN_BASE,
                                        abi::GRAPHICS_OUT_BASE};
    for (uint32_t off : graphics_bases) {
        uint64_t addr = 0;
        std::memcpy(&addr, constants->data() + off, 8);
        if (addr == 0) continue;
        uint64_t mapped = 0;
        if (!map_address(rel, addr, 1, &mapped, error)) {
            if (error)
                *error = "graphics staging base at constant offset " +
                         std::to_string(off) + ": " + *error;
            return false;
        }
        std::memcpy(constants->data() + off, &mapped, 8);
    }
    return true;
}

bool SimBackendImpl::run_script(Memory& memory, Relocated* rel,
                                const std::string& script, FaultCode* code,
                                std::string* log, std::string* error) {
    *code = FaultCode::Trap;
    if (!write_file(p_.image, rel->image.data(), rel->image.size(), error))
        return false;
    if (!write_file(p_.script, script.data(), script.size(), error))
        return false;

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
                                &term_signal, error);

    log->clear();
    (void)read_file(p_.log, log, nullptr);
    if (const char* verbose = std::getenv("AURORA_SIM_VERBOSE")) {
        if (verbose[0] != '\0' && verbose[0] != '0' && !log->empty())
            std::fprintf(stderr, "--- aurora_sim log ---\n%s\n", log->c_str());
    }

    if (run < 0) {
        *error = "cannot run the simulator: " + *error;
        return false;
    }
    if (run > 0) {
        p_.keep = true;
        *code = FaultCode::WatchdogTimeout;
        *error = "simulator exceeded " + std::to_string(sim_timeout_ms()) +
                 " ms (AURORA_SIM_TIMEOUT_MS); log " + p_.log + ": " +
                 one_line_tail(*log, 800);
        return false;
    }
    if (term_signal != 0) {
        p_.keep = true;
        *error = "simulator killed by signal " + std::to_string(term_signal) +
                 ": " + one_line_tail(*log, 800);
        return false;
    }

    uint32_t status = 0;
    const bool have_status = last_status(*log, &status);
    if (exit_code != 0 || !have_status || (status & 0x2u) == 0 ||
        (status & 0x4u) != 0) {
        p_.keep = true;
        if (exit_code == 2 || log->find("TIMEOUT") != std::string::npos)
            *code = FaultCode::WatchdogTimeout;
        else if (const size_t fp = log->rfind("fault: code=");
                 fp != std::string::npos) {
            char* end = nullptr;
            const unsigned long fc =
                std::strtoul(log->c_str() + fp + 12, &end, 10);
            if (fc >= 1 && fc <= 7)
                *code = static_cast<FaultCode>(fc);
        }
        std::string what = "simulator script failed (exit " +
                           std::to_string(exit_code) + ")";
        if (term_signal == 0 && have_status)
            what += ", status=" + hex64(status);
        *error = what + ": " + one_line_tail(*log, 800);
        return false;
    }

    // ---- Reload --save device.bin and copy allocations back -----------------
    const int fd = open(p_.device.c_str(), O_RDONLY);
    if (fd < 0) {
        *error = "the simulator did not write '" + p_.device +
                 "' (does it implement --save?)";
        return false;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 0 ||
        static_cast<uint64_t>(sb.st_size) != kImageBytes) {
        close(fd);
        *error = "'" + p_.device + "' is not a full 256 MiB image";
        return false;
    }
    void* mapping = mmap(nullptr, static_cast<size_t>(kImageBytes), PROT_READ,
                         MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) {
        *error = "cannot map the saved simulator image: " +
                 std::string(std::strerror(errno));
        return false;
    }
    const uint8_t* saved = static_cast<const uint8_t*>(mapping);
    for (const Memory::RegionInfo& r : memory.regions()) {
        auto placement = rel->placements.find(r.base);
        if (placement == rel->placements.end()) {
            munmap(mapping, static_cast<size_t>(kImageBytes));
            *error = "allocation " + hex64(r.base) +
                     " was released during the simulator run";
            return false;
        }
        std::string host_err;
        void* host = memory.host_pointer(r.base, r.size, &host_err);
        if (!host) {
            munmap(mapping, static_cast<size_t>(kImageBytes));
            *error = "cannot write back device allocation " + hex64(r.base) +
                     ": " + host_err;
            return false;
        }
        std::memcpy(host, saved + placement->second.image_offset, r.size);
    }
    munmap(mapping, static_cast<size_t>(kImageBytes));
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
        grid[n] = kernel.launch.grid[n];
        block[n] = kernel.launch.block[n];
        if (grid[n] == 0 || grid[n] > kMaxGrid) {
            return failure(FaultCode::IllegalInstruction,
                           "dispatch grid axis " + std::to_string(n) + " = " +
                               std::to_string(grid[n]) +
                               " is outside the RTL range 1.." +
                               std::to_string(kMaxGrid));
        }
        if (block[n] == 0 || block[n] > kMaxThreads) {
            return failure(FaultCode::IllegalInstruction,
                           "workgroup axis " + std::to_string(n) + " = " +
                               std::to_string(block[n]) +
                               " is outside the RTL range 1.." +
                               std::to_string(kMaxThreads));
        }
    }
    const uint64_t block_total =
        static_cast<uint64_t>(block[0]) * block[1] * block[2];
    if (block_total == 0 || block_total > kMaxThreads) {
        return failure(FaultCode::IllegalInstruction,
                       "workgroup size " + std::to_string(block_total) +
                           " exceeds the RTL's " + std::to_string(kMaxThreads) +
                           " threads (4 warps x 32 lanes)");
    }
    const uint64_t grid_total =
        static_cast<uint64_t>(grid[0]) * grid[1] * grid[2];
    if (grid_total > 0xFFFFFFFFull) {
        return failure(FaultCode::IllegalInstruction,
                       "total workgroup count overflows the RTL 32-bit "
                       "workgroup index");
    }
    // ---- Relocate every live allocation into the simulator image -----------
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err))
        return failure(FaultCode::PageFault, err);

    std::vector<uint8_t> constants = kernel.constants;
    if (constants.size() < abi::CONST_BANK_BYTES)
        constants.resize(abi::CONST_BANK_BYTES, 0);
    // G5.xb: direct backend launches do not pass through the ICD; publish the
    // live-allocation window for the compiler-emitted BDA range guard when the
    // caller left the fields zero.
    {
        uint64_t bda_base = 0, bda_limit = 0;
        std::memcpy(&bda_base, constants.data() + abi::BDA_VALID_BASE, 8);
        std::memcpy(&bda_limit, constants.data() + abi::BDA_VALID_LIMIT, 8);
        if (bda_limit == 0 && memory.live_allocations() != 0) {
            uint64_t lo = UINT64_MAX, hi = 0;
            for (const Memory::RegionInfo& r : memory.regions()) {
                if (r.base < lo) lo = r.base;
                if (r.base + r.size > hi) hi = r.base + r.size;
            }
            if (lo != UINT64_MAX && hi > lo) {
                std::memcpy(constants.data() + abi::BDA_VALID_BASE, &lo, 8);
                std::memcpy(constants.data() + abi::BDA_VALID_LIMIT, &hi, 8);
            }
        }
    }
    if (!relocate_constant_addresses(&constants, rel, &err))
        return failure(FaultCode::PageFault, err);
    std::memcpy(rel.image.data() + kConstBase, constants.data(),
                abi::CONST_BANK_BYTES);
    std::memcpy(rel.image.data() + kCodeBase, kernel.code.data(),
                static_cast<size_t>(code_bytes));

    std::string prot_pre;
    bool prot_active = false;
    if (!protected_prelude(rel, kernel.protected_operation, &prot_pre,
                           &prot_active, &err))
        return failure(FaultCode::ProtectedMemory, err);
    std::string stats_pre, stats_post;
    if (kernel.pipeline_stats_addr != 0 && kernel.pipeline_stats_mask != 0) {
        uint64_t simg = 0;
        const uint64_t words = popcount_mask(kernel.pipeline_stats_mask);
        if (!map_address(rel, kernel.pipeline_stats_addr, words * 8ull, &simg,
                         &err)) {
            return failure(FaultCode::PageFault,
                           "pipeline-statistics result: " + err);
        }
        stats_pre = "W " + hex64(kPsAddr) + " " + hex64(simg) + "\n" +
                    "W " + hex64(kPsMask) + " " +
                    std::to_string(kernel.pipeline_stats_mask) + "\n" +
                    "W " + hex64(kPsKind) + " " +
                    std::to_string(kernel.pipeline_stats_kind) + "\n";
        // Flush the L2 after the hardware read-modify-write so the saved
        // device image contains the updated query result words.
        stats_post = "W " + hex64(kPsCmd) + " " +
                     std::to_string(kPsCmdAdd) + "\n" + "X " +
                     hex64(kPsStatus) + " " +
                     std::to_string(kPsStatusDoneNoFault) + " " +
                     std::to_string(kPsStatusWantDone) + "\n" +
                     "W 0x1300 3\nC 5\nX 0x1304 2 0\n" + "W " +
                     hex64(kPsMask) + " 0\n";
    }
    std::string script = prot_pre + stats_pre;
    if (grid[1] == 1 && grid[2] == 1 && block[1] == 1 && block[2] == 1) {
        script += "L " + hex64(kCodeBase) + " " +
                  std::to_string(grid[0]) + " " +
                  std::to_string(block[0]) + " " + hex64(kConstBase) +
                  " " + std::to_string(kernel.entry_pc) + "\n";
    } else {
        script += "L3 " + hex64(kCodeBase) + " " +
                  std::to_string(grid[0]) + " " + std::to_string(grid[1]) +
                  " " + std::to_string(grid[2]) + " " +
                  std::to_string(block[0]) + " " + std::to_string(block[1]) +
                  " " + std::to_string(block[2]) + " " + hex64(kConstBase) +
                  " " + std::to_string(kernel.entry_pc) + "\n";
    }
    script += stats_post;
    if (prot_active) script += protected_postlude();
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (run_code == FaultCode::Trap &&
            log.find("fault: code=") == std::string::npos &&
            log.find("script: kernel FAULT") != std::string::npos) {
            // The `L`/`L3` script command returns as soon as it observes the
            // fault bit, before main prints the ISA code.  Re-drive the
            // already-relocated launch with raw host-register writes and an
            // `X` wait on the done bit (status 0x6 has done+fault, so mask 2
            // stops) so main reaches its status diagnostics and emits
            // `fault: code=` for the FaultCode mapping below.
            std::string diag;
            auto wreg = [&](uint32_t addr, uint64_t value) {
                diag += "W " + hex64(addr) + " " + hex64(value) + "\n";
            };
            wreg(0x10u, kCodeBase);            // code base
            wreg(0x14u, kConstBase);           // constant-bank base
            if (grid[1] == 1 && grid[2] == 1 &&
                block[1] == 1 && block[2] == 1) {
                wreg(0x18u, grid[0]);          // legacy 1-D grid
                wreg(0x1cu, block[0]);         // legacy 1-D block
            } else {
                wreg(0x1664u, grid[0]);        // REG_GRID_X
                wreg(0x1668u, grid[1]);        // REG_GRID_Y
                wreg(0x166cu, grid[2]);        // REG_GRID_Z
                wreg(0x1670u, block[0]);       // REG_BLOCK_X
                wreg(0x1674u, block[1]);       // REG_BLOCK_Y
                wreg(0x1678u, block[2]);       // REG_BLOCK_Z
            }
            wreg(0x20u, kernel.entry_pc);      // entry PC
            wreg(0x0cu, 0x3u);                 // launch control
            diag += "X 0x8 0x2 0x2\n";
            FaultCode diag_code = FaultCode::Trap;
            std::string diag_log;
            std::string diag_err;
            if (!run_script(memory, &rel, diag, &diag_code, &diag_log,
                            &diag_err))
                return failure(diag_code, diag_err);
        }
        return failure(run_code, err);
    }
    if (prot_active) {
        std::string perr;
        if (!check_protected_faults(log, &perr))
            return failure(FaultCode::ProtectedMemory, perr);
    }

    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: kernel done in ", &cycles)) {
        uint64_t total = 0;
        if (find_u64_after(log, "cycles=", &total)) cycles = total;
    }

    std::fprintf(stderr,
                 "aurora-sim: kernel '%s': %u workgroup(s) x %u thread(s), "
                 "cycles=%llu, image=%zu bytes\n",
                 kernel.name.empty() ? "<unnamed>" : kernel.name.c_str(),
                 static_cast<unsigned>(grid_total),
                 static_cast<unsigned>(block_total),
                 static_cast<unsigned long long>(cycles),
                 rel.image.size());

    DispatchResult result =
        DispatchResult::success(cycles, static_cast<uint32_t>(grid_total));
    result.cycles = cycles;
    return result;
}

// ---------------------------------------------------------------------------
// RTL graphics: fixed-function rasterizer, fragment shader and ROP
// ---------------------------------------------------------------------------

DispatchResult SimBackendImpl::rasterize(const RasterJob& job, Memory& memory) {
    if (!job.assemble && job.triangle_count == 0)
        return DispatchResult::success(0, 0);
    if (job.width == 0 || job.height == 0 || job.width > 4096 ||
        job.height > 4096) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL rasterizer accepts 1..4096 pixel targets");
    }
    if (job.samples != 1 && job.samples != 4 && job.samples != 8) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL rasterizer supports 1x, 4x or fixed-pattern "
                       "8x only (got " +
                           std::to_string(job.samples) + ")");
    }
    if (job.sample_shading && job.samples != 4 && job.samples != 8) {
        return failure(FaultCode::IllegalInstruction,
                       "sample-rate shading is defined for 4x/8x MSAA only");
    }
    if (job.shaded_samples != 0 && !job.sample_shading) {
        return failure(FaultCode::IllegalInstruction,
                       "a shaded sample count requires sample-rate shading");
    }
    if (job.sample_shading && job.shaded_samples > job.samples) {
        return failure(FaultCode::IllegalInstruction,
                       "the shaded sample count cannot exceed the sample "
                       "count");
    }
    if (job.topology > 9) {
        return failure(FaultCode::IllegalInstruction,
                       "primitive assembly supports triangle/point/line "
                       "lists, strips, fans and adjacency variants only");
    }
    const bool strip_topology = job.topology == 1 || job.topology == 2 ||
                                job.topology == 5 || job.topology == 7 ||
                                job.topology == 9;
    // List restart (topologies 0/3/4/6/8) is enabled only by the ICD when
    // VK_EXT_primitive_topology_list_restart's
    // primitiveTopologyListRestart feature is enabled at device creation;
    // the assembler itself has no extra configuration bit beyond the
    // existing per-draw `<restart>` flag.
    const bool list_restart_topology =
        job.topology == 0 || job.topology == 3 || job.topology == 4 ||
        job.topology == 6 || job.topology == 8;
    if (job.primitive_restart &&
        !strip_topology && !list_restart_topology) {
        return failure(FaultCode::IllegalInstruction,
                       "primitive restart is defined for supported list, "
                       "strip and fan topologies only");
    }
    if (job.prim_kind > 2) {
        return failure(FaultCode::IllegalInstruction,
                       "raster primitive kind must be 0, 1 or 2");
    }
    if (job.polygon_mode > 2u) {
        return failure(FaultCode::IllegalInstruction,
                       "raster polygon mode must be 0, 1 or 2");
    }
    if (job.prim_kind != 0) {
        if (job.samples != 1) {
            return failure(FaultCode::IllegalInstruction,
                           "point/line rasterization supports 1x only");
        }
        if (job.derivatives) {
            return failure(FaultCode::IllegalInstruction,
                           "fragment derivatives are not supported for "
                           "points or lines");
        }
    }
    if (job.prim_kind == 0 && job.polygon_mode != 0) {
        if (job.samples != 1) {
            return failure(FaultCode::IllegalInstruction,
                           "non-fill polygon rasterization supports 1x only");
        }
        if (job.derivatives) {
            return failure(FaultCode::IllegalInstruction,
                           "fragment derivatives are not supported for "
                           "non-fill polygon modes");
        }
    }
    const bool point_mode = job.prim_kind == 1 ||
                            (job.prim_kind == 0 && job.polygon_mode == 2);
    if (point_mode && job.point_size_offset == 0 &&
        (job.point_size < 65536u || job.point_size > (64u << 16) ||
         (job.point_size & 0xFFFu) != 0u)) {
        return failure(FaultCode::IllegalInstruction,
                       "PointSize must be 1.0..64.0 in 1/16-pixel steps");
    }
    const bool line_mode = job.prim_kind == 2 ||
                           (job.prim_kind == 0 && job.polygon_mode == 1);
    if (line_mode &&
        (job.line_width < 65536u || job.line_width > (8u << 16) ||
         (job.line_width & 0xFFFu) != 0u)) {
        return failure(FaultCode::IllegalInstruction,
                       "LineWidth must be 1.0..8.0 in 1/16-pixel steps");
    }
    if (job.indexed && job.index_format > 2) {
        return failure(FaultCode::IllegalInstruction,
                       "indexed primitive assembly supports UINT8/UINT16/UINT32 "
                       "indices only");
    }
    if (job.clip_distance_count > 8 || job.cull_distance_count > 8 ||
        job.clip_distance_count + job.cull_distance_count > 8) {
        return failure(FaultCode::IllegalInstruction,
                       "user ClipDistance/CullDistance supports at most 8 "
                       "planes each and 8 combined");
    }
    if ((job.clip_distance_count != 0 || job.cull_distance_count != 0) &&
        !job.assemble) {
        return failure(FaultCode::IllegalInstruction,
                       "user ClipDistance/CullDistance requires primitive "
                       "assembly");
    }
    if (job.clip_distance_count != 0 &&
        ((job.clip_distance_offset % 4) != 0 ||
         job.clip_distance_offset + 32u > job.in_stride)) {
        return failure(FaultCode::IllegalInstruction,
                       "the vertex ClipDistance block must be a 4-byte "
                       "aligned 32-byte region inside the vertex record");
    }
    if (job.cull_distance_count != 0 &&
        ((job.cull_distance_offset % 4) != 0 ||
         job.cull_distance_offset + 32u > job.in_stride)) {
        return failure(FaultCode::IllegalInstruction,
                       "the vertex CullDistance block must be a 4-byte "
                       "aligned 32-byte region inside the vertex record");
    }
    if (job.attr16 & ~0xFu) {
        return failure(FaultCode::IllegalInstruction,
                       "16-bit varying flags cover blocks 0..3 only");
    }
    if (job.attr16) {
        const uint32_t offsets[4] = {job.attr_offset, job.attr2_offset,
                                     job.attr3_offset, job.attr4_offset};
        for (uint32_t i = 0; i < 4; ++i) {
            if ((job.attr16 & (1u << i)) && offsets[i] == 0) {
                return failure(FaultCode::IllegalInstruction,
                               "16-bit varying flag set for an absent "
                               "attribute block");
            }
        }
    }
    if (job.assemble && job.instance_count == 0) {
        return failure(FaultCode::IllegalInstruction,
                       "primitive assembly needs at least one instance");
    }
    if (job.assemble && job.instance_count > 1 &&
        job.instance_stride <
            static_cast<uint64_t>(job.vertex_count) * job.in_stride) {
        return failure(FaultCode::IllegalInstruction,
                       "the per-instance vertex stride is smaller than one "
                       "instance's vertex record block");
    }
    const bool has_viewport_index = job.viewport_index_offset != 0;
    if (has_viewport_index) {
        if (!job.assemble) {
            return failure(FaultCode::IllegalInstruction,
                           "ViewportIndex per-primitive selection requires "
                           "primitive assembly");
        }
        if (job.viewport_count < 1 || job.viewport_count > 16 ||
            job.viewports.size() != job.viewport_count ||
            job.scissors.size() != job.viewport_count) {
            return failure(FaultCode::IllegalInstruction,
                           "multiViewport needs 1..16 matching viewport and "
                           "scissor slots");
        }
        if ((job.viewport_index_offset % 4) != 0 ||
            job.viewport_index_offset + 4u > job.in_stride) {
            return failure(FaultCode::IllegalInstruction,
                           "the vertex ViewportIndex field must be a 4-byte "
                           "aligned int32 inside the vertex output record");
        }
        for (const RtlViewportSlot& v : job.viewports) {
            if (v.width <= 0 || v.height == 0) {
                return failure(FaultCode::IllegalInstruction,
                               "multiViewport width must be positive and "
                               "height non-zero (negative height flips Y)");
            }
        }
    } else if (job.assemble && job.per_triangle_scissor) {
        return failure(FaultCode::IllegalInstruction,
                       "the per-triangle scissor line requires a non-zero "
                       "viewport index offset");
    }
    const bool tri_scissor_line =
        has_viewport_index || job.per_triangle_scissor;
    std::string err;
    Relocated rel;
    if (!build_relocated(memory, &rel, &err))
        return failure(FaultCode::PageFault, err);
    if (has_viewport_index) {
        std::vector<uint32_t> table(16u * 16u, 0);
        for (uint32_t i = 0; i < job.viewport_count; ++i) {
            uint32_t* e = table.data() + i * 16u;
            const RtlViewportSlot& v = job.viewports[i];
            const RtlScissorSlot& sc = job.scissors[i];
            e[0] = static_cast<uint32_t>(v.x);
            e[1] = static_cast<uint32_t>(v.y);
            e[2] = static_cast<uint32_t>(v.width);
            e[3] = static_cast<uint32_t>(v.height);
            e[4] = static_cast<uint32_t>(v.depth_min);
            e[5] = static_cast<uint32_t>(v.depth_max);
            e[6] = static_cast<uint32_t>(sc.x);
            e[7] = static_cast<uint32_t>(sc.y);
            e[8] = sc.width;
            e[9] = sc.height;
        }
        std::memcpy(rel.image.data() + kViewportTable, table.data(),
                    table.size() * sizeof(uint32_t));
    }
    uint64_t vb = 0, frag = 0, count = 0;
    uint64_t tri = 0, tri_count = 0, tv = 0, ib = 0;
    uint32_t assembled = job.triangle_count;
    if (job.assemble) {
        if (job.vertex_count == 0 || job.in_stride < 16 ||
            (job.in_stride % 16) != 0) {
            return failure(FaultCode::IllegalInstruction,
                           "primitive assembly needs a vertex count and a "
                           "16-byte-multiple vertex stride");
        }
        if (job.prim_count > (0xFFFFFFFFu / 16u) ||
            static_cast<uint64_t>(job.prim_count) * job.instance_count >
                (0xFFFFFFFFu / 16u)) {
            return failure(FaultCode::IllegalInstruction,
                           "primitive count overflows the triangle record "
                           "budget");
        }
        const uint64_t max_tris =
            static_cast<uint64_t>(job.prim_count) * 16u *
            job.instance_count;
        const uint64_t tri_stride = (job.attr3_offset ? 256u
                                     : job.attr2_offset ? 192u : 128u) +
                                    (job.point_size_offset ? 64u : 0u) +
                                    (tri_scissor_line ? 64u : 0u);
        const uint64_t vertex_span =
            static_cast<uint64_t>(job.vertex_count) * job.in_stride;
        const uint64_t instance_span =
            (static_cast<uint64_t>(job.instance_count) - 1u) *
                job.instance_stride + vertex_span;
        if (!map_address(rel, job.vertex_base, instance_span, &vb, &err)) {
            return failure(FaultCode::PageFault,
                           "assembler vertex buffer: " + err);
        }
        if (max_tris &&
            !map_address(rel, job.triangle_base, max_tris * tri_stride, &tri,
                         &err)) {
            return failure(FaultCode::PageFault,
                           "assembler triangle buffer: " + err);
        }
        if (!map_address(rel, job.triangle_count_addr, 4, &tri_count, &err)) {
            return failure(FaultCode::PageFault,
                           "assembler triangle count: " + err);
        }
        if (!map_address(rel, job.tv_base,
                         static_cast<uint64_t>(job.vertex_count) * 32u, &tv,
                         &err)) {
            return failure(FaultCode::PageFault,
                           "assembler transformed vertices: " + err);
        }
        if (job.indexed) {
            const uint64_t index_size =
                job.index_format == 2u ? 1u
                : job.index_format == 1u ? 4u
                                         : 2u;
            if (index_size > 1u &&
                (job.index_base % index_size) != 0u) {
                return failure(FaultCode::IllegalInstruction,
                               "assembler index buffer base is not aligned "
                               "to the index element size");
            }
            const uint64_t span =
                (static_cast<uint64_t>(job.index_first) +
                 static_cast<uint64_t>(job.index_count)) * index_size;
            if (!map_address(rel, job.index_base, span ? span : 1u, &ib,
                             &err)) {
                return failure(FaultCode::PageFault,
                               "assembler index buffer: " + err);
            }
        }
    } else {
        const uint64_t tri_stride = (job.attr3_offset ? 256u
                                     : job.attr2_offset ? 192u : 128u) +
                                    (job.point_size_offset ? 64u : 0u) +
                                    (tri_scissor_line ? 64u : 0u);
        if (!map_address(rel, job.vertex_base,
                         static_cast<uint64_t>(job.triangle_count) *
                             tri_stride, &vb, &err)) {
            return failure(FaultCode::PageFault,
                           "raster vertex buffer: " + err);
        }
    }
    const bool raster_msaa = job.samples == 4 || job.samples == 8;
    const bool raster_ext = job.attr3_offset != 0 || job.attr4_offset != 0;
    const uint64_t raster_record_bytes =
        64u + (raster_msaa ? 64u : 0u) + (job.derivatives ? 64u : 0u) +
        (raster_ext ? 64u : 0u);
    if (!map_address(rel, job.fragment_base, raster_record_bytes, &frag, &err))
        return failure(FaultCode::PageFault, "raster fragment buffer: " + err);
    if (!map_address(rel, job.count_addr, 4, &count, &err))
        return failure(FaultCode::PageFault, "raster count word: " + err);

    // A script that launches no kernel never sets STATUS.done and the harness
    // then exits non-zero.  Prime the status with a one-word EXIT kernel so a
    // raster-only job is an ordinary successful script.
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);

    std::string prot_pre;
    bool prot_active = false;
    if (!protected_prelude(rel, job.protected_operation, &prot_pre,
                           &prot_active, &err))
        return failure(FaultCode::ProtectedMemory, err);
    std::string rstats_pre, rstats_post;
    if (job.pipeline_stats_addr != 0 && job.pipeline_stats_mask != 0) {
        uint64_t simg = 0;
        const uint64_t words = popcount_mask(job.pipeline_stats_mask);
        if (!map_address(rel, job.pipeline_stats_addr, words * 8ull, &simg,
                         &err))
            return failure(FaultCode::PageFault,
                           "pipeline-statistics result: " + err);
        rstats_pre = "W " + hex64(kPsAddr) + " " + hex64(simg) + "\n" +
                     "W " + hex64(kPsMask) + " " +
                     std::to_string(job.pipeline_stats_mask) + "\n" +
                     "W " + hex64(kPsKind) + " 0\n";
        rstats_post = "W " + hex64(kPsCmd) + " " +
                      std::to_string(kPsCmdAdd) + "\n" + "X " +
                      hex64(kPsStatus) + " " +
                      std::to_string(kPsStatusDoneNoFault) + " " +
                      std::to_string(kPsStatusWantDone) + "\n" +
                      "W 0x1300 3\nC 5\nX 0x1304 2 0\n" + "W " +
                      hex64(kPsMask) + " 0\n";
    }
    std::string script = prot_pre + rstats_pre + "L " + hex64(kCodeBase) +
                         " 1 1 " + hex64(kConstBase) + " 0\n";
    if (job.assemble) {
        script += "A " + hex64(vb) + " " + std::to_string(job.vertex_count) +
                  " " + std::to_string(job.in_stride) + " " + hex64(tri) + " " +
                  hex64(tri_count) + " " + hex64(tv) + " " +
                  std::to_string(job.viewport_x) + " " +
                  std::to_string(job.viewport_y) + " " +
                  std::to_string(job.viewport_w) + " " +
                  std::to_string(job.viewport_h) + " " +
                  std::to_string(job.depth_min) + " " +
                  std::to_string(job.depth_max) + " " +
                  std::to_string((job.cull_front ? 1u : 0u) |
                                 (job.cull_back ? 2u : 0u)) + " " +
                  std::to_string(job.front_ccw ? 1 : 0) + " " +
                  std::to_string(job.provoking_last ? 1 : 0) + " " +
                  std::to_string(job.guard) + " " +
                  std::to_string(job.payload_offset) + " " + hex64(frag) + " " +
                  hex64(count) + " " + std::to_string(job.width) + " " +
                  std::to_string(job.height) + " " +
                  std::to_string(job.scissor_x) + " " +
                  std::to_string(job.scissor_y) + " " +
                  std::to_string(job.scissor_w) + " " +
                  std::to_string(job.scissor_h) + " " +
                  std::to_string(job.attr_offset) + " " +
                  std::to_string(job.attr2_offset) + " " +
                  std::to_string(job.interp_mode) + " " +
                  std::to_string(job.samples) + " " +
                  std::to_string(job.derivatives ? 1 : 0) + " " +
                  std::to_string(job.sample_shading ? 1 : 0) + " " +
                  std::to_string(job.shaded_samples) +
                  ((job.attr3_offset != 0 || job.attr4_offset != 0)
                       ? " V " + std::to_string(job.attr3_offset) + " " +
                             std::to_string(job.attr4_offset)
                       : std::string()) +
                  " H " + std::to_string(job.attr16) +
                  " K " + std::to_string(job.prim_kind) + " " +
                  std::to_string(job.point_size) + " " +
                  std::to_string(job.line_width) +
                  (job.polygon_mode ? " G " +
                                         std::to_string(job.polygon_mode)
                                   : std::string()) +
                  (job.point_size_offset
                       ? " Q " + std::to_string(job.point_size_offset)
                       : std::string()) +
                  (has_viewport_index
                       ? " J " + std::to_string(job.viewport_index_offset) +
                             " " + std::to_string(job.viewport_count) + " " +
                             hex64(kViewportTable)
                       : std::string()) +
                  (job.depth_bias_slope ? " B 1" : std::string()) +
                  ((job.clip_distance_count != 0 ||
                    job.cull_distance_count != 0)
                       ? " C " + std::to_string(job.clip_distance_offset) +
                             " " +
                             std::to_string(job.clip_distance_count) + " " +
                             std::to_string(job.cull_distance_offset) + " " +
                             std::to_string(job.cull_distance_count)
                       : std::string()) +
                  " P " +
                  std::to_string(job.topology) + " " +
                  std::to_string(job.prim_count) + " " +
                  std::to_string(job.indexed ? 1 : 0) + " " + hex64(ib) + " " +
                  std::to_string(job.index_format) + " " +
                  std::to_string(job.index_first) + " " +
                  std::to_string(job.vertex_offset) + " " +
                  std::to_string(job.vertex_base_index) + " " +
                  std::to_string(job.primitive_restart ? 1 : 0) + " " +
                  std::to_string((job.depth_clamp ? 1u : 0u) |
                                 (job.negative_one_to_one ? 2u : 0u)) +
                  " " +
                  std::to_string(job.instance_count) + " " +
                  std::to_string(job.instance_stride) + " I " +
                  std::to_string(job.input_count != 0
                                     ? job.input_count
                                     : (job.indexed ? job.index_count
                                                    : job.vertex_count)) +
                  "\n";
    } else {
        script += "R " + hex64(vb) + " " + std::to_string(job.triangle_count) +
                  " " + hex64(frag) + " " + hex64(count) + " " +
                  std::to_string(job.width) + " " +
                  std::to_string(job.height) + " " +
                  std::to_string(job.scissor_x) + " " +
                  std::to_string(job.scissor_y) + " " +
                  std::to_string(job.scissor_w) + " " +
                  std::to_string(job.scissor_h) + " " +
                  std::to_string(job.attr_offset) + " " +
                  std::to_string(job.attr2_offset) + " " +
                  std::to_string(job.interp_mode) + " " +
                  std::to_string(job.samples) + " " +
                  std::to_string(job.derivatives ? 1 : 0) + " " +
                  std::to_string(job.sample_shading ? 1 : 0) + " " +
                  std::to_string(job.shaded_samples) +
                  ((job.attr3_offset != 0 || job.attr4_offset != 0)
                       ? " V " + std::to_string(job.attr3_offset) + " " +
                             std::to_string(job.attr4_offset)
                       : std::string()) +
                  " K " + std::to_string(job.prim_kind) + " " +
                  std::to_string(job.point_size) + " " +
                  std::to_string(job.line_width) +
                  (job.polygon_mode ? " G " +
                                         std::to_string(job.polygon_mode)
                                   : std::string()) +
                  (job.point_size_offset
                       ? " Q " + std::to_string(job.point_size_offset)
                       : std::string()) +
                  (job.per_triangle_scissor ? " J 1" : std::string()) +
                  (job.depth_bias_slope ? " B 1" : std::string()) +
                  "\n";
    }
    script += rstats_post;
    if (prot_active) script += protected_postlude();
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err))
        return failure(run_code, err);
    if (prot_active) {
        std::string perr;
        if (!check_protected_faults(log, &perr))
            return failure(FaultCode::ProtectedMemory, perr);
    }

    if (job.assemble) {
        if (!memory.read(job.triangle_count_addr, &assembled, 4, &err))
            return failure(FaultCode::PageFault,
                           "assembler triangle count readback: " + err);
    }

    uint64_t cycles = 0, frags = 0, asm_cycles = 0;
    (void)find_u64_after(log, "assemble done in ", &asm_cycles);
    (void)find_u64_after(log, "raster done in ", &cycles);
    (void)find_u64_after(log, "frags=", &frags);
    std::fprintf(stderr,
                 "aurora-rtl: raster %u triangle(s) %ux%u: %llu fragment(s), "
                 "%llu cycles\n",
                 assembled, job.width, job.height,
                 static_cast<unsigned long long>(frags),
                 static_cast<unsigned long long>(cycles));
    DispatchResult result = DispatchResult::success(cycles + asm_cycles, 1);
    result.cycles = cycles + asm_cycles;
    result.fragments = frags;
    return result;
}

DispatchResult SimBackendImpl::shade(const ShadeJob& job, Memory& memory) {
    if (job.invocations == 0) return DispatchResult::success(0, 0);
    if (job.fragment.code.empty())
        return failure(FaultCode::IllegalInstruction,
                       "fragment shader has no code");
    if (job.block == 0 || job.block > kMaxThreads) {
        return failure(FaultCode::IllegalInstruction,
                       "fragment shader block size " +
                           std::to_string(job.block) +
                           " outside the RTL 1.." +
                           std::to_string(kMaxThreads) + " thread range");
    }
    const uint64_t code_bytes = job.fragment.code.size() * sizeof(uint64_t);
    if (code_bytes > kCodeLimit - kCodeBase) {
        return failure(FaultCode::IllegalInstruction,
                       "fragment shader code does not fit the 512 KiB code "
                       "region at 1 MiB");
    }
    if (job.fragment.entry_pc % 8 != 0 ||
        static_cast<uint64_t>(job.fragment.entry_pc) >= code_bytes) {
        return failure(FaultCode::IllegalInstruction,
                       "fragment shader entry_pc is outside the code (8-byte "
                       "aligned entries only)");
    }
    std::string isa_error;
    if (!validate_program(job.fragment, &isa_error))
        return failure(FaultCode::IllegalInstruction, isa_error);
    if (job.in_stride == 0 || job.out_stride == 0) {
        return failure(FaultCode::IllegalInstruction,
                       "graphics staging strides must be non-zero");
    }
    const uint32_t grid = (job.invocations + job.block - 1) / job.block;
    if (grid > kMaxGrid) {
        return failure(FaultCode::IllegalInstruction,
                       "fragment shader grid " + std::to_string(grid) +
                           " exceeds the RTL 16-bit GRID register");
    }

    std::vector<uint8_t> constants = job.fragment.constants;
    if (constants.size() < abi::CONST_BANK_BYTES)
        constants.resize(abi::CONST_BANK_BYTES, 0);
    auto put32 = [&](uint32_t off, uint32_t v) {
        std::memcpy(constants.data() + off, &v, 4);
    };
    auto put64 = [&](uint32_t off, uint64_t v) {
        std::memcpy(constants.data() + off, &v, 8);
    };
    put64(abi::GRAPHICS_IN_BASE, job.in_base);
    put32(abi::GRAPHICS_IN_STRIDE, job.in_stride);
    put64(abi::GRAPHICS_OUT_BASE, job.out_base);
    put32(abi::GRAPHICS_OUT_STRIDE, job.out_stride);

    std::string err;
    Relocated rel;
    if (!build_relocated(memory, &rel, &err))
        return failure(FaultCode::PageFault, err);
    if (!relocate_constant_addresses(&constants, rel, &err))
        return failure(FaultCode::PageFault, err);
    std::memcpy(rel.image.data() + kConstBase, constants.data(),
                abi::CONST_BANK_BYTES);
    std::memcpy(rel.image.data() + kCodeBase, job.fragment.code.data(),
                static_cast<size_t>(code_bytes));

    uint64_t in_img = 0, out_img = 0;
    if (!map_address(rel, job.in_base,
                     static_cast<uint64_t>(job.invocations) * job.in_stride,
                     &in_img, &err)) {
        return failure(FaultCode::PageFault, "fragment input staging: " + err);
    }
    if (!map_address(rel, job.out_base,
                     static_cast<uint64_t>(job.invocations) * job.out_stride,
                     &out_img, &err)) {
        return failure(FaultCode::PageFault, "fragment output staging: " + err);
    }

    std::string prot_pre;
    bool prot_active = false;
    if (!protected_prelude(rel, job.protected_operation, &prot_pre,
                           &prot_active, &err))
        return failure(FaultCode::ProtectedMemory, err);
    std::string stats_pre, stats_post;
    if (job.fragment.pipeline_stats_addr != 0 &&
        job.fragment.pipeline_stats_mask != 0) {
        uint64_t simg = 0;
        const uint64_t words = popcount_mask(job.fragment.pipeline_stats_mask);
        if (!map_address(rel, job.fragment.pipeline_stats_addr, words * 8ull,
                         &simg, &err)) {
            return failure(FaultCode::PageFault,
                           "pipeline-statistics result: " + err);
        }
        stats_pre = "W " + hex64(kPsAddr) + " " + hex64(simg) + "\n" +
                    "W " + hex64(kPsMask) + " " +
                    std::to_string(job.fragment.pipeline_stats_mask) + "\n" +
                    "W " + hex64(kPsKind) + " " +
                    std::to_string(job.fragment.pipeline_stats_kind) + "\n";
        stats_post = "W " + hex64(kPsCmd) + " " +
                     std::to_string(kPsCmdAdd) + "\n" + "X " +
                     hex64(kPsStatus) + " " +
                     std::to_string(kPsStatusDoneNoFault) + " " +
                     std::to_string(kPsStatusWantDone) + "\n" +
                     "W 0x1300 3\nC 5\nX 0x1304 2 0\n" + "W " +
                     hex64(kPsMask) + " 0\n";
    }
    std::string script =
        prot_pre + stats_pre + "L " + hex64(kCodeBase) + " " +
        std::to_string(grid) + " " + std::to_string(job.block) + " " +
        hex64(kConstBase) + " " + std::to_string(job.fragment.entry_pc) +
        "\n" + stats_post;
    if (prot_active) script += protected_postlude();
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err))
        return failure(run_code, err);
    if (prot_active) {
        std::string perr;
        if (!check_protected_faults(log, &perr))
            return failure(FaultCode::ProtectedMemory, perr);
    }

    uint64_t cycles = 0;
    (void)find_u64_after(log, "kernel done in ", &cycles);
    std::fprintf(stderr,
                 "aurora-rtl: shade %u invocation(s), %llu cycles\n",
                 job.invocations, static_cast<unsigned long long>(cycles));
    DispatchResult result = DispatchResult::success(cycles, grid);
    result.cycles = cycles;
    return result;
}

DispatchResult SimBackendImpl::rop(const RopJob& job, Memory& memory) {
    if (job.width == 0 || job.height == 0 || job.width > 4096 ||
        job.height > 4096) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL ROP accepts 1..4096 pixel targets");
    }
    if (job.samples != 1 && job.samples != 4 && job.samples != 8) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL ROP supports 1x, 4x or fixed-pattern 8x only "
                       "(got " +
                           std::to_string(job.samples) + ")");
    }
    if (job.early_z && (job.clear_mask & 7u) != 0) {
        return failure(FaultCode::IllegalInstruction,
                       "the RTL early-Z pass is no-clear only (1x/4x/8x)");
    }
    if ((job.alpha_to_coverage || job.alpha_to_one) &&
        ((job.samples != 4 && job.samples != 8) || job.early_z ||
         (job.clear_mask & 7u) != 0)) {
        return failure(FaultCode::IllegalInstruction,
                       "alpha-to-coverage/alpha-to-one require a 4x/8x MSAA "
                       "fragment job (not 1x, clear or early-Z)");
    }
    std::string err;
    Relocated rel;
    if (!build_relocated(memory, &rel, &err))
        return failure(FaultCode::PageFault, err);

    const uint64_t pixels = static_cast<uint64_t>(job.width) * job.height;
    uint64_t frag_img = 0, count_img = 0, color_img = 0, depth_img = 0;
    uint64_t stencil_img = 0, resolve_img = 0;
    const bool clear = (job.clear_mask & 7u) != 0;
    const bool job_msaa = job.samples == 4 || job.samples == 8;
    const uint64_t record_bytes = job_msaa ? 128u : 64u;
    if (!clear) {
        if (!map_address(rel, job.fragment_base, record_bytes, &frag_img,
                         &err))
            return failure(FaultCode::PageFault, "fragment records: " + err);
        if (!map_address(rel, job.count_addr, 4, &count_img, &err))
            return failure(FaultCode::PageFault, "fragment count word: " + err);
    }
    const uint64_t sample_count = job_msaa ? static_cast<uint64_t>(job.samples) : 1u;
    if (job.color_count > 4)
        return failure(FaultCode::IllegalInstruction,
                       "the RTL ROP accepts 0..4 colour attachments");
    // G6.8/G6.9/G6.12: every active attachment is N interleaved samples in
    // its own format (4 bytes/sample, 8 for RGBA16, 16 for RGBA32F, and the
    // bounded 1x narrow targets 1 byte for R8 / 2 for R8G8). Every active
    // attachment is mapped; the ROP script receives each base address and
    // format.
    auto color_bpp_of = [&](uint32_t fmt) -> uint64_t {
        switch (fmt) {
            case 4u: case 32u: case 33u: return 16u;
            case 3u: case 23u: case 24u: case 25u:
            case 29u: case 30u: case 31u: return 8u;
            case 5u: case 10u: case 11u: return 1u;
            case 6u: case 8u: case 9u: case 12u: case 13u:
            case 17u: case 18u: case 19u: return 2u;
            default: return 4u;
        }
    };
    const uint64_t color_bpp = color_bpp_of(job.color_format);
    uint64_t color_img1 = 0, color_img2 = 0, color_img3 = 0;
    // Early-Z is a test-only depth/stencil compaction pass and never
    // accesses colour attachments, so it needs no colour mappings (MRT
    // early-Z jobs carry the target count for the later shade/ROP job).
    const bool color_mapped =
        !job.early_z && job.color_count > 0 &&
        (!clear || (job.clear_mask & 1u));
    if (color_mapped &&
        !map_address(rel, job.color_base, pixels * color_bpp * sample_count,
                     &color_img, &err))
        return failure(FaultCode::PageFault, "colour attachment: " + err);
    const uint64_t color_bpps[4] = {
        color_bpp, color_bpp_of(job.color_format1),
        color_bpp_of(job.color_format2), color_bpp_of(job.color_format3)};
    const uint64_t color_bases[4] = {job.color_base, job.color_base1,
                                     job.color_base2, job.color_base3};
    uint64_t* color_imgs[4] = {&color_img, &color_img1, &color_img2,
                               &color_img3};
    if (color_mapped) {
        for (uint32_t t = 1; t < job.color_count; ++t) {
            if (!map_address(rel, color_bases[t],
                             pixels * color_bpps[t] * sample_count,
                             color_imgs[t], &err))
                return failure(FaultCode::PageFault,
                               "colour attachment " + std::to_string(t) +
                                   ": " + err);
        }
    }
    // D24S8 keeps the stencil byte beside the depth word, so a stencil-only
    // draw/clear still needs the depth line mapped. D32 + separate stencil
    // maps its own u8 buffer below.
    const bool resolve_depth = (job.resolve_depth_mode & 7u) != 0;
    const bool resolve_stencil = (job.resolve_stencil_mode & 7u) != 0;
    // depth_format 5 is S8_UINT stencil-only: its one-byte-per-pixel storage
    // lives at stencil_base with no depth array. Format 2 is D32 + separate
    // stencil; format 1 packs stencil into the depth word (D24S8); format 4
    // is X8_D24 depth-only (top byte preserved) and format 3 is D16 (u16).
    const bool stencil_only = job.depth_format == 5u;
    const bool depth_mapped =
        !stencil_only &&
        (job.depth_enable || (clear && (job.clear_mask & 2u)) ||
         (!clear && job.stencil_enable && job.depth_format == 1u) ||
         (clear && (job.clear_mask & 4u) && job.depth_format == 1u) ||
         (!clear && (resolve_depth || resolve_stencil)));
    const uint64_t depth_bpp = job.depth_format == 3u ? 2u
                             : job.depth_format == 5u ? 1u
                                                      : 4u;
    if (depth_mapped &&
        !map_address(rel, job.depth_base, pixels * depth_bpp * sample_count,
                     &depth_img, &err))
        return failure(FaultCode::PageFault, "depth attachment: " + err);
    const bool stencil_mapped =
        (!clear && job.stencil_enable &&
         (job.depth_format == 2u || job.depth_format == 5u)) ||
        (clear && (job.clear_mask & 4u) &&
         (job.depth_format == 2u || job.depth_format == 5u)) ||
        (!clear && resolve_stencil && job.depth_format == 2u);
    if (stencil_mapped &&
        !map_address(rel, job.stencil_base, pixels * sample_count,
                     &stencil_img, &err))
        return failure(FaultCode::PageFault, "stencil attachment: " + err);
    uint64_t query_img = 0;
    if (job.query_addr != 0 &&
        !map_address(rel, job.query_addr, 8, &query_img, &err))
        return failure(FaultCode::PageFault, "query counter: " + err);
    uint64_t resolve_img1 = 0, resolve_img2 = 0, resolve_img3 = 0;
    const uint64_t resolve_bases[4] = {job.resolve_base, job.resolve_base1,
                                       job.resolve_base2, job.resolve_base3};
    uint64_t* resolve_imgs[4] = {&resolve_img, &resolve_img1, &resolve_img2,
                                 &resolve_img3};
    if (job.resolve_enable) {
        for (uint32_t t = 0; t < job.color_count; ++t) {
            const uint32_t rfmt =
                t == 0 ? job.color_format
                       : (t == 1 ? job.color_format1
                                 : (t == 2 ? job.color_format2
                                           : job.color_format3));
            const uint64_t rbpp = color_bpp_of(rfmt);
            if (!map_address(rel, resolve_bases[t], pixels * rbpp,
                             resolve_imgs[t], &err))
                return failure(FaultCode::PageFault,
                               "resolve attachment " + std::to_string(t) +
                                   ": " + err);
        }
    }
    uint64_t resolve_depth_img = 0, resolve_stencil_img = 0;
    if ((job.resolve_depth_mode & 7u) != 0 &&
        !map_address(rel, job.resolve_depth_base, pixels * 4,
                     &resolve_depth_img, &err))
        return failure(FaultCode::PageFault,
                       "depth resolve output: " + err);
    if ((job.resolve_stencil_mode & 7u) != 0 &&
        !map_address(rel, job.resolve_stencil_base, pixels,
                     &resolve_stencil_img, &err))
        return failure(FaultCode::PageFault,
                       "stencil resolve output: " + err);

    // The ROP has no completion status of its own and the harness exits with
    // the kernel STATUS; prime it with a one-word EXIT kernel.
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);

    std::string prot_pre;
    bool prot_active = false;
    if (!protected_prelude(rel, job.protected_operation, &prot_pre,
                           &prot_active, &err))
        return failure(FaultCode::ProtectedMemory, err);
    std::string script =
        prot_pre + "L " + hex64(kCodeBase) + " 1 1 " + hex64(kConstBase) +
        " 0\n" + "O " + hex64(frag_img) + " " + hex64(color_img) + " " +
        hex64(depth_img) + " " + hex64(count_img) + " " +
        std::to_string(job.width) + " " + std::to_string(job.height) + " " +
        (job.depth_enable ? "1" : "0") + " " + (job.depth_write ? "1" : "0") +
        " " + std::to_string(job.depth_func & 7u) + " " +
        std::to_string(job.blend_mode & 0xFu) + " " +
        std::to_string(job.write_mask & 0xFu) + " " +
        std::to_string(job.color_format & 0x3Fu) + " " +
        std::to_string(job.depth_format & 7u) + " " +
        (job.stencil_enable ? "1" : "0") + " " +
        std::to_string(job.stencil_func & 7u) + " " +
        std::to_string(job.stencil_ref & 0xFFu) + " " +
        std::to_string(job.stencil_read_mask & 0xFFu) + " " +
        std::to_string(job.stencil_write_mask & 0xFFu) + " " +
        std::to_string(job.stencil_sfail & 7u) + " " +
        std::to_string(job.stencil_zfail & 7u) + " " +
        std::to_string(job.stencil_zpass & 7u) + " " +
        hex64(stencil_img) + " " +
        std::to_string(job.clear_mask & 7u) + " " +
        std::to_string(job.clear_color0) + " " +
        std::to_string(job.clear_color1) + " " +
        std::to_string(job.clear_depth) + " " +
        std::to_string(job.clear_stencil & 0xFFu) + " " +
        std::to_string(job.samples) + " " +
        std::to_string(job.sample_mask & 0xFFu) + " " +
        hex64(job.resolve_enable ? resolve_img : 0) + " " +
        (job.resolve_enable ? "1" : "0") + " " +
        (job.early_z ? "1" : "0") + " " +
        (job.early_z ? hex64(count_img) : "0x0") + " " +
        (job.depth_bounds_enable ? "1" : "0") + " " +
        std::to_string(job.depth_bounds_min) + " " +
        std::to_string(job.depth_bounds_max) + " " +
        std::to_string(job.depth_bias) + " " +
        (job.hiz_enable ? "1" : "0") + " " +
        std::to_string(job.color_count) + " " +
        hex64(job.color_count > 1 ? color_img1 : 0) + " " +
        std::to_string(job.color_format1 & 0x3Fu) + " " +
        std::to_string(job.blend_mode1 & 0xFu) + " " +
        std::to_string(job.write_mask1 & 0xFu) + " " +
        hex64(job.color_count > 2 ? color_img2 : 0) + " " +
        std::to_string(job.color_format2 & 0x3Fu) + " " +
        std::to_string(job.blend_mode2 & 0xFu) + " " +
        std::to_string(job.write_mask2 & 0xFu) + " " +
        hex64(job.color_count > 3 ? color_img3 : 0) + " " +
        std::to_string(job.color_format3 & 0x3Fu) + " " +
        std::to_string(job.blend_mode3 & 0xFu) + " " +
        std::to_string(job.write_mask3 & 0xFu) + " " +
        hex64(job.resolve_enable && job.color_count > 1 ? resolve_img1 : 0) +
        " " +
        hex64(job.resolve_enable && job.color_count > 2 ? resolve_img2 : 0) +
        " " +
        hex64(job.resolve_enable && job.color_count > 3 ? resolve_img3 : 0) +
        " " +
        std::to_string(job.clear_color0_1) + " " +
        std::to_string(job.clear_color0_2) + " " +
        std::to_string(job.clear_color0_3) + " " +
        hex64(job.query_addr != 0 ? query_img : 0) + " " +
        std::to_string(job.resolve_depth_mode & 7u) + " " +
        std::to_string(job.resolve_stencil_mode & 7u) + " " +
        hex64(resolve_depth_img) + " " +
        hex64(resolve_stencil_img) + " " +
        (job.alpha_to_coverage ? "1" : "0") + " " +
        (job.alpha_to_one ? "1" : "0") + " " +
        // Optional tokens 64..79 (wide/atom/full controls) stay zero on the
        // ICD SimBackend path; RGBA32F clear high words land at 80/81, then
        // tokens 82..88 carry the default-profile extended blend window.
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " +
        std::to_string(job.clear_color0_hi) + " " +
        std::to_string(job.clear_color1_hi) + " " +
        std::to_string(job.blend_const0) + " " +
        std::to_string(job.blend_const1) + " " +
        std::to_string(job.blend_ext0) + " " +
        std::to_string(job.blend_ext1) + " " +
        std::to_string(job.blend_ext2) + " " +
        std::to_string(job.blend_ext3) + " " +
        ((job.blend_ext0 | job.blend_ext1 | job.blend_ext2 |
          job.blend_ext3) ? "1" : "0") + "\n";
    if (prot_active) script += protected_postlude();
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err))
        return failure(run_code, err);
    if (prot_active) {
        std::string perr;
        if (!check_protected_faults(log, &perr))
            return failure(FaultCode::ProtectedMemory, perr);
    }

    uint64_t cycles = 0, passed = 0, total = 0;
    (void)find_u64_after(log, "rop done in ", &cycles);
    {
        const size_t at = log.rfind("passed=");
        if (at != std::string::npos) {
            const char* p = log.c_str() + at + 7;
            char* end = nullptr;
            passed = std::strtoull(p, &end, 10);
            if (end && *end == '/') total = std::strtoull(end + 1, nullptr, 10);
        }
    }
    std::fprintf(stderr,
                 "aurora-rtl: rop %llu fragment(s), passed=%llu, %llu cycles\n",
                 static_cast<unsigned long long>(total),
                 static_cast<unsigned long long>(passed),
                 static_cast<unsigned long long>(cycles));
    DispatchResult result = DispatchResult::success(cycles, 1);
    result.cycles = cycles;
    result.fragments = total;
    result.passed = passed;
    {
        const size_t at = log.rfind("ez=");
        if (at != std::string::npos) {
            unsigned long long zt = 0, zr = 0, zs = 0, zc = 0;
            if (std::sscanf(log.c_str() + at, "ez=%llu/%llu/%llu ezcycles=%llu",
                            &zt, &zr, &zs, &zc) == 4) {
                result.ez_tested = zt;
                result.ez_rejected = zr;
                result.ez_shaded = zs;
                result.ez_cycles = zc;
            }
        }
        const size_t hz = log.rfind("hz=");
        if (hz != std::string::npos) {
            unsigned long long ht = 0, hr = 0, hs = 0, hc = 0;
            if (std::sscanf(log.c_str() + hz, "hz=%llu/%llu/%llu/%llu",
                            &ht, &hr, &hs, &hc) == 4) {
                result.ez_hz_tiles = ht;
                result.ez_hz_tiles_rejected = hr;
                result.ez_hz_frags_skipped = hs;
                result.ez_hz_cycles = hc;
            }
        }
        const size_t hz1 = log.rfind("hz1=");
        if (hz1 != std::string::npos) {
            unsigned long long lt = 0, lr = 0;
            if (std::sscanf(log.c_str() + hz1, "hz1=%llu/%llu", &lt, &lr) == 2) {
                result.ez_hz_l1_tiles = lt;
                result.ez_hz_l1_tiles_rejected = lr;
            }
        }
        const size_t hz2 = log.rfind("hz2=");
        if (hz2 != std::string::npos) {
            unsigned long long mt = 0, mr = 0;
            if (std::sscanf(log.c_str() + hz2, "hz2=%llu/%llu", &mt, &mr) == 2) {
                result.ez_hz_l2_tiles = mt;
                result.ez_hz_l2_tiles_rejected = mr;
            }
        }
        const size_t hzl = log.rfind("hzl=");
        if (hzl != std::string::npos) {
            unsigned long long lv = 0;
            if (std::sscanf(log.c_str() + hzl, "hzl=%llu", &lv) == 1)
                result.ez_hz_levels = lv;
        }
    }
    return result;
}

bool SimBackendImpl::write_timestamp(Memory& memory, uint64_t dest,
                                     std::string* error) {
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err)) {
        if (error) *error = err;
        return false;
    }
    uint64_t dest_img = 0;
    if (!map_address(rel, dest, 8, &dest_img, &err)) {
        if (error) *error = "timestamp destination: " + err;
        return false;
    }
    const uint64_t ring_img = kTimestampRing;
    // The harness exits with the CU STATUS word; prime it with a one-word EXIT
    // kernel exactly like the ROP path so a timestamp-only script reports a
    // successful run.
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script = "L " + hex64(kCodeBase) + " 1 1 " +
                               hex64(kConstBase) + " 0\n" + "T " +
                               hex64(dest_img) + " " + hex64(ring_img) + "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP TIMESTAMP: " + err;
        return false;
    }
    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: timestamp done in ", &cycles)) {
        if (error)
            *error = "the RTL CP TIMESTAMP command did not report completion";
        return false;
    }
    // The CP wrote its cycle counter into the relocated image, and
    // run_script() copied that image back to device memory.  Fold it into the
    // device timeline: use the CP value when it advances, otherwise advance
    // by one tick so timestamps stay monotonic across simulator invocations.
    uint64_t raw = 0;
    if (!memory.read(dest, &raw, sizeof raw, &err)) {
        if (error) *error = "timestamp readback: " + err;
        return false;
    }
    uint64_t value = raw;
    if (value <= last_timestamp_) {
        value = last_timestamp_ + 1;
        std::fprintf(stderr,
                     "aurora-rtl: timestamp epoch %llu -> %llu (simulator "
                     "cycle counter restarted)\n",
                     static_cast<unsigned long long>(raw),
                     static_cast<unsigned long long>(value));
    }
    last_timestamp_ = value;
    if (!memory.write(dest, &value, sizeof value, &err)) {
        if (error) *error = "timestamp writeback: " + err;
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: timestamp query at image 0x%llx, cp=%llu, "
                 "tick=%llu, %llu cycles\n",
                 static_cast<unsigned long long>(dest_img),
                 static_cast<unsigned long long>(raw),
                 static_cast<unsigned long long>(value),
                 static_cast<unsigned long long>(cycles));
    return true;
}

bool SimBackendImpl::query_begin(Memory& memory, uint64_t result_addr,
                                 std::string* error) {
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err)) {
        if (error) *error = err;
        return false;
    }
    uint64_t dest_img = 0;
    if (!map_address(rel, result_addr, 8, &dest_img, &err)) {
        if (error) *error = "query begin result: " + err;
        return false;
    }
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script = "L " + hex64(kCodeBase) + " 1 1 " +
                               hex64(kConstBase) + " 0\nQ B " +
                               hex64(dest_img) + " " + hex64(kTimestampRing) +
                               "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP QUERY_BEGIN: " + err;
        return false;
    }
    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: query B done in ", &cycles)) {
        if (error)
            *error = "the RTL CP QUERY_BEGIN command did not report "
                     "completion";
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: query begin at image 0x%llx, %llu CP cycles\n",
                 static_cast<unsigned long long>(dest_img),
                 static_cast<unsigned long long>(cycles));
    return true;
}

bool SimBackendImpl::query_end(Memory& memory, uint64_t result_addr,
                               std::string* error) {
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err)) {
        if (error) *error = err;
        return false;
    }
    uint64_t dest_img = 0;
    if (!map_address(rel, result_addr, 8, &dest_img, &err)) {
        if (error) *error = "query end result: " + err;
        return false;
    }
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script = "L " + hex64(kCodeBase) + " 1 1 " +
                               hex64(kConstBase) + " 0\nQ E " +
                               hex64(dest_img) + " " + hex64(kTimestampRing) +
                               "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP QUERY_END: " + err;
        return false;
    }
    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: query E done in ", &cycles)) {
        if (error)
            *error = "the RTL CP QUERY_END command did not report completion";
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: query end at image 0x%llx, %llu CP cycles\n",
                 static_cast<unsigned long long>(dest_img),
                 static_cast<unsigned long long>(cycles));
    return true;
}

bool SimBackendImpl::pipeline_stats_begin(Memory& memory,
                                          uint64_t result_addr,
                                          uint32_t words,
                                          std::string* error) {
    if (words == 0) return true;
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err)) {
        if (error) *error = err;
        return false;
    }
    uint64_t dest_img = 0;
    if (!map_address(rel, result_addr, static_cast<uint64_t>(words) * 8ull,
                     &dest_img, &err)) {
        if (error) *error = "pipeline-statistics begin result: " + err;
        return false;
    }
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script =
        "L " + hex64(kCodeBase) + " 1 1 " + hex64(kConstBase) + " 0\n" +
        "W " + hex64(kPsAddr) + " " + hex64(dest_img) + "\n" + "W " +
        hex64(kPsZeroWords) + " " + std::to_string(words) + "\n" + "W " +
        hex64(kPsCmd) + " " + std::to_string(kPsCmdZero) + "\n" + "X " +
        hex64(kPsStatus) + " " + std::to_string(kPsStatusDoneNoFault) + " " +
        std::to_string(kPsStatusWantDone) + "\n" +
        "W 0x1300 3\nC 5\nX 0x1304 2 0\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL PipelineStats zero: " + err;
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: pipeline-statistics begin zeroed %u u64 at image "
                 "0x%llx\n",
                 words, static_cast<unsigned long long>(dest_img));
    return true;
}

bool SimBackendImpl::conditional_begin(Memory& memory, uint64_t predicate_addr,
                                       bool invert, bool* run,
                                       std::string* error) {
    Relocated rel;
    std::string err;
    if (!build_relocated(memory, &rel, &err)) {
        if (error) *error = err;
        return false;
    }
    uint64_t pred_img = 0;
    if (!map_address(rel, predicate_addr, 4, &pred_img, &err)) {
        if (error)
            *error = "RTL CP COND_BEGIN predicate at " + hex64(predicate_addr) +
                     ": " + err;
        return false;
    }
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script =
        "L " + hex64(kCodeBase) + " 1 1 " + hex64(kConstBase) + " 0\n" +
        "K B " + hex64(pred_img) + " " + (invert ? "4" : "0") + " " +
        hex64(kTimestampRing) + "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log;
    if (!run_script(memory, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP COND_BEGIN: " + err;
        return false;
    }
    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: cond B done in ", &cycles)) {
        if (error)
            *error = "the RTL CP COND_BEGIN command did not report completion";
        return false;
    }
    uint64_t run_value = 2;
    if (!find_u64_after(log, "run=", &run_value) || run_value > 1) {
        if (error)
            *error = "the RTL CP COND_BEGIN command did not report its "
                     "conditional decision";
        return false;
    }
    *run = run_value != 0;
    std::fprintf(stderr,
                 "aurora-rtl: conditional begin predicate at image 0x%llx "
                 "(%s), cp=%llu cycles, run=%u\n",
                 static_cast<unsigned long long>(pred_img),
                 invert ? "inverted" : "normal",
                 static_cast<unsigned long long>(cycles), *run ? 1u : 0u);
    return true;
}

bool SimBackendImpl::conditional_end(Memory&, std::string* error) {
    // COND_END touches no device allocation; use a zeroed image like the
    // pure CP FENCE path and drive the real CP COND_END command.
    Relocated rel;
    rel.image.assign(static_cast<size_t>(kImageBytes), 0);
    Memory empty;
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script =
        "L " + hex64(kCodeBase) + " 1 1 " + hex64(kConstBase) + " 0\n" +
        "K E 0 0 " + hex64(kTimestampRing) + "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log, err;
    if (!run_script(empty, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP COND_END: " + err;
        return false;
    }
    uint64_t cycles = 0;
    if (!find_u64_after(log, "script: cond E done in ", &cycles)) {
        if (error)
            *error = "the RTL CP COND_END command did not report completion";
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: conditional end, %llu CP cycles\n",
                 static_cast<unsigned long long>(cycles));
    return true;
}

bool SimBackendImpl::signal_timeline(uint64_t value, std::string* error) {
    if (value == 0) {
        if (error)
            *error = "a timeline semaphore signal value must be non-zero on "
                     "the CP fence path";
        return false;
    }
    // No device allocations are touched by a pure FENCE command; a zeroed
    // image is enough for the simulator harness and keeps the signal cheap
    // compared with relocating every live allocation.
    Relocated rel;
    rel.image.assign(static_cast<size_t>(kImageBytes), 0);
    Memory empty;
    // The script harness reports the legacy host-grid STATUS word at exit.
    // Prime it with a one-instruction EXIT kernel (AISA CTRL.EXIT) exactly like
    // the CP TIMESTAMP path; the FENCE command that follows is the actual
    // device-side timeline signal.
    const uint64_t exit_word = aisa::make_exit().encode();
    std::memcpy(rel.image.data() + kCodeBase, &exit_word, sizeof exit_word);
    const std::string script = "L " + hex64(kCodeBase) + " 1 1 " +
                               hex64(kConstBase) + " 0\n" + "F " +
                               hex64(kTimestampRing) + " " +
                               std::to_string(value) + "\n";
    FaultCode run_code = FaultCode::Trap;
    std::string log, err;
    if (!run_script(empty, &rel, script, &run_code, &log, &err)) {
        if (error) *error = "RTL CP FENCE: " + err;
        return false;
    }
    uint64_t cycles = 0, ack = 0;
    if (!find_u64_after(log, "script: fence done in ", &cycles) ||
        !find_u64_after(log, "cp_ack=", &ack) || ack < value) {
        if (error)
            *error = "the RTL CP FENCE command did not acknowledge timeline "
                     "value " + std::to_string(value) +
                     " (log: " + one_line_tail(log, 400) + ")";
        return false;
    }
    std::fprintf(stderr,
                 "aurora-rtl: timeline signal %llu via CP FENCE, ack=%llu, "
                 "%llu cycles\n",
                 static_cast<unsigned long long>(value),
                 static_cast<unsigned long long>(ack),
                 static_cast<unsigned long long>(cycles));
    return true;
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
