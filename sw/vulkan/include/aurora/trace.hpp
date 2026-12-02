// Lightweight Chrome Trace Event writer for the Aurora Vulkan ICD.
//
// Enabled by `AURORA_VK_TRACE=<path.json>`.  The trace is a Chrome Trace Event
// JSON file (`traceEvents`, complete `ph:"X"` events with ts/dur in
// microseconds) that `tools/perf/aurora_api_trace.py` summarises and can render
// as a self-contained HTML report.
//
// Two categories are recorded:
//   "api" — every traced host-side Vulkan call (RAII `Span`), on the calling
//           thread (`pid` 1, real thread id);
//   "gpu" — asynchronous device work (dispatch/draw/copy/barrier spans) on the
//           synthetic GPU timeline (`pid` 2, tid 1), so a viewer can overlay
//           API and device time.
//
// Everything is a no-op when disabled: no timestamps are taken, no strings are
// built and no locks are acquired.
#pragma once

#include <cstdint>
#include <string>

namespace aurora {
namespace trace {

// Synthetic GPU timeline ids (Chrome Trace `pid`/`tid`).
constexpr int kCpuPid = 1;
constexpr int kGpuPid = 2;
constexpr int kGpuTid = 1;

// True when AURORA_VK_TRACE names a writable file.  The result is cached after
// the first call.
bool enabled();

// Monotonic clock in nanoseconds (steady_clock epoch).  Only call when enabled.
uint64_t now_ns();

// Appends `{"key":value,...}` fragments.  Numeric values are emitted verbatim;
// strings are JSON-escaped.  All methods are no-ops when tracing is disabled.
class Args {
public:
    Args() = default;
    Args& num(const char* key, int64_t value);
    Args& u64(const char* key, uint64_t value);
    Args& real(const char* key, double value);
    Args& str(const char* key, const char* value);
    Args& boolean(const char* key, bool value);
    // A string field that is omitted when `value` is null.
    Args& str(const char* key, const std::string& value) {
        return str(key, value.c_str());
    }
    bool empty() const { return json_.empty(); }
    const std::string& json() const { return json_; }

private:
    void key(const char* k);
    std::string json_;
};

// Records a complete event.  `args_json` must be a JSON object body (without
// the outer braces) or empty.
void event(const char* name, const char* category, uint64_t start_ns,
           uint64_t dur_ns, int pid, int tid, const Args& args);

// Same, with an already-serialised JSON argument object body.
void event_json(const char* name, const char* category, uint64_t start_ns,
                uint64_t dur_ns, int pid, int tid,
                const std::string& args_json);

// RAII host-side span.  Name and initial arguments are captured on
// construction; additional arguments can be appended with `arg()` (which is
// itself a no-op when tracing is off).
class Span {
public:
    Span(const char* name, Args args = {});
    ~Span();
    Span(const Span&) = delete;
    Span& operator=(const Span&) = delete;

    // Adds one argument to the completed event.
    Span& arg(Args extra);

private:
    const char* name_ = nullptr;
    uint64_t start_ns_ = 0;
    std::string args_;
    bool active_ = false;
};

// Writes the file now (idempotent).  Called by vkDestroyInstance so tooling can
// read a complete trace without waiting for process exit; the static
// destructor also flushes.
void flush();

// Test/diagnostic access: number of recorded events.
size_t event_count();

}  // namespace trace
}  // namespace aurora
