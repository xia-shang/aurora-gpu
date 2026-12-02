// Chrome Trace Event writer for the Aurora Vulkan ICD.  See trace.hpp.
#include "aurora/trace.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace aurora {
namespace trace {
namespace {

int os_thread_id() {
#if defined(__linux__) && defined(SYS_gettid)
    return static_cast<int>(::syscall(SYS_gettid));
#else
    return static_cast<int>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0x7FFFFFFF);
#endif
}

void append_escaped(std::string* out, const char* value) {
    out->push_back('"');
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value);
         *p; ++p) {
        switch (*p) {
            case '"':
                out->append("\\\"");
                break;
            case '\\':
                out->append("\\\\");
                break;
            case '\n':
                out->append("\\n");
                break;
            case '\r':
                out->append("\\r");
                break;
            case '\t':
                out->append("\\t");
                break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", *p);
                    out->append(buf);
                } else {
                    out->push_back(static_cast<char>(*p));
                }
                break;
        }
    }
    out->push_back('"');
}

struct Event {
    std::string name;
    std::string category;
    std::string args;
    uint64_t start_ns = 0;
    uint64_t dur_ns = 0;
    int pid = kCpuPid;
    int tid = 0;
};

struct State {
    std::string path;
    std::mutex mutex;
    std::vector<Event> events;
    std::set<int> host_threads;
    bool written = false;

    State() {
        const char* env = std::getenv("AURORA_VK_TRACE");
        if (env && env[0]) path = env;
    }

    ~State() { write(); }

    void write() {
        std::lock_guard<std::mutex> lock(mutex);
        if (written || path.empty()) return;
        written = true;
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr,
                         "aurora-icd: warning: cannot write the API trace to "
                         "'%s': %s\n",
                         path.c_str(), std::strerror(errno));
            return;
        }
        // Stable ordering by start time keeps the timeline readable; API and
        // GPU events share the same clock.
        std::vector<const Event*> ordered;
        ordered.reserve(events.size());
        for (const Event& e : events) ordered.push_back(&e);
        std::stable_sort(ordered.begin(), ordered.end(),
                         [](const Event* a, const Event* b) {
                             return a->start_ns < b->start_ns;
                         });
        std::fputs("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n", f);
        bool first = true;
        auto sep = [&]() {
            if (!first) std::fputs(",\n", f);
            first = false;
        };
        sep();
        std::fputs(
            "{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":1,\"tid\":0,"
            "\"args\":{\"name\":\"Aurora host\"}}",
            f);
        sep();
        std::fputs(
            "{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":2,\"tid\":0,"
            "\"args\":{\"name\":\"Aurora GPU\"}}",
            f);
        sep();
        std::fputs(
            "{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":2,\"tid\":1,"
            "\"args\":{\"name\":\"GPU timeline\"}}",
            f);
        for (int tid : host_threads) {
            sep();
            std::fprintf(
                f,
                "{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":1,"
                "\"tid\":%d,\"args\":{\"name\":\"host thread %d\"}}",
                tid, tid);
        }
        for (const Event* e : ordered) {
            sep();
            std::fputs("{\"ph\":\"X\",\"name\":", f);
            std::string line;
            append_escaped(&line, e->name.c_str());
            std::fputs(line.c_str(), f);
            std::fputs(",\"cat\":", f);
            line.clear();
            append_escaped(&line, e->category.c_str());
            std::fputs(line.c_str(), f);
            std::fprintf(f, ",\"ts\":%.3f,\"dur\":%.3f,\"pid\":%d,\"tid\":%d",
                         static_cast<double>(e->start_ns) / 1000.0,
                         static_cast<double>(e->dur_ns) / 1000.0, e->pid,
                         e->tid);
            std::fputs(",\"args\":{", f);
            std::fputs(e->args.c_str(), f);
            std::fputs("}}", f);
        }
        std::fputs("\n]}\n", f);
        std::fclose(f);
        if (std::getenv("AURORA_VK_TRACE_VERBOSE"))
            std::fprintf(stderr, "aurora-icd: trace: wrote %zu events to %s\n",
                         events.size(), path.c_str());
    }
};

State& state() {
    static State s;
    return s;
}

void add_event(const char* name, const char* category, uint64_t start_ns,
               uint64_t dur_ns, int pid, int tid, const std::string& args) {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.events.push_back({name, category, args, start_ns, dur_ns, pid, tid});
    if (pid == kCpuPid) s.host_threads.insert(tid);
}

}  // namespace

bool enabled() { return !state().path.empty(); }

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void Args::key(const char* k) {
    if (!json_.empty()) json_.push_back(',');
    append_escaped(&json_, k);
    json_.push_back(':');
}

Args& Args::num(const char* k, int64_t value) {
    key(k);
    json_.append(std::to_string(value));
    return *this;
}

Args& Args::u64(const char* k, uint64_t value) {
    key(k);
    json_.append(std::to_string(value));
    return *this;
}

Args& Args::real(const char* k, double value) {
    key(k);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", value);
    json_.append(buf);
    return *this;
}

Args& Args::str(const char* k, const char* value) {
    key(k);
    if (!value) {
        json_.append("null");
    } else {
        append_escaped(&json_, value);
    }
    return *this;
}

Args& Args::boolean(const char* k, bool value) {
    key(k);
    json_.append(value ? "true" : "false");
    return *this;
}

void event(const char* name, const char* category, uint64_t start_ns,
           uint64_t dur_ns, int pid, int tid, const Args& args) {
    event_json(name, category, start_ns, dur_ns, pid, tid, args.json());
}

void event_json(const char* name, const char* category, uint64_t start_ns,
                uint64_t dur_ns, int pid, int tid,
                const std::string& args_json) {
    if (!enabled()) return;
    add_event(name, category, start_ns, dur_ns, pid, tid, args_json);
}

Span::Span(const char* name, Args args) : name_(name) {
    if (!enabled()) return;
    active_ = true;
    start_ns_ = now_ns();
    args_ = args.json();
}

Span::~Span() {
    if (!active_) return;
    event_json(name_, "api", start_ns_, now_ns() - start_ns_, kCpuPid,
               os_thread_id(), args_);
}

Span& Span::arg(Args extra) {
    if (!active_ || extra.empty()) return *this;
    if (!args_.empty()) args_.push_back(',');
    args_.append(extra.json());
    return *this;
}

void flush() {
    State& s = state();
    if (s.path.empty()) return;
    s.write();
}

size_t event_count() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.events.size();
}

}  // namespace trace
}  // namespace aurora
