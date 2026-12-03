// Toolchain discovery and the external LLVM `opt` invocation.
//
// Only the LLVM command-line tools are used; no LLVM library is linked and no
// download happens here.  The binary is resolved from, in order:
//
//   1. AURORA_LLVM_OPT            (explicit path)
//   2. AURORA_LLVM_DIR/bin/opt
//   3. AURORA_LLVM_OPT_DEFAULT    (baked in by CMake when configured)
//   4. PATH
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "llvm_backend.hpp"

namespace aurora {
namespace llvm_backend {
namespace {

bool is_executable(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    const auto st = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(st)) return false;
    if (!std::filesystem::is_regular_file(st)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

}  // namespace

bool find_opt(std::string* path, std::string* error) {
    auto set_error = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    const char* explicit_path = std::getenv("AURORA_LLVM_OPT");
    if (explicit_path && explicit_path[0]) {
        if (is_executable(explicit_path)) {
            if (path) *path = explicit_path;
            return true;
        }
        return set_error(std::string("AURORA_LLVM_OPT is set to '") +
                         explicit_path + "' but it is not an executable file");
    }
    const char* dir = std::getenv("AURORA_LLVM_DIR");
    if (dir && dir[0]) {
        const std::string candidate =
            (std::filesystem::path(dir) / "bin" / "opt").string();
        if (is_executable(candidate)) {
            if (path) *path = candidate;
            return true;
        }
        return set_error(std::string("AURORA_LLVM_DIR is set to '") + dir +
                         "' but " + candidate + " is not executable");
    }
#ifdef AURORA_LLVM_OPT_DEFAULT
    if (is_executable(AURORA_LLVM_OPT_DEFAULT)) {
        if (path) *path = AURORA_LLVM_OPT_DEFAULT;
        return true;
    }
#endif
    const char* env_path = std::getenv("PATH");
    if (env_path) {
        std::string paths = env_path;
        size_t start = 0;
        while (start <= paths.size()) {
            const size_t semi = paths.find(':', start);
            const std::string part =
                paths.substr(start, semi == std::string::npos
                                        ? std::string::npos
                                        : semi - start);
            if (!part.empty()) {
                const std::string candidate =
                    (std::filesystem::path(part) / "opt").string();
                if (is_executable(candidate)) {
                    if (path) *path = candidate;
                    return true;
                }
            }
            if (semi == std::string::npos) break;
            start = semi + 1;
        }
    }
    return set_error(
        "LLVM `opt` was not found. The LLVM compiler path is opt-in; the "
        "legacy compiler is unaffected. Install LLVM 18 (see "
        "sw/vulkan/scripts/fetch-llvm.sh) and set AURORA_LLVM_DIR to its "
        "prefix, or set AURORA_LLVM_OPT to the `opt` binary.");
}

OptResult run_opt(const std::string& ir, const std::string& passes) {
    OptResult result;
    result.passes = passes;
    std::string error;
    if (!find_opt(&result.tool, &error)) {
        result.error = error;
        return result;
    }
    // A private temporary directory keeps concurrent CTest runs independent.
    std::string tmpl =
        (std::filesystem::temp_directory_path() / "aurora-llvm-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* dir = ::mkdtemp(buf.data());
    if (!dir) {
        result.error = "cannot create a temporary directory for LLVM opt";
        return result;
    }
    const std::string tmpdir = dir;
    const std::string in = (std::filesystem::path(tmpdir) / "in.ll").string();
    const std::string out = (std::filesystem::path(tmpdir) / "out.ll").string();
    const std::string err = (std::filesystem::path(tmpdir) / "opt.err").string();
    {
        std::ofstream f(in, std::ios::binary);
        f << ir;
        if (!f) {
            result.error = "cannot write " + in;
            std::filesystem::remove_all(tmpdir);
            return result;
        }
    }
    // The prebuilt LLVM 18 tarball links libtinfo.so.5; keep its own lib
    // directory ahead of the system one without mutating the parent process.
    const std::string libdir =
        (std::filesystem::path(result.tool).parent_path().parent_path() / "lib")
            .string();
    std::string cmd;
    if (std::filesystem::exists(
            std::filesystem::path(libdir) / "libtinfo.so.5")) {
        cmd = "LD_LIBRARY_PATH=" + shell_quote(libdir) +
              ":\"${LD_LIBRARY_PATH:-}\" ";
    }
    cmd += shell_quote(result.tool) + " -passes=" + shell_quote(passes) +
           " -S " + shell_quote(in) + " -o " + shell_quote(out) + " 2>" +
           shell_quote(err);
    const int rc = std::system(cmd.c_str());
    std::string diagnostics = read_file(err);
    std::string output = read_file(out);
    std::filesystem::remove_all(tmpdir);
    if (rc == -1) {
        result.error = "failed to launch " + result.tool;
        return result;
    }
    const int status = WIFEXITED(rc) ? WEXITSTATUS(rc) : 128;
    if (status != 0) {
        result.error = "opt exited with status " + std::to_string(status);
        if (!diagnostics.empty()) result.error += ": " + diagnostics;
        return result;
    }
    result.output_ir = std::move(output);
    if (result.output_ir.empty()) {
        result.error = "opt produced no output" +
                       (diagnostics.empty() ? "" : ": " + diagnostics);
        return result;
    }
    result.ok = true;
    return result;
}

}  // namespace llvm_backend
}  // namespace aurora
