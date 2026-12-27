// spirv2aisa: compile the supported SPIR-V compute subset to an AISA image.
//
// Usage:
//   spirv2aisa shader.spv -o shader.aisa [--listing shader.lst]
//               [--meta shader.json] [--const shader.const]
//               [--binding SET:BINDING:OFFSET ...]
//               [--binding-count SET:BINDING:COUNT ...]
//               [--reject-divergent-branches] [--narrow-addresses]
//
// The binary output is AISA words, little-endian, 8 bytes each.  The constant
// bank image is a zero-filled 64 KiB block; it is only useful for offline
// disassembly/emulation because the ICD fills the real descriptor slots and
// push constants at dispatch time.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"

namespace {

void usage() {
    std::fprintf(
        stderr,
        "usage: spirv2aisa INPUT.spv -o OUTPUT.bin [options]\n"
        "  --listing FILE          write human-readable AISA disassembly\n"
        "  --meta FILE             write JSON metadata (bindings, local size)\n"
        "  --const FILE            write a zero-filled 64 KiB constant bank\n"
        "  --entry NAME            require the SPIR-V entry point NAME\n"
        "  --stage STAGE           select entry point by execution model\n"
        "                          (vertex, fragment or compute)\n"
        "  --binding S:B:OFFSET    descriptor (set,binding) -> constant-bank\n"
        "                          slot offset (repeatable)\n"
        "  --binding-count S:B:N   pipeline-layout descriptorCount for a\n"
        "                          runtime-sized descriptor array (repeatable)\n"
        "  --reject-divergent-branches  deprecated: structured divergence is\n"
        "                          lowered to BSSY/BSYNC; unstructured divergent\n"
        "                          CFG is always rejected\n"
        "  --narrow-addresses      emit 32-bit (IADD) address arithmetic for\n"
        "                          the RTL simulator backend (no IMAD.WIDE)\n"
        "  --robust-buffer-access  emit guarded storage-buffer accesses\n"
        "                          (out-of-range/null reads zero, writes drop)\n"
        "  --scalar-block-layout   enable Vulkan scalarBlockLayout rules\n"
        "  --uniform-buffer-standard-layout  enable std430 uniform blocks\n"
        "  --relaxed-block-layout  enable Vulkan 1.1 relaxed block layout\n"
        "  --shader-demote-to-helper-invocation  enable OpDemoteToHelperInvocation\n"
        "  --shader-terminate-invocation  enable OpTerminateInvocation\n"
        "  --shader-zero-initialize-workgroup-memory  enable Workgroup zero-init\n"
        "  --quiet                 suppress warnings\n");
}

bool parse_u32(const std::string& s, uint32_t* out) {
    char* end = nullptr;
    errno = 0;
    const unsigned long v = std::strtoul(s.c_str(), &end, 0);
    if (errno || !end || *end) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

bool write_file(const std::string& path, const void* data, size_t size) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return f.good();
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += c;
                }
        }
    }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    std::string input, output, listing_path, meta_path, const_path;
    aurora::CompileOptions opts;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "spirv2aisa: %s needs an argument\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-o" || a == "--output") {
            output = need("-o");
        } else if (a == "--entry") {
            opts.entry_point_name = need("--entry");
        } else if (a == "--stage") {
            const std::string v = need("--stage");
            if (v == "vertex")
                opts.execution_model = 0;
            else if (v == "fragment")
                opts.execution_model = 4;
            else if (v == "compute")
                opts.execution_model = 5;
            else {
                std::fprintf(stderr, "spirv2aisa: bad --stage '%s'\n",
                             v.c_str());
                return 2;
            }
        } else if (a == "--listing") {
            listing_path = need("--listing");
        } else if (a == "--meta") {
            meta_path = need("--meta");
        } else if (a == "--const") {
            const_path = need("--const");
        } else if (a == "--binding") {
            const std::string v = need("--binding");
            const size_t p1 = v.find(':');
            const size_t p2 = p1 == std::string::npos ? std::string::npos
                                                      : v.find(':', p1 + 1);
            uint32_t s = 0, b = 0, off = 0;
            if (p1 == std::string::npos || p2 == std::string::npos ||
                !parse_u32(v.substr(0, p1), &s) ||
                !parse_u32(v.substr(p1 + 1, p2 - p1 - 1), &b) ||
                !parse_u32(v.substr(p2 + 1), &off)) {
                std::fprintf(stderr, "spirv2aisa: bad --binding '%s'\n",
                             v.c_str());
                return 2;
            }
            opts.binding_offsets[{s, b}] = off;
        } else if (a == "--binding-count") {
            const std::string v = need("--binding-count");
            const size_t p1 = v.find(':');
            const size_t p2 = p1 == std::string::npos ? std::string::npos
                                                      : v.find(':', p1 + 1);
            uint32_t s = 0, b = 0, count = 0;
            if (p1 == std::string::npos || p2 == std::string::npos ||
                !parse_u32(v.substr(0, p1), &s) ||
                !parse_u32(v.substr(p1 + 1, p2 - p1 - 1), &b) ||
                !parse_u32(v.substr(p2 + 1), &count) || count == 0 ||
                count > 32) {
                std::fprintf(stderr, "spirv2aisa: bad --binding-count '%s'\n",
                             v.c_str());
                return 2;
            }
            opts.binding_counts[{s, b}] = count;
        } else if (a == "--reject-divergent-branches") {
            opts.reject_non_uniform_branches = true;
        } else if (a == "--narrow-addresses") {
            opts.narrow_addresses = true;
        } else if (a == "--robust-buffer-access") {
            opts.robust_buffer_access = true;
        } else if (a == "--scalar-block-layout") {
            opts.scalar_block_layout = true;
        } else if (a == "--uniform-buffer-standard-layout") {
            opts.uniform_buffer_standard_layout = true;
        } else if (a == "--relaxed-block-layout") {
            opts.relaxed_block_layout = true;
        } else if (a == "--shader-demote-to-helper-invocation") {
            opts.shader_demote_to_helper_invocation = true;
        } else if (a == "--shader-terminate-invocation") {
            opts.shader_terminate_invocation = true;
        } else if (a == "--shader-zero-initialize-workgroup-memory") {
            opts.shader_zero_initialize_workgroup_memory = true;
        } else if (a == "--quiet") {
            quiet = true;
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            input = a;
        } else {
            std::fprintf(stderr, "spirv2aisa: unknown option '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (input.empty()) {
        usage();
        return 2;
    }

    std::ifstream f(input, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "spirv2aisa: cannot open %s\n", input.c_str());
        return 1;
    }
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
    if (blob.empty() || (blob.size() % 4) != 0) {
        std::fprintf(stderr, "spirv2aisa: %s is not a SPIR-V word stream\n",
                     input.c_str());
        return 1;
    }

    const aurora::CompileResult r = aurora::compile_spirv(blob.data(),
                                                          blob.size(), opts);
    for (const auto& w : r.warnings)
        if (!quiet) std::fprintf(stderr, "spirv2aisa: warning: %s\n", w.c_str());
    if (!r.ok) {
        std::fprintf(stderr, "spirv2aisa: error: %s\n", r.error.c_str());
        return 2;
    }

    if (output.empty()) {
        std::fprintf(stderr, "spirv2aisa: -o OUTPUT is required\n");
        return 2;
    }
    std::vector<uint8_t> bytes(r.code.size() * 8);
    for (size_t i = 0; i < r.code.size(); ++i)
        std::memcpy(bytes.data() + i * 8, &r.code[i], 8);
    if (!write_file(output, bytes.data(), bytes.size())) {
        std::fprintf(stderr, "spirv2aisa: cannot write %s\n", output.c_str());
        return 1;
    }
    if (!listing_path.empty() &&
        !write_file(listing_path, r.listing.data(), r.listing.size())) {
        std::fprintf(stderr, "spirv2aisa: cannot write %s\n",
                     listing_path.c_str());
        return 1;
    }
    if (!const_path.empty()) {
        std::vector<uint8_t> bank(aurora::abi::CONST_BANK_BYTES, 0);
        if (!write_file(const_path, bank.data(), bank.size())) {
            std::fprintf(stderr, "spirv2aisa: cannot write %s\n",
                         const_path.c_str());
            return 1;
        }
    }
    if (!meta_path.empty()) {
        std::ostringstream js;
        js << "{\n";
        js << "  \"entry_pc\": " << r.entry_pc[0] << ",\n";
        js << "  \"code_words\": " << r.code.size() << ",\n";
        js << "  \"local_size\": [" << r.local_size[0] << ", "
           << r.local_size[1] << ", " << r.local_size[2] << "],\n";
        js << "  \"smem_bytes\": " << r.smem_bytes << ",\n";
        js << "  \"num_gprs\": " << r.num_gprs << ",\n";
        js << "  \"bindings\": [";
        for (size_t i = 0; i < r.bindings.size(); ++i) {
            const auto& b = r.bindings[i];
            if (i) js << ", ";
            js << "{\"set\": " << b.set << ", \"binding\": " << b.binding
               << ", \"kind\": " << static_cast<uint32_t>(b.kind)
               << ", \"count\": " << b.count
               << ", \"const_bank_offset\": " << b.const_bank_offset << "}";
        }
        js << "],\n";
        js << "  \"warnings\": [";
        for (size_t i = 0; i < r.warnings.size(); ++i) {
            if (i) js << ", ";
            js << "\"" << json_escape(r.warnings[i]) << "\"";
        }
        js << "]\n}\n";
        const std::string s = js.str();
        if (!write_file(meta_path, s.data(), s.size())) {
            std::fprintf(stderr, "spirv2aisa: cannot write %s\n",
                         meta_path.c_str());
            return 1;
        }
    }
    if (!quiet) {
        std::fprintf(stderr,
                     "spirv2aisa: %zu words, local_size %u x %u x %u, "
                     "smem %u bytes, %zu binding(s)\n",
                     r.code.size(), r.local_size[0], r.local_size[1],
                     r.local_size[2], r.smem_bytes, r.bindings.size());
    }
    return 0;
}
