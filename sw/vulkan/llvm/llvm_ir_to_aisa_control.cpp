// Structured control-flow analysis and branch/phi lowering.
// (split from sw/vulkan/llvm/llvm_ir_to_aisa.cpp; see llvm_ir_to_aisa_internal.hpp.)
#include "llvm_ir_to_aisa_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace ir_detail {

// Uniformity + structured-CFG analysis over the optimized IR.  A value is
// uniform when it is the same in every lane of a warp: constants, push
// constants, workgroup/grid builtins and arithmetic/phis over those values.
// Per-thread builtins, memory loads and texture/MMA results are lane-varying.
// Branch conditions proven uniform keep the original BRA/BRA.P sequence; all
// other structured branches lower to mask-stack regions.
bool Backend::analyze_cfg(const std::string& ir) {
    std::istringstream is(ir);
    std::string line;
    std::string block;
    bool in_function = false;
    bool have_entry = false;

    auto strip_label = [](std::string v) {
        v = trim(v);
        if (v.rfind("label ", 0) == 0) v = trim(v.substr(6));
        if (!v.empty() && v[0] == '%') v = v.substr(1);
        return v;
    };

    while (std::getline(is, line)) {
        const size_t semi = line.find(';');
        if (semi != std::string::npos) line = line.substr(0, semi);
        std::string t = trim(line);
        if (t.empty()) continue;
        if (t.rfind("define ", 0) == 0) {
            in_function = true;
            block.clear();
            continue;
        }
        if (t == "}") {
            in_function = false;
            continue;
        }
        if (!in_function || t.rfind("declare ", 0) == 0) continue;
        if (t.size() > 1 && t.back() == ':' &&
            t.find('=') == std::string::npos) {
            block = trim(t.substr(0, t.size() - 1));
            if (!block.empty() && block[0] == '%') block = block.substr(1);
            if (!have_entry) {
                entry_block_ = block;
                have_entry = true;
            }
            block_ix_[block] = static_cast<int>(blocks_.size());
            blocks_.push_back(block);
            continue;
        }
        if (block.empty()) continue;

        std::string lhs;
        std::string instr = t;
        const size_t eq = t.find(" = ");
        if (eq != std::string::npos) {
            lhs = trim(t.substr(0, eq));
            instr = trim(t.substr(eq + 3));
        }
        if (!lhs.empty()) defs_[lhs] = Def{instr, block};

        Term term;
        if (instr.rfind("br ", 0) == 0) {
            const std::string rest = trim(instr.substr(3));
            if (rest.rfind("label ", 0) == 0) {
                term.kind = Term::Branch;
                term.t = strip_label(rest);
            } else {
                const std::vector<std::string> parts = split_top(rest, ',');
                if (parts.size() == 3) {
                    const std::vector<std::string> head = words(parts[0]);
                    if (head.size() >= 2) term.cond = head.back();
                    term.kind = Term::CondBranch;
                    term.t = strip_label(parts[1]);
                    term.f = strip_label(parts[2]);
                }
            }
        } else if (instr.rfind("switch ", 0) == 0) {
            // switch i32 %sel, label %default [
            //   i32 0, label %bb0
            //   ...
            // ]
            const std::string rest = trim(instr.substr(7));
            const size_t comma = rest.find(',');
            if (comma != std::string::npos) {
                const std::vector<std::string> head =
                    words(rest.substr(0, comma));
                if (head.size() >= 2) term.cond = head.back();
                const size_t lb = rest.find("label ", comma);
                if (lb != std::string::npos) {
                    std::string d = trim(rest.substr(lb + 6));
                    const size_t stop = d.find_first_of(" \n[");
                    if (stop != std::string::npos) d = trim(d.substr(0, stop));
                    term.t = strip_label(d);
                }
                const size_t open = rest.find('[', comma);
                const size_t close = rest.rfind(']');
                if (open != std::string::npos && close != std::string::npos &&
                    close > open) {
                    const std::string body =
                        rest.substr(open + 1, close - open - 1);
                    size_t pos = 0;
                    while (pos < body.size()) {
                        const size_t c2 = body.find(',', pos);
                        if (c2 == std::string::npos) break;
                        const std::string val =
                            trim(body.substr(pos, c2 - pos));
                        const size_t lb2 = body.find("label ", c2);
                        if (lb2 == std::string::npos) break;
                        const size_t end2 = body.find_first_of(" \n", lb2 + 6);
                        std::string lbl = body.substr(
                            lb2 + 6, end2 == std::string::npos
                                         ? std::string::npos
                                         : end2 - (lb2 + 6));
                        char* e = nullptr;
                        const std::vector<std::string> vw = words(val);
                        const std::string num =
                            vw.empty() ? val : vw.back();
                        const long long v = std::strtoll(num.c_str(), &e, 0);
                        term.cases.push_back({v, strip_label(lbl)});
                        pos = end2 == std::string::npos ? body.size() : end2;
                    }
                }
                term.kind = Term::Switch;
            }
        } else if (instr == "ret" || instr.rfind("ret ", 0) == 0 ||
                   instr == "unreachable") {
            term.kind = Term::Return;
        }
        if (term.kind != Term::None) terms_[block] = term;
    }
    if (!have_entry) return fail("LLVM backend: no function blocks");

    // CFG edges.
    for (const std::string& b : blocks_) {
        auto it = terms_.find(b);
        if (it == terms_.end()) continue;
        const Term& term = it->second;
        if (term.kind == Term::Branch) {
            succ_[b].insert(term.t);
            pred_[term.t].insert(b);
        } else if (term.kind == Term::CondBranch) {
            succ_[b].insert(term.t);
            succ_[b].insert(term.f);
            pred_[term.t].insert(b);
            pred_[term.f].insert(b);
        } else if (term.kind == Term::Switch) {
            if (!term.t.empty()) {
                succ_[b].insert(term.t);
                pred_[term.t].insert(b);
            }
            for (const auto& c : term.cases) {
                succ_[b].insert(c.second);
                pred_[c.second].insert(b);
            }
        }
    }

    // Reachability.
    std::vector<std::string> work{entry_block_};
    reachable_.insert(entry_block_);
    while (!work.empty()) {
        const std::string b = work.back();
        work.pop_back();
        auto sit = succ_.find(b);
        if (sit == succ_.end()) continue;
        for (const std::string& s : sit->second) {
            if (reachable_.count(s)) continue;
            reachable_.insert(s);
            work.push_back(s);
        }
    }

    // Dominators.
    const std::set<std::string> all(reachable_.begin(), reachable_.end());
    auto intersect = [](const std::set<std::string>& a,
                        const std::set<std::string>& b) {
        std::set<std::string> out;
        for (const std::string& v : a)
            if (b.count(v)) out.insert(v);
        return out;
    };
    for (const std::string& b : reachable_) dom_[b] = all;
    dom_[entry_block_] = {entry_block_};
    bool changed = true;
    while (changed) {
        changed = false;
        for (const std::string& b : reachable_) {
            if (b == entry_block_) continue;
            std::set<std::string> d;
            bool first = true;
            auto pit = pred_.find(b);
            if (pit != pred_.end()) {
                for (const std::string& p : pit->second) {
                    if (!reachable_.count(p)) continue;
                    if (first) {
                        d = dom_[p];
                        first = false;
                    } else {
                        d = intersect(d, dom_[p]);
                    }
                }
            }
            d.insert(b);
            if (d != dom_[b]) {
                dom_[b] = d;
                changed = true;
            }
        }
    }

    // Post-dominators.  A function with several independent exits has no
    // common post-dominator, which shows up as an empty intersection below.
    for (const std::string& b : reachable_) {
        auto sit = succ_.find(b);
        const bool exit = sit == succ_.end() || sit->second.empty();
        pdom_[b] = exit ? std::set<std::string>{b} : all;
    }
    changed = true;
    while (changed) {
        changed = false;
        for (const std::string& b : reachable_) {
            auto sit = succ_.find(b);
            std::set<std::string> d;
            if (sit == succ_.end() || sit->second.empty()) {
                d.insert(b);
            } else {
                bool first = true;
                for (const std::string& s : sit->second) {
                    if (!reachable_.count(s)) continue;
                    if (first) {
                        d = pdom_[s];
                        first = false;
                    } else {
                        d = intersect(d, pdom_[s]);
                    }
                }
                d.insert(b);
            }
            if (d != pdom_[b]) {
                pdom_[b] = d;
                changed = true;
            }
        }
    }
    auto ipdom = [&](const std::string& b) -> std::string {
        auto it = pdom_.find(b);
        if (it == pdom_.end()) return "";
        std::string best;
        for (const std::string& p : it->second) {
            if (p == b) continue;
            // The closest strict post-dominator has the largest
            // post-dominator set (it contains itself plus every ancestor up
            // to the exit); picking the smallest would choose the farthest
            // exit and delay BSYNC past an inner merge/barrier.
            if (best.empty() || pdom_[p].size() > pdom_[best].size())
                best = p;
        }
        return best;
    };

    // Natural loops (back edges) and their single preheader/exit.
    std::map<std::string, std::set<std::string>> latches;
    for (const std::string& u : reachable_) {
        auto sit = succ_.find(u);
        if (sit == succ_.end()) continue;
        for (const std::string& v : sit->second) {
            if (reachable_.count(v) && dom_[u].count(v))
                latches[v].insert(u);
        }
    }
    for (const auto& entry : latches) {
        LoopInfo li;
        li.header = entry.first;
        li.body.insert(li.header);
        std::vector<std::string> frontier;
        for (const std::string& l : entry.second) {
            li.body.insert(l);
            // A self-loop latch is the header itself; walking its
            // predecessors would incorrectly pull the preheader (and the
            // rest of the function) into the loop body.
            if (l != li.header) frontier.push_back(l);
        }
        while (!frontier.empty()) {
            const std::string b = frontier.back();
            frontier.pop_back();
            auto pit = pred_.find(b);
            if (pit == pred_.end()) continue;
            for (const std::string& p : pit->second) {
                if (!reachable_.count(p) || li.body.count(p)) continue;
                li.body.insert(p);
                frontier.push_back(p);
            }
        }
        std::set<std::string> outside;
        auto hp = pred_.find(li.header);
        if (hp != pred_.end()) {
            for (const std::string& p : hp->second)
                if (reachable_.count(p) && !li.body.count(p))
                    outside.insert(p);
        }
        if (outside.size() == 1) {
            li.preheader = *outside.begin();
        } else {
            li.unsupported = "loop header has " +
                             std::to_string(outside.size()) +
                             " external predecessors";
        }
        std::set<std::string> exits;
        for (const std::string& b : li.body) {
            auto sit = succ_.find(b);
            if (sit == succ_.end()) continue;
            for (const std::string& s : sit->second)
                if (reachable_.count(s) && !li.body.count(s)) exits.insert(s);
        }
        if (exits.size() == 1) {
            li.exit = *exits.begin();
        } else if (!exits.empty()) {
            li.unsupported = "loop has " + std::to_string(exits.size()) +
                             " exit blocks";
        }
        loops_[li.header] = li;
    }
    for (const std::string& b : reachable_) {
        std::string best;
        for (const auto& lp : loops_) {
            if (!lp.second.body.count(b)) continue;
            if (best.empty() || lp.second.body.size() <
                                     loops_[best].body.size())
                best = lp.first;
        }
        if (!best.empty()) block_loop_[b] = best;
    }

    // Reject irreducible control flow before it can be mistaken for a
    // structured selection.  In a reducible CFG every cycle is covered by a
    // natural loop (header dominates every node in the body).  An SCC with
    // more than one block that leaves any node outside all natural loops is
    // irreducible; supporting it would require per-thread PCs.
    {
        std::map<std::string, int> index;
        std::map<std::string, int> low;
        std::set<std::string> on_stack;
        std::vector<std::string> work;
        std::vector<std::vector<std::string>> sccs;
        int next_index = 0;
        std::function<void(const std::string&)> strong =
            [&](const std::string& v) {
                index[v] = low[v] = next_index++;
                work.push_back(v);
                on_stack.insert(v);
                auto sit = succ_.find(v);
                if (sit != succ_.end()) {
                    for (const std::string& w : sit->second) {
                        if (!reachable_.count(w)) continue;
                        if (!index.count(w)) {
                            strong(w);
                            low[v] = std::min(low[v], low[w]);
                        } else if (on_stack.count(w)) {
                            low[v] = std::min(low[v], index[w]);
                        }
                    }
                }
                if (low[v] != index[v]) return;
                std::vector<std::string> scc;
                while (!work.empty()) {
                    const std::string w = work.back();
                    work.pop_back();
                    on_stack.erase(w);
                    scc.push_back(w);
                    if (w == v) break;
                }
                sccs.push_back(std::move(scc));
            };
        for (const std::string& b : reachable_)
            if (!index.count(b)) strong(b);
        for (const auto& scc : sccs) {
            if (scc.size() < 2) continue;
            for (const std::string& b : scc) {
                bool covered = false;
                for (const auto& lp : loops_) {
                    if (lp.second.body.count(b)) {
                        covered = true;
                        break;
                    }
                }
                if (!covered)
                    return fail("LLVM backend: unsupported irreducible control "
                                "flow (cycle block '" + b +
                                "' is not a natural loop); per-thread PCs are "
                                "not implemented");
            }
        }
    }

    // A value is uniform when every active lane of the warp holds the same
    // value.  Constants, push constants and workgroup/grid builtins are
    // uniform; per-thread builtins, memory loads and texture/MMA results are
    // lane-varying.  Arithmetic/selects/conversions depend on their operands.
    //
    // Phi nodes need extra care: their incoming operands can all be uniform
    // while lanes take *different CFG edges* into the merge.  The operand list
    // alone is therefore not a sound uniformity test.  We keep a merge phi
    // uniform only when its incoming predecessor is not control-dependent on a
    // non-uniform branch.  Loop-header phis are the exception: the mask-stack
    // model executes the remaining active lanes of a loop in lockstep, so a
    // uniform loop phi stays uniform even when the loop is entered under a
    // divergent guard.
    std::set<std::string> loop_headers;
    for (const auto& lp : loops_) loop_headers.insert(lp.second.header);
    std::set<std::string> control_dependent;  // blocks, see compute_cd below

    // Where each SSA value is used.  A loop-header phi is uniform while the
    // remaining active lanes iterate in lockstep, but lanes that exit at
    // different iterations can observe different values at/after the loop.
    std::map<std::string, std::set<std::string>> use_blocks;
    for (const auto& d : defs_) {
        for (const std::string& op : ssa_operands(d.second.text))
            if (op != d.first) use_blocks[op].insert(d.second.block);
    }
    for (const auto& t : terms_) {
        if (t.second.kind != Term::CondBranch) continue;
        for (const std::string& op : ssa_operands(t.second.cond))
            use_blocks[op].insert(t.first);
    }

    for (const auto& d : defs_) uniform_[d.first] = true;
    auto operand_uniform = [&](const std::string& raw) -> bool {
        const std::string v = trim(raw);
        if (v.empty()) return true;
        if (v[0] != '%') return true;  // literal / true / false / undef
        auto it = uniform_.find(v);
        return it != uniform_.end() && it->second;
    };
    auto normalize_block = [](std::string v) {
        v = trim(v);
        if (v.rfind("label ", 0) == 0) v = trim(v.substr(6));
        if (!v.empty() && v[0] == '%') v = v.substr(1);
        return v;
    };
    auto uniform_buffer_ptr = [&](const std::string& raw) -> bool {
        std::string v = trim(raw);
        for (int depth = 0; depth < 64 && !v.empty() && v[0] == '%'; ++depth) {
            auto dit = defs_.find(v);
            if (dit == defs_.end()) return false;
            const std::string t = trim(dit->second.text);
            if (t.rfind("call ptr @aurora.uniform_buffer(", 0) == 0 ||
                t.rfind("call ptr @aurora.uniform_buffer_array(", 0) == 0)
                return true;
            if (t.rfind("getelementptr ", 0) == 0 ||
                t.rfind("bitcast ", 0) == 0 ||
                t.rfind("addrspacecast ", 0) == 0) {
                const size_t p = t.find("ptr %");
                if (p == std::string::npos) return false;
                size_t s = p + 4;
                size_t e = s + 1;
                while (e < t.size() &&
                       (std::isalnum(static_cast<unsigned char>(t[e])) ||
                        t[e] == '_' || t[e] == '.'))
                    ++e;
                v = t.substr(s, e - s);
                continue;
            }
            return false;
        }
        return false;
    };
    auto expr_uniform = [&](const std::string& text, const std::string& block,
                            const std::string& name) -> bool {
        const std::string s = trim(text);
        const std::vector<std::string> w = words(s);
        if (w.empty()) return true;
        const std::string& op = w[0];
        if (op == "phi") {
            const bool loop_header = loop_headers.count(block) != 0;
            // A loop-header phi value is only guaranteed warp-uniform while
            // executing that loop.  If any use escapes the loop, per-lane exit
            // iterations can leave different values in the lanes, so the SSA
            // value is lane-varying at those uses.
            if (loop_header) {
                auto uit = use_blocks.find(name);
                if (uit != use_blocks.end()) {
                    const std::set<std::string>& body = loops_[block].body;
                    for (const std::string& ub : uit->second)
                        if (!body.count(ub)) return false;
                }
            }
            size_t pos = 0;
            while (true) {
                const size_t open = s.find('[', pos);
                if (open == std::string::npos) break;
                const size_t close = s.find(']', open + 1);
                if (close == std::string::npos) return false;
                const std::vector<std::string> f =
                    split_top(s.substr(open + 1, close - open - 1), ',');
                if (f.empty() || !operand_uniform(f[0])) return false;
                if (!loop_header) {
                    const std::string pred =
                        f.size() > 1 ? normalize_block(f[1]) : std::string();
                    if (!pred.empty() && control_dependent.count(pred))
                        return false;
                }
                pos = close + 1;
            }
            return true;
        }
        if (op == "alloca") return false;
        if (op == "load") {
            // A load from a lane-uniform address in a uniform buffer is
            // immutable for the whole draw/dispatch, so it is warp-uniform.
            const size_t p = s.find(", ptr %");
            if (p == std::string::npos) return false;
            const size_t st = p + 6;
            size_t e = st + 1;
            while (e < s.size() &&
                   (std::isalnum(static_cast<unsigned char>(s[e])) ||
                    s[e] == '_' || s[e] == '.'))
                ++e;
            const std::string ptr = s.substr(st, e - st);
            return operand_uniform(ptr) && uniform_buffer_ptr(ptr);
        }
        if (op == "call") {
            const size_t at = s.find('@');
            if (at == std::string::npos) return false;
            size_t end = at + 1;
            while (end < s.size() &&
                   (std::isalnum(static_cast<unsigned char>(s[end])) ||
                    s[end] == '_' || s[end] == '.'))
                ++end;
            const std::string fn = s.substr(at + 1, end - at - 1);
            if (fn == "aurora.push_i32" || fn == "aurora.push_f32" ||
                fn == "aurora.inline_i32" || fn == "aurora.inline_f32" ||
                fn.rfind("aurora.workgroup_id_", 0) == 0 ||
                fn.rfind("aurora.num_workgroups_", 0) == 0 ||
                fn.rfind("aurora.storage_image_format", 0) == 0 ||
                fn.rfind("aurora.storage_image_meta", 0) == 0)
                return true;
            if (fn == "aurora.uniform_buffer") return true;
            if (fn == "aurora.uniform_buffer_array") {
                for (const std::string& v : ssa_operands(s))
                    if (!operand_uniform(v)) return false;
                return true;
            }
            return false;
        }
        // Arithmetic, compares, selects, conversions and GEP depend only on
        // their SSA operands.
        for (const std::string& v : ssa_operands(s))
            if (!operand_uniform(v)) return false;
        return true;
    };
    auto cond_uniform = [&](const std::string& b) -> bool {
        auto it = terms_.find(b);
        if (it == terms_.end() ||
            (it->second.kind != Term::CondBranch &&
             it->second.kind != Term::Switch))
            return true;
        return operand_uniform(it->second.cond);
    };

    // Blocks reachable only along one edge of a non-uniform branch are
    // control-dependent on that branch.  Walk the post-dominator tree from
    // each successor up to the branch's immediate post-dominator.
    auto compute_control_dependence = [&]() {
        std::set<std::string> cd;
        for (const auto& bt : terms_) {
            const std::string& b = bt.first;
            if (!reachable_.count(b) ||
                bt.second.kind != Term::CondBranch || cond_uniform(b))
                continue;
            const std::string pd = ipdom(b);
            for (const std::string& s : {bt.second.t, bt.second.f}) {
                if (s == pd) continue;
                std::string cur = s;
                std::set<std::string> visited;
                while (!cur.empty() && cur != pd && reachable_.count(cur) &&
                       visited.insert(cur).second) {
                    cd.insert(cur);
                    cur = ipdom(cur);
                }
            }
        }
        return cd;
    };

    // Monotone fixed point: refining phis to non-uniform can make more branch
    // conditions non-uniform, which expands the control-dependence set.  Both
    // sets only grow, so the iteration terminates.
    while (true) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& d : defs_) {
                const bool u =
                    expr_uniform(d.second.text, d.second.block, d.first);
                if (u != uniform_[d.first]) {
                    uniform_[d.first] = u;
                    changed = true;
                }
            }
        }
        std::set<std::string> next_cd = compute_control_dependence();
        if (next_cd == control_dependent) break;
        control_dependent.swap(next_cd);
    }

    // First pass: a loop needs a region when a non-uniform condition can leave
    // it.  Both-inside branches are ordinary nested selections.
    for (const std::string& b : blocks_) {
        if (!reachable_.count(b)) continue;
        auto tit = terms_.find(b);
        if (tit == terms_.end() || tit->second.kind != Term::CondBranch)
            continue;
        if (cond_uniform(b)) continue;
        auto lit = block_loop_.find(b);
        if (lit == block_loop_.end()) continue;
        LoopInfo& li = loops_[lit->second];
        const bool tin = li.body.count(tit->second.t) != 0;
        const bool fin = li.body.count(tit->second.f) != 0;
        if (tin == fin) {
            if (!tin) {
                li.needs_region = true;
                li.unsupported =
                    "non-uniform branch leaves the loop through two targets";
            }
            continue;
        }
        const std::string out = tin ? tit->second.f : tit->second.t;
        li.needs_region = true;
        if (li.exit.empty() || out != li.exit)
            li.unsupported =
                "non-uniform branch leaves the loop through a non-merge exit";
    }

    for (auto& lp : loops_) {
        LoopInfo& li = lp.second;
        if (!li.needs_region) continue;
        if (!li.unsupported.empty())
            return fail("LLVM backend: unsupported divergent control flow: " +
                        li.unsupported);
        if (li.preheader.empty()) {
            return fail("LLVM backend: unsupported divergent loop: no unique "
                        "preheader");
        }
        // The loop region is opened at the preheader, before its terminator.
        // If the unique external predecessor ends in a conditional branch
        // (the reported `if (c) { while (...) ... }` shape, where the guard
        // block is also the loop preheader), that BSSY would be nested before
        // the guard's own region and PBREAK would park in the wrong mask-stack
        // entry.  Require a plain unconditional edge into the header and fail
        // loudly rather than silently skipping the loop-exit block.
        auto phit = terms_.find(li.preheader);
        if (phit == terms_.end() || phit->second.kind != Term::Branch ||
            phit->second.t != li.header) {
            return fail("LLVM backend: unsupported divergent loop: preheader '" +
                        li.preheader + "' does not end in an unconditional "
                        "branch to header '" + li.header +
                        "' (a conditional guard block cannot be a loop "
                        "preheader); restructure the loop so it has a distinct "
                        "preheader block");
        }
        if (!dom_[li.exit].count(li.preheader)) {
            return fail("LLVM backend: unsupported divergent loop: preheader "
                        "does not dominate the exit block");
        }
        if (block_ix_[li.preheader] >= block_ix_[li.exit]) {
            return fail("LLVM backend: unsupported divergent loop: exit block "
                        "is not after the preheader in the emitted order");
        }
        // Coalesce a nested loop that shares an exit with an enclosing region:
        // breaking the inner loop leaves both, so the outer region suffices.
        for (const auto& other : loops_) {
            if (other.first == lp.first || !other.second.needs_region ||
                other.second.exit != li.exit)
                continue;
            if (dom_[li.preheader].count(other.second.preheader) &&
                !dom_[li.preheader].count(li.exit)) {
                li.open_region = false;
                break;
            }
        }
        if (li.open_region) {
            auto& ops = bssy_opens_[li.preheader];
            if (std::find(ops.begin(), ops.end(), li.exit) == ops.end())
                ops.push_back(li.exit);
            bsync_blocks_.insert(li.exit);
        }
    }

    // OpSwitch is supported on the uniform fast path.  A lane-varying
    // selector would need one mask-stack region per case edge, which is not
    // implemented; reject it loudly rather than miscompile.
    for (const auto& bt : terms_) {
        if (bt.second.kind != Term::Switch) continue;
        if (!reachable_.count(bt.first)) continue;
        if (!cond_uniform(bt.first))
            return fail("LLVM backend: non-uniform OpSwitch selectors are not "
                        "supported (branch on a uniform value or use if/else)");
    }

    // Branch plans.
    for (const std::string& b : blocks_) {
        auto tit = terms_.find(b);
        if (tit == terms_.end() || tit->second.kind != Term::CondBranch)
            continue;
        if (!reachable_.count(b)) continue;
        BranchPlan plan;
        const Term& term = tit->second;
        if (!cond_uniform(b)) {
            auto lit = block_loop_.find(b);
            if (lit != block_loop_.end()) {
                LoopInfo& li = loops_[lit->second];
                const bool tin = li.body.count(term.t) != 0;
                const bool fin = li.body.count(term.f) != 0;
                if (tin != fin) {
                    const std::string out = tin ? term.f : term.t;
                    if (li.exit.empty() || out != li.exit)
                        return fail(
                            "LLVM backend: unsupported divergent branch "
                            "leaving a loop through a non-merge block");
                    plan.mode = term.t == out ? BranchPlan::PBreakTrue
                                              : BranchPlan::PBreakFalse;
                } else if (!tin) {
                    return fail(
                        "LLVM backend: unsupported divergent branch with two "
                        "loop-exit targets (unstructured CFG)");
                } else {
                    const std::string join = ipdom(b);
                    if (join.empty() || join == b || !li.body.count(join))
                        return fail(
                            "LLVM backend: unsupported divergent branch "
                            "inside a loop without a local reconvergence "
                            "block (unstructured CFG)");
                    plan.mode = BranchPlan::Selection;
                    plan.join = join;
                }
            } else {
                const std::string join = ipdom(b);
                if (join.empty() || join == b)
                    return fail(
                        "LLVM backend: unsupported non-uniform branch with no "
                        "structured reconvergence block (unstructured CFG)");
                plan.mode = BranchPlan::Selection;
                plan.join = join;
            }
        }
        branch_plans_[b] = plan;
    }

    // Group selection branches by reconvergence block and open one mask-stack
    // region at a block that dominates both the branch(es) and the join.
    // Normally that anchor is the branch block itself.  If a divergent branch
    // sits inside a loop after another (possibly uniform) branch, the join can
    // be the loop latch: some paths reach the latch without passing the inner
    // branch, so hoisting BSSY to the deepest common dominator (inside the
    // same loop iteration) keeps every BSYNC paired with an executed BSSY.
    // Nested branches that share a join then reuse that single open region.
    std::map<std::string, std::vector<std::string>> join_branches;
    for (const auto& bp : branch_plans_) {
        if (bp.second.mode != BranchPlan::Selection) continue;
        join_branches[bp.second.join].push_back(bp.first);
    }
    for (const auto& jg : join_branches) {
        const std::string& join = jg.first;
        auto jdit = dom_.find(join);
        if (jdit == dom_.end())
            return fail("LLVM backend: internal error: unknown join block '" +
                        join + "'");
        std::set<std::string> common = jdit->second;
        for (const std::string& b : jg.second) {
            auto bdit = dom_.find(b);
            if (bdit == dom_.end())
                return fail("LLVM backend: internal error: unknown branch "
                            "block '" + b + "'");
            std::set<std::string> inter;
            for (const std::string& x : common)
                if (bdit->second.count(x)) inter.insert(x);
            common.swap(inter);
        }
        common.erase(join);
        std::string anchor;
        for (const std::string& a : common) {
            if (anchor.empty() || dom_[a].size() > dom_[anchor].size())
                anchor = a;
        }
        if (anchor.empty())
            return fail("LLVM backend: unsupported non-uniform branch with no "
                        "common dominator for its reconvergence block");
        const std::string join_loop =
            block_loop_.count(join) ? block_loop_.at(join) : std::string();
        const std::string anchor_loop =
            block_loop_.count(anchor) ? block_loop_.at(anchor) : std::string();
        if (join_loop != anchor_loop)
            return fail("LLVM backend: unsupported non-uniform branch whose "
                        "merge crosses a loop iteration boundary");
        if (block_ix_[anchor] >= block_ix_[join])
            return fail("LLVM backend: unsupported non-uniform branch whose "
                        "merge does not follow its region in the emitted "
                        "order");
        for (const std::string& b : jg.second) {
            if (block_ix_[anchor] > block_ix_[b])
                return fail("LLVM backend: internal error: region anchor '" +
                            anchor + "' is emitted after branch '" + b + "'");
            branch_plans_[b].open_region = false;
        }
        bssy_opens_[anchor].push_back(join);
        bsync_blocks_.insert(join);
    }

    // Outer regions open first when several share a preheader; their joins are
    // later in the emitted block order.
    for (auto& op : bssy_opens_) {
        std::sort(op.second.begin(), op.second.end(),
                  [&](const std::string& a, const std::string& c) {
                      return block_ix_[a] > block_ix_[c];
                  });
    }

    // Compile-time mask-stack validation.  Walk the emitted block order and
    // model the BSSY/BSYNC nesting exactly as lower_line will emit it.  This
    // rejects a program that would overflow the architectural depth of 8 (or
    // would emit a region-less divergent branch) before any code runs.
    {
        std::vector<std::string> stack;
        auto open_region = [&](const std::string& join) -> bool {
            for (const std::string& open : stack)
                if (open == join)
                    return fail("LLVM backend: internal error: two open mask "
                                "regions share BSYNC target '" + join + "'");
            stack.push_back(join);
            if (stack.size() > 8)
                return fail("LLVM backend: mask-stack depth 8 exceeded at "
                            "region '" + join +
                            "' (AISA v2 supports at most 8 nested regions)");
            return true;
        };
        for (const std::string& b : blocks_) {
            if (!reachable_.count(b)) continue;
            if (bsync_blocks_.count(b)) {
                if (stack.empty())
                    return fail("LLVM backend: internal error: BSYNC block '" +
                                b + "' has no open region");
                if (stack.back() != b)
                    return fail("LLVM backend: internal error: region '" +
                                stack.back() + "' does not close at BSYNC '" +
                                b + "'");
                stack.pop_back();
            }
            auto oit = bssy_opens_.find(b);
            if (oit != bssy_opens_.end())
                for (const std::string& join : oit->second)
                    if (!open_region(join)) return false;
            auto bit = branch_plans_.find(b);
            if (bit == branch_plans_.end()) continue;
            const BranchPlan& plan = bit->second;
            if (plan.mode == BranchPlan::PBreakTrue ||
                plan.mode == BranchPlan::PBreakFalse) {
                if (stack.empty())
                    return fail("LLVM backend: internal error: per-lane loop "
                                "exit in '" + b + "' has no open region");
            } else if (plan.mode == BranchPlan::Selection) {
                if (plan.open_region) {
                    if (!open_region(plan.join)) return false;
                } else if (std::find(stack.begin(), stack.end(), plan.join) ==
                           stack.end()) {
                    return fail("LLVM backend: internal error: divergent "
                                "branch in '" + b +
                                "' would be emitted without an enclosing "
                                "region for join '" + plan.join + "'");
                }
            }
        }
        if (!stack.empty())
            return fail("LLVM backend: internal error: region '" +
                        stack.back() + "' was never closed by a BSYNC");
    }
    return true;
}

bool Backend::collect_phis(const std::string& ir) {
    std::istringstream is(ir);
    std::string line;
    bool in_function = false;
    std::string block;
    while (std::getline(is, line)) {
        const size_t semi = line.find(';');
        if (semi != std::string::npos) line = line.substr(0, semi);
        const std::string t = trim(line);
        if (t.empty()) continue;
        if (t.rfind("define ", 0) == 0) {
            in_function = true;
            block.clear();
            continue;
        }
        if (t == "}") {
            in_function = false;
            continue;
        }
        if (!in_function) continue;
        if (t.size() > 1 && t.back() == ':' &&
            t.find('=') == std::string::npos) {
            block = trim(t.substr(0, t.size() - 1));
            if (!block.empty() && block[0] == '%') block = block.substr(1);
            continue;
        }
        const size_t eq = t.find(" = ");
        if (eq == std::string::npos) continue;
        const std::string lhs = trim(t.substr(0, eq));
        const std::string instr = trim(t.substr(eq + 3));
        if (instr.rfind("phi ", 0) == 0) {
            if (!prepare_phi(lhs, instr.substr(4), block)) return false;
        }
    }
    // Coalesce loop-carried join phis onto their pinned loop-header phi when
    // the join phi only feeds that header on the backedge and carries the
    // header value on another edge.  This is the canonical if-updated loop
    // variable shape and avoids holding a second vector of live registers
    // across the entire loop body.
    std::set<std::string> alias_targets;
    for (const auto& jkv : phis_by_result_) {
        const std::string& jname = jkv.first;
        const Phi& jphi = jkv.second;
        auto jbit = phi_block_.find(jname);
        if (jbit == phi_block_.end()) continue;
        const std::string& jblock = jbit->second;
        auto jix = block_ix_.find(jblock);
        if (jix == block_ix_.end()) continue;
        for (const auto& hkv : phis_by_result_) {
            const std::string& hname = hkv.first;
            const Phi& hphi = hkv.second;
            if (hname == jname || hphi.ty != jphi.ty) continue;
            if (alias_targets.count(hname)) continue;
            if (!pinned_.count(hname)) continue;
            auto hbit = phi_block_.find(hname);
            if (hbit == phi_block_.end()) continue;
            const std::string& hblock = hbit->second;
            auto hix = block_ix_.find(hblock);
            if (hix == block_ix_.end() || hix->second >= jix->second)
                continue;
            // The loop header phi must not observe its old iteration value
            // after the merge phi overwrites the shared register: all of its
            // uses must be incoming operands of this merge phi itself.  The
            // merge phi may have extra loop-body uses and may feed the header
            // through an intermediate latch block.
            auto huit = phi_operand_users_.find(hname);
            if (huit == phi_operand_users_.end() ||
                huit->second.size() != 1 || !huit->second.count(jname))
                continue;
            auto hnit = nonphi_uses_.find(hname);
            if (hnit != nonphi_uses_.end() && hnit->second != 0) continue;
            bool h_from_j = false;
            for (const auto& e : hphi.incoming)
                if (e.first == jname) h_from_j = true;
            bool j_from_h = false;
            for (const auto& e : jphi.incoming)
                if (e.first == hname) j_from_h = true;
            if (h_from_j && j_from_h) {
                phi_alias_[jname] = hname;
                alias_targets.insert(hname);
                break;
            }
        }
    }
    return true;
}

bool Backend::emit_edges(const std::string& pred, const std::string& succ) {
    auto it = block_phis_.find(succ);
    if (it == block_phis_.end() || it->second.empty()) return true;
    if (!emitted_phi_edges_.insert({pred, succ}).second) return true;
    struct Copy {
        Phi* phi = nullptr;
        std::string from;
        Val v;
        bool has_reg = false;
        bool use_temp = false;
        int src_base = -1;
        int temp_base = -1;
        bool done = false;
    };
    std::vector<Copy> copies;
    copies.reserve(it->second.size());
    for (const std::string& name : it->second) {
        auto pit = phis_by_result_.find(name);
        if (pit == phis_by_result_.end())
            return fail("LLVM backend: missing phi record");
        Phi& phi = pit->second;
        if (ensure_phi_reg(phi) < 0) return false;
        const std::pair<std::string, std::string>* edge = nullptr;
        for (const auto& e : phi.incoming)
            if (e.second == pred) {
                edge = &e;
                break;
            }
        if (!edge)
            return fail("LLVM backend: phi " + name + " has no incoming value "
                        "for predecessor " + pred);
        Copy c;
        c.phi = &phi;
        c.from = edge->first;
        if (!resolve(c.from, phi.ty, &c.v)) return false;
        if (phi.ty == "i64" || phi.ty == "ptr") {
            if ((c.v.kind == Val::Reg || c.v.kind == Val::Ptr) &&
                c.v.nregs >= 2) {
                c.has_reg = true;
                c.src_base = c.v.reg;
            }
        } else if (c.v.kind == Val::Reg) {
            c.has_reg = true;
            c.src_base = c.v.reg;
        }
        copies.push_back(c);
    }
    auto overlaps = [](int a, int an, int b, int bn) {
        return a < b + bn && b < a + an;
    };
    auto copy_nregs = [](const Phi& phi) {
        return (phi.ty == "i64" || phi.ty == "ptr") ? 2 : 1;
    };
    auto emit_copy = [&](Copy& c, int from_base, bool use_temp) -> bool {
        Phi& phi = *c.phi;
        const int dst = phi.reg;
        if (phi.ty == "i64" || phi.ty == "ptr") {
            int sr = from_base;
            if (!use_temp) {
                if (!(c.v.kind == Val::Reg || c.v.kind == Val::Ptr)) {
                    if (!reg_pair_of(c.v, kImplScratch0, &sr))
                        return false;
                } else {
                    sr = c.v.reg;
                }
            }
            if (sr != dst) b_.emit(aisa::make_sys_mov64(dst, sr));
            if (!use_temp && c.v.kind == Val::Ptr && c.v.const_offset != 0) {
                materialize_i64(kImplScratch0,
                                static_cast<uint64_t>(c.v.const_offset));
                b_.emit(aisa::make_alu(aisa::alu::IADD64, dst, dst,
                                       kImplScratch0, aisa::TYP_U32));
            }
        } else if (phi.ty == "i1") {
            if (use_temp) {
                if (from_base != dst)
                    b_.emit(aisa::make_mov(dst, from_base));
            } else if (c.v.kind == Val::Pred) {
                b_.emit(aisa::make_p2r(dst, c.v.reg));
            } else if (c.v.kind == Val::ImmInt) {
                materialize_int(dst, c.v.imm != 0 ? 1 : 0);
            } else if (c.v.kind == Val::Reg) {
                if (c.v.reg != dst)
                    b_.emit(aisa::make_mov(dst, c.v.reg));
            } else {
                return fail("LLVM backend: unsupported i1 phi operand");
            }
        } else {
            int sr = from_base;
            if (!use_temp) {
                if (c.v.kind == Val::Reg || c.v.kind == Val::Ptr)
                    sr = c.v.reg;
                else if (!reg_of(c.v, kScratchA, &sr))
                    return false;
            }
            if (sr != dst) b_.emit(aisa::make_mov(dst, sr));
        }
        maybe_release(c.from);
        return true;
    };
    std::vector<std::pair<int, int>> temps;
    size_t pending = copies.size();
    while (pending > 0) {
        auto is_ready = [&](size_t idx) {
            const Copy& c = copies[idx];
            const int dn = copy_nregs(*c.phi);
            const int d = c.phi->reg;
            for (size_t j = 0; j < copies.size(); ++j) {
                if (j == idx || copies[j].done) continue;
                const Copy& o = copies[j];
                if (!o.has_reg) continue;
                const int sn = copy_nregs(*o.phi);
                if (overlaps(d, dn, o.src_base, sn)) return false;
            }
            return true;
        };
        size_t choose = copies.size();
        for (size_t i = 0; i < copies.size(); ++i) {
            if (copies[i].done) continue;
            if (is_ready(i)) {
                choose = i;
                break;
            }
        }
        if (choose != copies.size()) {
            Copy& c = copies[choose];
            if (!emit_copy(c, c.use_temp ? c.temp_base : c.src_base,
                           c.use_temp))
                return false;
            c.done = true;
            --pending;
            continue;
        }
        // Every pending copy's destination is still read by another pending
        // copy: break the cycle by saving one destination to a temporary.
        size_t idx = 0;
        while (copies[idx].done) ++idx;
        Copy& c = copies[idx];
        const int dn = copy_nregs(*c.phi);
        const int tmp = alloc_regs(dn);
        if (tmp < 0)
            return fail("LLVM backend: no free register for parallel phi copy "
                        "cycle in block " + succ);
        temps.push_back({tmp, dn});
        if (dn == 2)
            b_.emit(aisa::make_sys_mov64(tmp, c.phi->reg));
        else
            b_.emit(aisa::make_mov(tmp, c.phi->reg));
        for (size_t j = 0; j < copies.size(); ++j) {
            if (j == idx || copies[j].done) continue;
            Copy& o = copies[j];
            if (!o.has_reg || o.use_temp) continue;
            if (overlaps(o.src_base, copy_nregs(*o.phi), c.phi->reg, dn)) {
                o.use_temp = true;
                o.temp_base = tmp;
                o.src_base = tmp;
            }
        }
        if (!emit_copy(c, c.src_base, c.use_temp)) return false;
        c.done = true;
        --pending;
    }
    for (const auto& t : temps) free_regs(t.first, t.second);
    return true;
}

bool Backend::flush_deferred_edges_for(const std::string& block) {
    auto it = deferred_edges_.find(block);
    if (it == deferred_edges_.end()) return true;
    auto edges = std::move(it->second);
    deferred_edges_.erase(it);
    const std::string saved_block = current_block_;
    for (const auto& e : edges) {
        const std::string key =
            "__phi_edge_" + e.first + "_" + e.second;
        current_block_ = e.first;
        b_.bind(label_for(key));
        if (!emit_edges(e.first, e.second)) {
            current_block_ = saved_block;
            return false;
        }
        b_.bra(label_for(e.second));
    }
    current_block_ = saved_block;
    return true;
}

bool Backend::lower_branch(const std::string& rest) {
    const std::string r = trim(rest);
    if (r.rfind("label ", 0) == 0) {
        std::string target = trim(r.substr(6));
        if (!target.empty() && target[0] == '%') target = target.substr(1);
        if (!emit_edges(current_block_, target)) return false;
        b_.bra(label_for(target));
        return true;
    }
    const std::vector<std::string> parts = split_top(r, ',');
    if (parts.size() != 3) return fail("LLVM backend: malformed br");
    const std::vector<std::string> head = words(parts[0]);
    if (head.size() < 2 || head[0] != "i1")
        return fail("LLVM backend: malformed br condition");
    Val c;
    if (!resolve(head[1], "i1", &c)) return false;
    std::string t = trim(parts[1]);
    std::string f = trim(parts[2]);
    if (t.rfind("label ", 0) == 0) t = trim(t.substr(6));
    if (f.rfind("label ", 0) == 0) f = trim(f.substr(6));
    if (!t.empty() && t[0] == '%') t = t.substr(1);
    if (!f.empty() && f[0] == '%') f = f.substr(1);

    auto has_phis = [&](const std::string& target) {
        auto it = block_phis_.find(target);
        return it != block_phis_.end() && !it->second.empty();
    };
    std::vector<std::string> pending_succs;
    auto edge_label = [&](const std::string& target) {
        if (!has_phis(target)) return label_for(target);
        const std::string key =
            "__phi_edge_" + current_block_ + "_" + target;
        auto cit = block_ix_.find(current_block_);
        auto tit = block_ix_.find(target);
        const bool forward = cit != block_ix_.end() &&
                             tit != block_ix_.end() &&
                             tit->second > cit->second;
        if (forward) {
            auto& v = deferred_edges_[target];
            const std::pair<std::string, std::string> e{current_block_,
                                                        target};
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
            return label_for(key);
        }
        if (std::find(pending_succs.begin(), pending_succs.end(), target) ==
            pending_succs.end())
            pending_succs.push_back(target);
        return label_for(key);
    };
    auto emit_pending = [&]() -> bool {
        for (const std::string& target : pending_succs) {
            const int entry =
                label_for("__phi_edge_" + current_block_ + "_" + target);
            b_.bind(entry);
            if (!emit_edges(current_block_, target)) return false;
            b_.bra(label_for(target));
        }
        return true;
    };

    if (c.kind == Val::ImmInt) {
        const std::string target = c.imm != 0 ? t : f;
        if (!emit_edges(current_block_, target)) return false;
        b_.bra(label_for(target));
        return true;
    }
    int cond_pred = -1, cond_tmp = -1;
    if (!bool_to_pred(c, kScratchA, &cond_pred, &cond_tmp)) return false;
    const auto plan_it = branch_plans_.find(current_block_);
    const BranchPlan* plan =
        plan_it == branch_plans_.end() ? nullptr : &plan_it->second;
    {
        // Safety net: never lower a lane-varying condition to a bare BRA.P.
        // analyze_cfg must have assigned a mask-stack plan; unreachable blocks
        // are not planned, so reject them rather than emit an illegal branch.
        auto tit = terms_.find(current_block_);
        bool cond_uniform = true;
        if (tit != terms_.end() && tit->second.kind == Term::CondBranch) {
            const std::string& cond = tit->second.cond;
            if (!cond.empty() && cond[0] == '%') {
                auto uit = uniform_.find(cond);
                cond_uniform = uit != uniform_.end() && uit->second;
            }
        }
        if (!cond_uniform &&
            (!plan || plan->mode == BranchPlan::Fast)) {
            if (cond_tmp >= 0) free_pred(cond_tmp);
            return fail("LLVM backend: internal error: a lane-varying branch "
                        "condition in block '" + current_block_ +
                        "' has no structured BSSY region plan");
        }
    }
    if (plan) {
        if (plan->mode == BranchPlan::PBreakTrue ||
            plan->mode == BranchPlan::PBreakFalse) {
            const bool exit_on_true = plan->mode == BranchPlan::PBreakTrue;
            const std::string exit_target = exit_on_true ? t : f;
            const std::string body_target = exit_on_true ? f : t;
            // Lanes parked by PBREAK resume directly at the region's BSYNC,
            // so their exit-edge phi copies must happen before the break;
            // continuing lanes copy the loop-body phis after it.
            if (!emit_edges(current_block_, exit_target)) {
                if (cond_tmp >= 0) free_pred(cond_tmp);
                return false;
            }
            b_.pbreak(cond_pred, !exit_on_true);
            if (!emit_edges(current_block_, body_target)) {
                if (cond_tmp >= 0) free_pred(cond_tmp);
                return false;
            }
            b_.bra(label_for(body_target));
            if (cond_tmp >= 0) free_pred(cond_tmp);
            return true;
        }
        if (plan->mode == BranchPlan::Selection && plan->open_region)
            b_.bssy(label_for(plan->join));
    }
    const int t_label = edge_label(t);
    const int f_label = edge_label(f);
    b_.bra_pred(cond_pred, false, t_label);
    b_.bra(f_label);
    if (cond_tmp >= 0) free_pred(cond_tmp);
    if (!emit_pending()) return false;
    return true;
}

bool Backend::lower_switch(const std::string& rest) {
    (void)rest;
    auto tit = terms_.find(current_block_);
    if (tit == terms_.end() || tit->second.kind != Term::Switch)
        return fail("LLVM backend: internal error: switch terminator not "
                    "planned");
    const Term& term = tit->second;
    Val sel;
    if (!resolve(term.cond, "i32", &sel))
        return fail("LLVM backend: cannot resolve the switch selector");
    int ra = -1;
    if (!reg_of(sel, kScratchA, &ra)) return false;
    auto has_phis = [&](const std::string& target) {
        auto it = block_phis_.find(target);
        return it != block_phis_.end() && !it->second.empty();
    };
    std::vector<std::string> pending_succs;
    auto edge_label = [&](const std::string& target) {
        if (!has_phis(target)) return label_for(target);
        const std::string key =
            "__phi_edge_" + current_block_ + "_" + target;
        auto cit = block_ix_.find(current_block_);
        auto tit = block_ix_.find(target);
        const bool forward = cit != block_ix_.end() &&
                             tit != block_ix_.end() &&
                             tit->second > cit->second;
        if (forward) {
            auto& v = deferred_edges_[target];
            const std::pair<std::string, std::string> e{current_block_,
                                                        target};
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
            return label_for(key);
        }
        if (std::find(pending_succs.begin(), pending_succs.end(), target) ==
            pending_succs.end())
            pending_succs.push_back(target);
        return label_for(key);
    };
    const int pred = alloc_pred();
    if (pred < 0) return false;
    for (const auto& c : term.cases) {
        const int clabel = edge_label(c.second);
        materialize_int(kScratchB, c.first);
        b_.emit(aisa::make_alu(aisa::alu::SETP_EQ, pred, ra, kScratchB,
                               aisa::TYP_U32));
        b_.bra_pred(pred, false, clabel);
    }
    free_pred(pred);
    if (term.t.empty())
        return fail("LLVM backend: switch has no default label");
    b_.bra(edge_label(term.t));
    for (const std::string& target : pending_succs) {
        b_.bind(label_for("__phi_edge_" + current_block_ + "_" + target));
        if (!emit_edges(current_block_, target)) return false;
        b_.bra(label_for(target));
    }
    return true;
}

bool Backend::lower_select(const std::string& lhs, const std::string& rest) {
    const std::vector<std::string> parts = split_top(rest, ',');
    if (parts.size() != 3) return fail("LLVM backend: malformed select");
    std::vector<std::string> head = words(parts[0]);
    if (head.size() < 2) return fail("LLVM backend: malformed select head");
    const std::string cond = head.back();
    std::string ty, av, bv;
    if (!parse_typed(parts[1], &ty, &av)) return false;
    if (!parse_typed(parts[2], &ty, &bv)) return false;
    Val c, a, b;
    if (!resolve(cond, "i1", &c) || !resolve(av, ty, &a) ||
        !resolve(bv, ty, &b))
        return false;
    if (ty == "i1") {
        // Boolean select: materialise the three predicates as 0/1 lane bits,
        // combine with integer logic, and turn the result back into a
        // predicate.  simplifycfg uses this form for merged guards/breaks.
        auto bits = [&](const Val& v, int reg) -> bool {
            if (v.kind == Val::Pred) {
                aisa::Instr p2r;
                p2r.cls = aisa::CLS_MISC;
                p2r.op = aisa::misc::P2R;
                p2r.rd = static_cast<uint8_t>(reg);
                p2r.pred = static_cast<uint8_t>(v.reg);
                b_.emit(p2r);
                return true;
            }
            if (v.kind == Val::ImmInt) {
                materialize_int(reg, v.imm != 0 ? 1 : 0);
                return true;
            }
            if (v.kind == Val::Reg) {
                b_.emit(aisa::make_mov(reg, v.reg));
                return true;
            }
            return fail("LLVM backend: unsupported i1 select operand");
        };
        if (!bits(c, kScratchA) || !bits(a, kScratchB) ||
            !bits(b, kScratchC))
            return false;
        materialize_int(kScratchD, -1);
        b_.emit(aisa::make_alu(aisa::alu::XOR, kScratchD, kScratchA,
                               kScratchD));
        b_.emit(aisa::make_alu(aisa::alu::AND, kScratchD, kScratchD,
                               kScratchC));
        b_.emit(aisa::make_alu(aisa::alu::AND, kScratchA, kScratchA,
                               kScratchB));
        b_.emit(aisa::make_alu(aisa::alu::OR, kScratchD, kScratchA,
                               kScratchD));
        const int rd = alloc_regs(1);
        if (rd < 0) return false;
        b_.emit(aisa::make_mov(rd, kScratchD));
        vals_[lhs] = Val{Val::Reg, "i1", rd, 1, 0, 0, 0};
        return true;
    }
    int cond_pred = -1, cond_tmp = -1;
    if (!bool_to_pred(c, kScratchA, &cond_pred, &cond_tmp)) return false;
    if (ty == "i64") {
        int rd = alloc_regs(2);
        if (rd < 0) return false;
        int ra = -1, rb = -1;
        if (!reg_pair_of(a, kImplScratch0, &ra) ||
            !reg_pair_of(b, kScratchE, &rb))
            return false;
        b_.emit(aisa::make_sys_sel64(rd, ra, rb, cond_pred));
        if (cond_tmp >= 0) free_pred(cond_tmp);
        vals_[lhs] = Val{Val::Reg, ty, rd, 2, 0, 0, 0};
        return true;
    }
    if (ty == "ptr") {
        if ((a.kind != Val::Ptr && a.kind != Val::Reg) ||
            (b.kind != Val::Ptr && b.kind != Val::Reg))
            return fail("LLVM backend: pointer select requires two pointer "
                        "operands");
        if (a.reg < 0 || b.reg < 0 || a.nregs < 2 || b.nregs < 2)
            return fail("LLVM backend: pointer select operand has no address");
        const bool physical = a.space == Val::Space::Physical ||
                              b.space == Val::Space::Physical;
        if (physical &&
            (a.space != Val::Space::Physical ||
             b.space != Val::Space::Physical))
            return fail("LLVM backend: pointer select across address spaces "
                        "is not supported");
        // A pointer Val may carry a constant byte offset separately from its
        // register pair (from getelementptr).  Fold each offset into a temporary
        // address pair before selecting so the result includes it.
        auto fold_offset = [&](const Val& v, int* out_reg, int* temp_reg,
                               int* temp_n) -> bool {
            *temp_reg = -1;
            *temp_n = 0;
            if (v.const_offset == 0) {
                *out_reg = v.reg;
                return true;
            }
            const int tmp = alloc_regs(2);
            if (tmp < 0) return false;
            *temp_reg = tmp;
            *temp_n = 2;
            b_.emit(aisa::make_mov(tmp, v.reg));
            b_.emit(aisa::make_mov(tmp + 1, v.reg + 1));
            const int64_t off = v.const_offset;
            if (physical) {
                materialize_i64(kImplScratch0,
                                static_cast<uint64_t>(off));
                b_.emit(aisa::make_alu(aisa::alu::IADD64, tmp, tmp,
                                       kImplScratch0, aisa::TYP_U32));
            } else if (off >= -(1LL << 17) && off <= ((1LL << 17) - 1)) {
                b_.emit(aisa::make_alu_imm(aisa::alu::IADD, tmp, tmp,
                                           static_cast<int32_t>(off),
                                           aisa::TYP_U32));
            } else {
                materialize_int(kScratchC, off);
                if (!add_to_pair(tmp, kScratchC)) {
                    free_regs(tmp, 2);
                    *temp_reg = -1;
                    *temp_n = 0;
                    return false;
                }
            }
            *out_reg = tmp;
            return true;
        };
        int ar = -1, br = -1, atmp = -1, btmp = -1, an = 0, bn = 0;
        if (!fold_offset(a, &ar, &atmp, &an) ||
            !fold_offset(b, &br, &btmp, &bn)) {
            if (atmp >= 0) free_regs(atmp, an);
            if (btmp >= 0) free_regs(btmp, bn);
            return false;
        }
        int rd = alloc_regs(2);
        if (rd < 0) {
            if (atmp >= 0) free_regs(atmp, an);
            if (btmp >= 0) free_regs(btmp, bn);
            return false;
        }
        b_.emit(aisa::make_mov(rd, br));
        b_.emit(aisa::make_mov(rd + 1, br + 1));
        aisa::Instr lo = aisa::make_mov(rd, ar);
        lo.pe = true;
        lo.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(lo);
        aisa::Instr hi = aisa::make_mov(rd + 1, ar + 1);
        hi.pe = true;
        hi.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(hi);
        if (atmp >= 0) free_regs(atmp, an);
        if (btmp >= 0) free_regs(btmp, bn);
        if (cond_tmp >= 0) free_pred(cond_tmp);
        vals_[lhs] = Val{Val::Ptr, "ptr", rd, 2, 0, 0, 0,
                         physical ? Val::Space::Physical
                                  : Val::Space::Global};
        return true;
    }
    if (ty != "float" && ty != "i32" && ty != "i8" && ty != "i16")
        return fail("LLVM backend: select supports float/i8/i16/i32/i64/i1/ptr "
                    "only");
    int ra = -1, rb = -1;
    if (!reg_of(a, kScratchA, &ra) || !reg_of(b, kScratchB, &rb))
        return false;
    // Coalesce the result with a dying operand (last textual use, including
    // any phi-edge uses counted by analyze_uses).  Loop-carried scalarised
    // arrays update each phi with `select cond, new, old`; reusing the old
    // phi register as the result keeps the old and new values from needing
    // two live registers at every update, without changing SSA semantics.
    int rd = -1;
    bool borrowed = false;
    auto try_borrow = [&](const std::string& name, const Val& v) {
        if (rd >= 0) return;
        if (v.kind != Val::Reg || v.reg < 1 || v.reg >= value_limit_)
            return;
        auto uit = uses_left_.find(name);
        if (uit == uses_left_.end()) return;
        if (uit->second != 1) {
            // The phi update can also coalesce when the old phi still has
            // textual uses after the loop (for example a later loop reading
            // the scalarised array).  It is safe when this select is the last
            // use in the current loop body block, the block branches straight
            // back to the phi header, and no phi edge reads the old value.
            if (!pinned_.count(name) || phi_operand_uses_.count(name))
                return;
            auto pit = phis_by_result_.find(name);
            if (pit == phis_by_result_.end()) return;
            bool updates_same_phi = false;
            for (const auto& e : pit->second.incoming) {
                if (e.first == lhs && e.second == current_block_) {
                    updates_same_phi = true;
                    break;
                }
            }
            if (!updates_same_phi) return;
            auto pbit = phi_block_.find(name);
            if (pbit == phi_block_.end()) return;
            auto lit = loops_.find(pbit->second);
            if (lit == loops_.end() ||
                !lit->second.body.count(current_block_))
                return;
            auto tit = terms_.find(current_block_);
            if (tit == terms_.end() || tit->second.kind != Term::Branch ||
                tit->second.t != pbit->second)
                return;
            auto cbit = current_block_uses_.find(name);
            if (cbit == current_block_uses_.end() || cbit->second != 1)
                return;
        } else if (pinned_.count(name)) {
            auto pit = phis_by_result_.find(name);
            if (pit == phis_by_result_.end()) return;
            bool updates_same_phi = false;
            for (const auto& e : pit->second.incoming) {
                if (e.first == lhs && e.second == current_block_) {
                    updates_same_phi = true;
                    break;
                }
            }
            if (!updates_same_phi) return;
        }
        rd = v.reg;
        borrowed = true;
    };
    // FSEL reads both sources before writing the destination, so either
    // operand register may be reused.  Integer/i8/i16 selects expand to
    // `mov rd, rb; @p mov rd, ra`; reusing the true operand would let the
    // first move destroy `ra` before the predicated restore, so only reuse
    // the false operand there.
    if (ty == "float") try_borrow(av, a);
    if (rd < 0) try_borrow(bv, b);
    if (rd < 0) {
        rd = alloc_regs(1);
        if (rd < 0) return false;
    } else if (borrowed) {
        used_regs_[rd] = true;
        reg_refs_[rd]++;
    }
    if (ty == "float") {
        aisa::Instr sel = aisa::make_fp(aisa::fp::FSEL, rd, ra, rb);
        sel.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(sel);
    } else {
        b_.emit(aisa::make_mov(rd, rb));
        aisa::Instr mv = aisa::make_mov(rd, ra);
        mv.pe = true;
        mv.pred = static_cast<uint8_t>(cond_pred);
        b_.emit(mv);
    }
    if (cond_tmp >= 0) free_pred(cond_tmp);
    vals_[lhs] = Val{Val::Reg, ty, rd, 1, 0, 0, 0};
    return true;
}

bool Backend::lower_ret(const std::string& rest) {
    (void)rest;
    b_.emit(aisa::make_exit());
    return true;
}

}  // namespace ir_detail
}  // namespace llvm_backend
}  // namespace aurora
