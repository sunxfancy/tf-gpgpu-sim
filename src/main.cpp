// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "cache.hpp"
#include "command.hpp"
#include "config.hpp"
#include "dram.hpp"
#include "constant.hpp"
#include "dram.hpp"
#include "graph.hpp"
#include "icache.hpp"
#include "l2.hpp"
#include "model.hpp"
#include "ptx.hpp"
#include "runtime.hpp"
#include "shared.hpp"
#include "texture.hpp"
#include "trace.hpp"
#include "xbar.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

void dump_trace(const std::vector<WarpTrace>& warps) {
    size_t total = 0;
    for (const auto& warp : warps) total += warp.insts.size();
    std::cout << "warps=" << warps.size() << " insts=" << total << '\n';
    for (size_t i = 0; i < warps.size(); ++i) {
        const auto& warp = warps[i];
        std::cout << "warp=" << i << " block=" << warp.block_x << ',' << warp.block_y << ','
                  << warp.block_z << " id=" << warp.warp << " order=";
        for (const auto& inst : warp.insts) std::cout << inst.kind;
        std::cout << '\n';
        if (warp.insts.empty() || !warp.insts.front().grouped) continue;
        for (const auto& inst : warp.insts) {
            std::cout << "  pc=" << std::hex << inst.pc << " mask=" << inst.mask << std::dec
                      << " op=" << inst.opcode << " width=" << inst.width << " addr=";
            for (size_t a = 0; a < inst.addresses.size(); ++a) {
                if (a) std::cout << ',';
                std::cout << std::hex << inst.addresses[a] << std::dec;
            }
            std::cout << '\n';
        }
    }
}

int operand_delay(const Instruction& inst, int banks) {
    if (!inst.grouped || banks <= 0) return 0;
    std::vector<int> reads(static_cast<size_t>(banks), 0);
    std::unordered_set<unsigned> seen;
    for (unsigned reg : inst.src) {
        if (!seen.insert(reg).second) continue;
        reads[reg % static_cast<unsigned>(banks)] += 1;
    }
    int worst = 0;
    for (int count : reads) worst = std::max(worst, count);
    return worst > 1 ? worst - 1 : 0;
}

int register_ready(const Instruction& inst, const std::unordered_map<unsigned, int>& board) {
    int ready = 0;
    auto consider = [&](unsigned reg) {
        auto it = board.find(reg);
        if (it != board.end()) ready = std::max(ready, it->second);
    };
    for (unsigned reg : inst.src) consider(reg);
    for (unsigned reg : inst.dest) consider(reg);
    return ready;
}

int instruction_energy(char kind) {
    if (kind == 'A' || kind == 'B') return 1;
    if (kind == 'S') return 4;
    if (kind == 'C') return 3;
    if (kind == 'T') return 5;
    if (kind == 'M') return 8;
    throw std::runtime_error("invalid instruction kind");
}

bool special_function(const std::string& opcode) {
    return opcode == "div.u32" || opcode == "div.s32" || opcode == "rem.u32" || opcode == "rem.s32" ||
           opcode == "div.f32" || opcode == "div.rn.f32" || opcode == "div.approx.f32" || opcode == "div.f64" ||
           opcode == "rcp.approx.f32" || opcode == "rcp.rn.f32" ||
           opcode == "rcp.approx.f64" || opcode == "rcp.rn.f64" || opcode == "sqrt.rn.f64" ||
           opcode == "rsqrt.approx.f64" || opcode == "rsqrt.rn.f64" || opcode == "div.rn.f64" ||
           opcode == "sqrt.rn.f32" || opcode == "sqrt.approx.f32" ||
           opcode == "rsqrt.approx.f32" || opcode == "sin.approx.f32" || opcode == "cos.approx.f32" ||
           opcode == "lg2.approx.f32" || opcode == "ex2.approx.f32" || opcode == "tanh.approx.f32" ||
           opcode == "sin.approx.f64" || opcode == "cos.approx.f64" ||
           opcode == "lg2.approx.f64" || opcode == "ex2.approx.f64";
}

int memory_latency(const Instruction& inst, const L1Cache& cache, const ConstCache& constant,
                   const TexCache& texture, const L2Cache& l2, const Dram& dram, const Interconnect& xbar) {
    if (inst.kind == 'S') return shared_latency(inst);
    if (inst.kind == 'B') return 1;
    if (inst.kind == 'C') return constant.latency(inst, dram, xbar);
    if (inst.kind == 'T') return texture.latency(inst, dram, xbar);
    if (inst.kind == 'A') return special_function(inst.opcode) ? 4 : 1;
    return cache.latency(inst, l2, dram, xbar);
}

struct Cta {
    unsigned x = 0, y = 0, z = 0;
    std::vector<int> warps;
};

std::vector<Cta> group_ctas(const std::vector<WarpTrace>& warps) {
    std::vector<Cta> ctas;
    for (int i = 0; i < static_cast<int>(warps.size()); ++i) {
        const auto& warp = warps[i];
        auto found = std::find_if(ctas.begin(), ctas.end(), [&](const Cta& cta) {
            return cta.x == warp.block_x && cta.y == warp.block_y && cta.z == warp.block_z;
        });
        if (found == ctas.end()) {
            ctas.push_back({warp.block_x, warp.block_y, warp.block_z, {i}});
        } else {
            found->warps.push_back(i);
        }
    }
    return ctas;
}

bool same_cta(const WarpTrace& left, const WarpTrace& right) {
    return left.block_x == right.block_x && left.block_y == right.block_y &&
           left.block_z == right.block_z;
}

bool waiting_at_barrier(const WarpTrace& warp, int pc) {
    return static_cast<size_t>(pc) < warp.insts.size() && warp.insts[pc].kind == 'B';
}

bool barrier_released(const std::vector<WarpTrace>& warps, const std::vector<int>& pc, int warp) {
    if (!waiting_at_barrier(warps[warp], pc[warp])) return true;
    unsigned id = warps[warp].insts[pc[warp]].barrier;
    for (size_t other = 0; other < warps.size(); ++other) {
        if (!same_cta(warps[warp], warps[other])) continue;
        if (static_cast<size_t>(pc[other]) >= warps[other].insts.size()) continue;
        if (waiting_at_barrier(warps[other], pc[other]) &&
            warps[other].insts[pc[other]].barrier == id)
            continue;
        bool signaled = false;
        for (int index = 0; index < pc[other]; ++index) {
            const auto& prior = warps[other].insts[index];
            if (prior.opcode == "bar.arrive" && prior.barrier == id) signaled = true;
        }
        if (!signaled) return false;
    }
    return true;
}

int simulate_warps(const std::vector<WarpTrace>& warps, bool verify, bool dump, const SimConfig& config) {
    const auto trace = warp_kinds(warps);
    if (dump) dump_trace(warps);
    size_t total = 0;
    for (const auto& warp : trace) total += warp.size();
    const int n = static_cast<int>(trace.size());
    CycleGraph graph(n);
    std::vector<int> pc(n), ready(n), opcode(n), done(n), mem_done(n), mem_latency(n, 3), sm(n, 0), free(n, 0);
    std::vector<std::unordered_map<unsigned, int>> board(n);
    const bool grouped = !warps.empty() && !warps.front().insts.empty() && warps.front().insts.front().grouped;
    // Grouped traces and PTX use the configured SM count. Each SM holds the
    // configured CTA capacity, its own L1, and its own memory slot. Plain
    // traces keep one shared slot on SM 0.
    const int kCtasPerSm = config.ctas_per_sm;
    const int sms = grouped ? config.sms : 1;
    std::vector<L1Cache> caches(sms, L1Cache(config.l1_lines, config.l1_banks, config.l1_assoc));
    std::vector<ConstCache> constants(sms, ConstCache(config.const_lines, config.const_assoc));
    std::vector<TexCache> textures(sms, TexCache(config.tex_lines, config.tex_assoc));
    std::vector<ICache> icaches(sms, ICache(grouped ? config.icache_lines : 0, config.icache_assoc));
    std::vector<int> icache_done(sms, 0);
    std::vector<std::uint64_t> icache_line(sms, 0);
    std::vector<char> icache_fill(sms, 0);
    std::vector<int> collect_pc(n, -1);
    std::vector<int> collect_for(n, -1);
    std::vector<int> collect_done(n, 0);
    L2Cache l2(config.l2_lines, config.l2_banks, config.l2_assoc);
    Dram dram(config.dram_banks, config.dram_channels);
    Interconnect xbar;
    std::vector<int> warp_sm(n, grouped ? -1 : 0);
    std::vector<int> last_issued(sms, -1);
    std::vector<int> issued_at(n, -1);
    const bool greedy = config.scheduler == "gto";
    const bool two_level = config.scheduler == "two_level";
    const int schedulers = config.schedulers;
    std::vector<int> last_scheduler(sms, -1);
    std::vector<std::vector<int>> last_group_warp(sms, std::vector<int>(schedulers, -1));
    std::vector<int> occupied(sms, 0);
    std::vector<int> slot(sms, 0);
    std::vector<std::vector<int>> mshr(sms);
    const int kMshr = config.mshr;
    auto ctas = group_ctas(warps);
    std::vector<char> admitted(ctas.size(), grouped ? 0 : 1);
    std::vector<char> finished(ctas.size(), 0);
    int cycle = 0;
    size_t issued = 0;
    int energy = 0;
    int l1_hits = 0;
    int l1_misses = 0;
    int l2_hits = 0;
    int dram_accesses = 0;
    int rf_reads = 0;
    int shared_accesses = 0;
    int constant_accesses = 0;
    int texture_accesses = 0;
    int xbar_transfers = 0;
    int alu_energy = 0;
    int sfu_energy = 0;
    int shared_energy = 0;
    int const_energy = 0;
    int tex_energy = 0;
    int mem_energy = 0;
    auto admit = [&]() {
        if (!grouped) return;
        for (size_t c = 0; c < ctas.size(); ++c) {
            if (admitted[c] || finished[c]) continue;
            int chosen = -1;
            for (int s = 0; s < sms; ++s) {
                if (occupied[s] >= kCtasPerSm) continue;
                if (chosen < 0 || occupied[s] < occupied[chosen]) chosen = s;
            }
            if (chosen < 0) break;
            admitted[c] = 1;
            occupied[chosen] += 1;
            for (int warp : ctas[c].warps) warp_sm[warp] = chosen;
        }
    };
    while (issued < total) {
        if (grouped) {
            for (size_t c = 0; c < ctas.size(); ++c) {
                if (!admitted[c] || finished[c]) continue;
                bool complete = true;
                for (int warp : ctas[c].warps) {
                    if (static_cast<size_t>(pc[warp]) < warps[warp].insts.size() || cycle < done[warp])
                        complete = false;
                }
                if (!complete) continue;
                finished[c] = 1;
                occupied[warp_sm[ctas[c].warps.front()]] -= 1;
            }
        }
        admit();
        for (int s = 0; s < sms; ++s) {
            auto& pending = mshr[s];
            pending.erase(std::remove_if(pending.begin(), pending.end(),
                                         [&](int done_cycle) { return done_cycle <= cycle; }),
                          pending.end());
        }
        dram.begin_cycle(cycle);
        l2.begin_cycle(cycle);
        xbar.begin_cycle(cycle);
        for (auto& cache : caches) cache.begin_cycle(cycle);
        for (int s = 0; s < sms; ++s) {
            if (icache_fill[s] && cycle >= icache_done[s]) {
                icaches[s].install(icache_line[s]);
                icache_fill[s] = 0;
            }
        }
        for (int i = 0; i < n; ++i) {
            opcode[i] = 0;
            sm[i] = warp_sm[i] < 0 ? 0 : warp_sm[i];
            free[i] = 0;
            if (warp_sm[i] < 0) continue;
            free[i] = slot[sm[i]];
            if (static_cast<size_t>(pc[i]) >= warps[i].insts.size()) continue;
            const auto& inst = warps[i].insts[pc[i]];
            opcode[i] = opcode_from_kind(inst.kind);
            // A warp stays at bar.sync until every unfinished warp in its CTA
            // has reached the same barrier.
            if (!barrier_released(warps, pc, i)) opcode[i] = 0;
            // Grouped traces stall on register dependencies. Plain traces keep
            // the previous rule that a warp waits for its last instruction.
            if (inst.grouped) ready[i] = register_ready(inst, board[i]);
            // A fence waits until this warp's earlier memory accesses complete.
            // cta, gl and sys differ in visibility, not in that wait.
            if (inst.opcode.rfind("membar.", 0) == 0 || inst.opcode.rfind("fence.", 0) == 0 ||
                inst.opcode == "cp.async.wait_group" ||
                inst.opcode == "cp.async.wait_all")
                ready[i] = std::max(ready[i], mem_done[i]);
            // An instruction-cache miss stalls the warp until that SM finishes the fill.
            if (config.icache_lines > 0 && inst.grouped) {
                auto line = inst.pc / 4;
                if (!icaches[sm[i]].contains(line)) {
                    opcode[i] = 0;
                    if (!icache_fill[sm[i]]) {
                        icache_fill[sm[i]] = 1;
                        icache_line[sm[i]] = line;
                        icache_done[sm[i]] = cycle + xbar.wait() + 16 + dram.latency(line);
                        dram.access(line);
                        xbar.transfer();
                    }
                }
            }
            mem_latency[i] = memory_latency(inst, caches[sm[i]], constants[sm[i]], textures[sm[i]], l2, dram, xbar);
            // A source-register bank conflict delays operand collection before issue.
            if (grouped && opcode[i] && cycle >= ready[i]) {
                int delay = operand_delay(inst, config.reg_banks);
                int here = static_cast<int>(pc[i]);
                if (delay > 0 && collect_pc[i] != here) {
                    if (collect_for[i] != here) {
                        collect_for[i] = here;
                        collect_done[i] = cycle + delay;
                    }
                    if (cycle < collect_done[i]) opcode[i] = 0;
                    else collect_pc[i] = here;
                }
            }
        }
        // Each SM issues at most one ready warp per cycle.
        // Round-robin rotates after the last issued warp. Greedy-then-oldest
        // keeps that warp while it can issue, then takes the warp that has
        // waited longest. Plain traces keep the earlier rule that every
        // ready warp may issue.
        if (grouped) {
            std::vector<int> chosen(sms, -1);
            auto eligible = [&](int i, int s) {
                if (warp_sm[i] != s || !opcode[i] || cycle < ready[i]) return false;
                if (opcode[i] == 2 && cycle < free[i]) return false;
                if (opcode[i] == 2 && caches[s].miss(warps[i].insts[pc[i]]) &&
                    static_cast<int>(mshr[s].size()) >= kMshr)
                    return false;
                return true;
            };
            for (int s = 0; s < sms; ++s) {
                if (greedy) {
                    int last = last_issued[s];
                    if (last >= 0 && eligible(last, s)) chosen[s] = last;
                    else {
                        for (int i = 0; i < n; ++i) {
                            if (!eligible(i, s)) continue;
                            if (chosen[s] < 0 || issued_at[i] < issued_at[chosen[s]] ||
                                (issued_at[i] == issued_at[chosen[s]] && i < chosen[s]))
                                chosen[s] = i;
                        }
                    }
                } else if (two_level) {
                    for (int step = 1; step <= schedulers && chosen[s] < 0; ++step) {
                        int group = (last_scheduler[s] + step) % schedulers;
                        int start = last_group_warp[s][group];
                        for (int offset = 1; offset <= n; ++offset) {
                            int i = (start + offset) % n;
                            if (i % schedulers != group || !eligible(i, s)) continue;
                            chosen[s] = i;
                            last_group_warp[s][group] = i;
                            last_scheduler[s] = group;
                            break;
                        }
                    }
                } else {
                    for (int step = 1; step <= n; ++step) {
                        int i = (last_issued[s] + step) % n;
                        if (!eligible(i, s)) continue;
                        chosen[s] = i;
                        break;
                    }
                }
                if (chosen[s] >= 0) {
                    last_issued[s] = chosen[s];
                    issued_at[chosen[s]] = cycle;
                }
            }
            for (int i = 0; i < n; ++i) {
                bool keep = false;
                for (int pick : chosen) keep = keep || pick == i;
                if (!keep) opcode[i] = 0;
            }
        }
        // Reserve DRAM banks and the interconnect in issue order so a later request waits.
        for (int i = 0; i < n; ++i) {
            if (!opcode[i]) continue;
            const auto& inst = warps[i].insts[pc[i]];
            mem_latency[i] = memory_latency(inst, caches[sm[i]], constants[sm[i]], textures[sm[i]], l2, dram, xbar);
            caches[sm[i]].access_dram(inst, l2, dram);
            constants[sm[i]].access_dram(inst, dram);
            textures[sm[i]].access_dram(inst, dram);
            if ((inst.kind == 'M' && caches[sm[i]].miss(inst)) ||
                constants[sm[i]].miss(inst) || textures[sm[i]].miss(inst)) {
                xbar.transfer();
                ++xbar_transfers;
            }
        }
        auto step = graph.run(cycle, opcode, ready, free, mem_latency, sm);
        if (verify) {
            auto expected = scalar_step(cycle, opcode, ready, free, mem_latency, sm);
            if (step.ready != expected.ready || step.issued != expected.issued ||
                step.memory_free != expected.memory_free)
                throw std::runtime_error("Graph mismatch at cycle " + std::to_string(cycle));
        }
        std::vector<char> missed(n, 0);
        for (int i = 0; i < n; ++i) {
            if (!step.issued[i]) continue;
            const auto& inst = warps[i].insts[pc[i]];
            int latency = mem_latency[i];
            done[i] = std::max(done[i], cycle + latency);
            missed[i] = grouped && caches[sm[i]].miss(inst);
            bool dram_miss = false;
            if (missed[i])
                for (auto address : inst.addresses)
                    if (!l2.contains(address / 128)) dram_miss = true;
            caches[sm[i]].install(inst, l2, dram);
            constants[sm[i]].install(inst, dram);
            textures[sm[i]].install(inst, dram);
            if (inst.kind == 'M' || inst.kind == 'S' || inst.kind == 'C' || inst.kind == 'T')
                mem_done[i] = std::max(mem_done[i], cycle + latency);
            if (inst.grouped)
                for (unsigned reg : inst.dest) board[i][reg] = cycle + latency;
            pc[i] += 1;
            issued += 1;
            energy += instruction_energy(inst.kind);
            if (inst.kind == 'A' || inst.kind == 'B') alu_energy += 1;
            else if (inst.kind == 'S') shared_energy += 4;
            else if (inst.kind == 'C') const_energy += 3;
            else if (inst.kind == 'T') tex_energy += 5;
            else mem_energy += 8;
            if (special_function(inst.opcode)) {
                energy += 2;
                sfu_energy += 2;
            }
            if (inst.grouped) rf_reads += static_cast<int>(inst.src.size());
            if (inst.kind == 'S') ++shared_accesses;
            if (inst.kind == 'C') ++constant_accesses;
            if (inst.kind == 'T') ++texture_accesses;
            if (grouped && inst.kind == 'M' && !inst.addresses.empty()) {
                if (missed[i]) {
                    ++l1_misses;
                    energy += 4;
                    mem_energy += 4;
                    if (dram_miss) {
                        ++dram_accesses;
                        energy += 8;
                        mem_energy += 8;
                    } else {
                        ++l2_hits;
                    }
                } else {
                    ++l1_hits;
                    energy += 1;
                    mem_energy += 1;
                }
            }
            // A miss keeps its MSHR until the full latency completes, but the
            // issue port is free on the next cycle so another miss can start.
            if (missed[i]) {
                mshr[sm[i]].push_back(cycle + latency);
                slot[sm[i]] = cycle + 1;
            }
        }
        if (!grouped) ready = step.ready;
        for (int i = 0; i < n; ++i)
            if (warp_sm[i] >= 0 && !missed[i]) slot[warp_sm[i]] = step.memory_free[i];
        ++cycle;
        if (cycle > 10000000) throw std::runtime_error("simulation exceeded cycle limit");
    }
    const auto& finish = (!warps.empty() && !warps.front().insts.empty() &&
                          warps.front().insts.front().grouped) ? done : ready;
    const int cycles = *std::max_element(finish.begin(), finish.end());
    const int leakage = cycles * sms * config.leakage;
    std::cout << "cycles=" << cycles
              << " issued=" << issued << " warps=" << n << " energy=" << energy
              << " leakage=" << leakage << " total_energy=" << energy + leakage
              << " l1_hit=" << l1_hits << " l1_miss=" << l1_misses
              << " l2_hit=" << l2_hits << " dram=" << dram_accesses
              << " rf_reads=" << rf_reads << " shared=" << shared_accesses
              << " constant=" << constant_accesses << " texture=" << texture_accesses
              << " xbar=" << xbar_transfers
              << " alu_energy=" << alu_energy << " sfu_energy=" << sfu_energy
              << " shared_energy=" << shared_energy << " const_energy=" << const_energy
              << " tex_energy=" << tex_energy << " mem_energy=" << mem_energy
              << " rf_energy=" << rf_reads << '\n';
    return cycles;
}

bool command_list(const std::filesystem::path& path) {
    return path.extension() == ".g" || path.filename() == "kernelslist";
}

int simulate(const char* path, bool verify, bool dump, const SimConfig& config) {
    if (command_list(path)) {
        int total = 0;
        for (const auto& command : read_command_list(path)) {
            if (command.kind == CommandKind::MemcpyHtoD) {
                const int cycles = memcpy_cycles(command.address, command.bytes, config);
                if (verify) {
                    Dram dram(config.dram_banks, config.dram_channels);
                    int expect = 0;
                    const auto first = command.address / 128;
                    const auto last = (command.address + command.bytes - 1) / 128;
                    for (auto line = first; line <= last; ++line) {
                        dram.begin_cycle(expect);
                        const int latency = dram.latency(line);
                        dram.access(line);
                        expect += latency;
                    }
                    if (cycles != expect) throw std::runtime_error("memcpy cycle mismatch");
                }
                std::cout << "memcpy cycles=" << cycles << " address=" << command.address
                          << " bytes=" << command.bytes << '\n';
                total += cycles;
            } else {
                total += simulate_warps(load_trace(command.path), verify, dump, config);
            }
        }
        std::cout << "total_cycles=" << total << '\n';
        return 0;
    }
    if (std::filesystem::path(path).extension() == ".launch") {
        int total = 0;
        for (const auto& warps : execute_launch(path, config))
            total += simulate_warps(warps, verify, dump, config);
        std::cout << "total_cycles=" << total << '\n';
        return 0;
    }
    const auto warps = std::filesystem::path(path).extension() == ".ptx" ? run_ptx(path, nullptr, &config) : load_trace(path);
    simulate_warps(warps, verify, dump, config);
    return 0;
}

#ifndef GPUSIM_NO_MAIN
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: gpusim TRACE [--verify] [--dump] [--config FILE]\n";
        return 2;
    }
    bool verify = false, dump = false;
    std::string config_path;
    for (int i = 2; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--verify") verify = true;
        else if (flag == "--dump") dump = true;
        else if (flag == "--config" && i + 1 < argc) config_path = argv[++i];
        else {
            std::cerr << "Usage: gpusim TRACE [--verify] [--dump] [--config FILE]\n";
            return 2;
        }
    }
    try {
        SimConfig config = config_path.empty() ? SimConfig{} : load_config(config_path);
        return simulate(argv[1], verify, dump, config);
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
#endif
