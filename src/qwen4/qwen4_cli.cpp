// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Standalone CLI: Parity Verification & Speed Benchmark
#include "engine_qwen4.hpp"
#include "q4_kernels.cuh"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace yskn_q4;

namespace {
void cli_set_env(const char* name, const std::string& value) {
#ifdef _WIN32
  _putenv_s(name, value.c_str());
#else
  setenv(name, value.c_str(), 1);
#endif
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::string model_path, ple_path, ref_json, dflash2_path, dflash_prompt_json;
  std::string loop_adapter_path, loop_passes_str, loop_omega_str, loop_ref_str;
  bool loop_zero = false;
  std::vector<std::string> steer_specs;
  int max_ctx = 32768;
  bool use_rotg4 = true;
  bool use_graph = true;
  bool do_profile = false;
  bool do_profile_m8 = false;
  bool do_bisect = false;
  bool do_tap_scan = false;
  int bench_steps = 0;
  int bench_prompt = 64;
  std::string bench_widths_json, bench_mtp_json;
  bool ple_mmap = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
    else if (a == "--dflash2" && i + 1 < argc) dflash2_path = argv[++i];
    else if (a == "--dflash-prompt" && i + 1 < argc) dflash_prompt_json = argv[++i];
    else if (a == "--dflash-tap-scan") do_tap_scan = true;
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
    else if (a == "--kv-bf16") use_rotg4 = false;
    else if (a == "--kv-rotg4") use_rotg4 = true;
    else if (a == "--no-graph") use_graph = false;
    else if (a == "--profile") do_profile = true;
    else if (a == "--profile-m8") do_profile_m8 = true;
    else if (a == "--pdl-bisect") do_bisect = true;
    else if (a == "--verify-ref" && i + 1 < argc) ref_json = argv[++i];
    else if (a == "--bench" && i + 1 < argc) bench_steps = std::stoi(argv[++i]);
    else if (a == "--bench-prompt" && i + 1 < argc) bench_prompt = std::stoi(argv[++i]);
    else if (a == "--bench-widths" && i + 1 < argc) bench_widths_json = argv[++i];
    else if (a == "--bench-mtp" && i + 1 < argc) bench_mtp_json = argv[++i];
    else if (a == "--ple-mmap") ple_mmap = true;
    else if (a == "--loop-adapter" && i + 1 < argc) loop_adapter_path = argv[++i];
    else if (a == "--loop-passes" && i + 1 < argc) loop_passes_str = argv[++i];
    else if (a == "--loop-omega" && i + 1 < argc) loop_omega_str = argv[++i];
    else if (a == "--loop-ref" && i + 1 < argc) loop_ref_str = argv[++i];
    else if (a == "--loop-zero") loop_zero = true;
    else if (a == "--steer" && i + 1 < argc) steer_specs.push_back(argv[++i]);
  }
  if (model_path.empty() || ple_path.empty()) {
    std::fprintf(stderr, "Usage: qwen4_cli --model <file.yq4> --ple <file.ple8|.ple4> [--dflash2 <file.yskn>] [--steer SPEC ...] [--loop-adapter <path>] [--loop-passes <1..8>] [--loop-omega <F>] [--max-ctx 32768] [--kv-bf16|--kv-rotg4] [--verify-ref ref_dump.json] [--bench 128] [--bench-prompt 512] [--bench-widths spec.json] [--bench-mtp spec.json] [--ple-mmap]\n");
    return 2;
  }
  if (!loop_adapter_path.empty()) cli_set_env("YSKN_Q4_LOOP_ADAPTER", loop_adapter_path);
  if (!loop_passes_str.empty()) cli_set_env("YSKN_LOOP_PASSES", loop_passes_str);
  if (!loop_omega_str.empty()) cli_set_env("YSKN_LOOP_OMEGA", loop_omega_str);
  if (!loop_ref_str.empty()) cli_set_env("YSKN_LOOP_REF", loop_ref_str);
  if (loop_zero) cli_set_env("YSKN_LOOP_ZERO", "1");

  try {
    auto t0 = std::chrono::steady_clock::now();
    EngineQwen4 eng(model_path, ple_path, max_ctx, use_rotg4, dflash2_path, ple_mmap ? 3 : 0);  // 3 = YSKN_Q4_PLE_MMAP
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    use_graph = use_graph && eng.graph_allowed();
    std::printf("Loaded in %.2fs (%s, graph=%d).\n", load_s, eng.backend_tag().c_str(), use_graph ? 1 : 0);
    for (const auto& sspec : steer_specs) {
      eng.add_steer(sspec);
    }

    if (!ref_json.empty()) {
      std::ifstream f(ref_json);
      auto ref = nlohmann::json::parse(f);
      auto prompt_ids = ref.at("prompt_ids").get<std::vector<int32_t>>();
      auto ref_gen = ref.at("gen_ids").get<std::vector<int32_t>>();
      std::printf("\n=== Parity Check vs %s (%zu prompt tokens, %zu gen tokens) ===\n",
                  ref_json.c_str(), prompt_ids.size(), ref_gen.size());

      std::vector<LayerChecksum> chks;
      auto tp0 = std::chrono::steady_clock::now();
      int32_t tok = eng.prefill(prompt_ids, &chks);
      double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      std::printf("Prefill %zu tokens in %.2f ms (%.1f tok/s)\n", prompt_ids.size(), pf_ms,
                  prompt_ids.size() * 1000.0 / pf_ms);

      const auto& ref_chks = ref.at("layer_checksums");
      for (const auto& lc : chks) {
        std::string key = "layer_" + std::to_string(lc.layer);
        if (ref_chks.contains(key)) {
          float r_rms = ref_chks.at(key).at("rms").get<float>();
          float r_h0 = ref_chks.at(key).at("head4")[0].get<float>();
          std::printf("  L%02d: rms=%.5f (ref %.5f, rel=%.3f%%) | h[0]=%.5f (ref %.5f)\n",
                      lc.layer, lc.rms, r_rms, 100.0f * std::fabs(lc.rms - r_rms) / std::max(1e-6f, r_rms),
                      lc.head4[0], r_h0);
        }
      }

      std::vector<int32_t> got_gen;
      got_gen.push_back(tok);
      auto td0 = std::chrono::steady_clock::now();
      for (size_t s = 1; s < ref_gen.size(); ++s) {
        tok = eng.decode_one(tok, use_graph);
        got_gen.push_back(tok);
      }
      double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      int match = 0;
      for (size_t s = 0; s < ref_gen.size(); ++s) {
        if (got_gen[s] == ref_gen[s]) ++match;
      }
      std::printf("\nGreedy token match: %d / %zu (first mismatch = ", match, ref_gen.size());
      int first_mm = -1;
      for (size_t s = 0; s < ref_gen.size(); ++s) {
        if (got_gen[s] != ref_gen[s]) { first_mm = int(s); break; }
      }
      std::printf("%d) | Decode 31 tok in %.2f ms (%.1f tok/s)\n", first_mm, dec_ms, 31.0 * 1000.0 / dec_ms);
      std::printf("  got: ");
      for (int id : got_gen) std::printf("%d ", id);
      std::printf("\n  ref: ");
      for (int id : ref_gen) std::printf("%d ", id);
      std::printf("\n");

      if (do_bisect) {
        const int orig_pdl_mask = q4_get_pdl_mask();
        std::printf("\n=== PDL Domain Bisect (single load!) ===\n");
        const int masks[] = {0, 1, 2, 4, 8, 16, 32, 63};
        const char* names[] = {"NONE(0)", "HC(1)", "GDN(2)", "QSA(4)", "LIN(8)", "MOE(16)", "ARG(32)", "ALL(63)"};
        std::vector<int32_t> base_gen;
        for (int mi = 0; mi < 8; ++mi) {
          q4_set_pdl_mask(masks[mi]);
          eng.reset();
          int32_t t = eng.prefill(prompt_ids);
          std::vector<int32_t> gg;
          gg.push_back(t);
          for (size_t s = 1; s < ref_gen.size(); ++s) {
            t = eng.decode_one(t, use_graph);
            gg.push_back(t);
          }
          if (mi == 0) base_gen = gg;
          int m_ref = 0, m_base = 0, mm_base = -1;
          for (size_t s = 0; s < ref_gen.size(); ++s) {
            if (gg[s] == ref_gen[s]) ++m_ref;
            if (gg[s] == base_gen[s]) ++m_base;
            else if (mm_base < 0) mm_base = int(s);
          }
          std::printf("  mask=%-7s : ref=%2d/%zu | vs_NO_PDL=%2d/%zu (first_mm=%d) | first8=",
                      names[mi], m_ref, ref_gen.size(), m_base, ref_gen.size(), mm_base);
          for (size_t s = 0; s < std::min<size_t>(8, gg.size()); ++s) std::printf("%d ", gg[s]);
          std::printf("\n");
        }
        q4_set_pdl_mask(orig_pdl_mask);
      }

      if (eng.has_dflash2()) {
        // Test DFlash2 speculative decode equivalence vs raw greedy decode (`got_gen`)!
        eng.reset();
        int32_t frontier = eng.prefill(prompt_ids);
        std::vector<int32_t> spec_gen;
        spec_gen.push_back(frontier);
        int rounds = 0, tot_draft = 0, tot_acc = 0;
        auto ts0 = std::chrono::steady_clock::now();
        while (spec_gen.size() < ref_gen.size()) {
          int32_t chunk[8] = {};
          int rem = int(ref_gen.size() - spec_gen.size());
          auto r = eng.decode_speculative_round(frontier, 7, nullptr, 0, chunk, std::min(8, rem), use_graph);
          for (int k = 0; k < r.n_tokens; ++k) spec_gen.push_back(chunk[k]);
          frontier = spec_gen.back();
          ++rounds;
          tot_draft += r.n_drafted;
          tot_acc += r.n_accepted;
        }
        double spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        int m_raw = 0, mm_raw = -1, m_ref = 0;
        for (size_t s = 0; s < ref_gen.size(); ++s) {
          if (spec_gen[s] == got_gen[s]) ++m_raw;
          else if (mm_raw < 0) mm_raw = int(s);
          if (spec_gen[s] == ref_gen[s]) ++m_ref;
        }
        std::printf("\n=== DFlash2 Speculative Parity Check ===\n");
        std::printf("  vs raw_decode: %d / %zu (first_mm=%d) | vs ref: %d / %zu\n",
                    m_raw, ref_gen.size(), mm_raw, m_ref, ref_gen.size());
        std::printf("  %zu new tok in %d rounds (avg %.2f tok/round, accept=%.1f%%) | %.2f ms -> %.1f tok/s\n",
                    ref_gen.size() - 1, rounds, double(ref_gen.size() - 1) / std::max(1, rounds),
                    100.0 * tot_acc / std::max(1, tot_draft), spec_ms,
                    (ref_gen.size() - 1) * 1000.0 / spec_ms);
        std::printf("  spec: ");
        for (int id : spec_gen) std::printf("%d ", id);
        std::printf("\n");

        // Benchmark DFlash2 on a real long prompt (or ref prompt) with proper EOS stop!
        std::vector<int32_t> dp_ids = prompt_ids;
        if (!dflash_prompt_json.empty()) {
          std::ifstream df(dflash_prompt_json);
          auto dj = nlohmann::json::parse(df);
          dp_ids = dj.at("prompt_ids").get<std::vector<int32_t>>();
        }
        const int32_t stops[2] = {248046, 248044};
        const int mode_lo = do_tap_scan ? 0 : 1;
        const int mode_hi = do_tap_scan ? 4 : 2;
        static const char* kTapNames[4] = {"entry(H)", "exit(H)", "post-attn-HC(x)", "post-mlp-HC(x)"};
        for (int tm = mode_lo; tm < mode_hi; ++tm) {
          if (do_tap_scan) eng.set_dflash_tap_mode(tm);
          eng.reset();
          frontier = eng.prefill(dp_ids);
          // Warmup 2 rounds (captures CUDA graphs!)
          for (int w = 0; w < 2; ++w) {
            int32_t chunk[8] = {};
            auto r = eng.decode_speculative_round(frontier, 7, stops, 2, chunk, 8, use_graph);
            frontier = chunk[r.n_tokens - 1];
            if (r.stopped) break;
          }
          eng.reset();
          frontier = eng.prefill(dp_ids);
          int gen_toks = 0;
          rounds = 0; tot_draft = 0; tot_acc = 0;
          ts0 = std::chrono::steady_clock::now();
          while (gen_toks < 256) {
            int32_t chunk[8] = {};
            auto r = eng.decode_speculative_round(frontier, 7, stops, 2, chunk, 8, use_graph);
            gen_toks += r.n_tokens;
            frontier = chunk[r.n_tokens - 1];
            ++rounds;
            tot_draft += r.n_drafted;
            tot_acc += r.n_accepted;
            if (r.stopped) break;
          }
          spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
          std::printf("  DFlash2 [tap=%d:%s] (%zu prompt): %d tok in %d rounds (avg %.2f tok/rnd, accept=%.1f%%, %.2f ms/rnd) | %.2f ms -> %.1f tok/s E2E!\n",
                      tm, kTapNames[tm], dp_ids.size(), gen_toks, rounds,
                      double(gen_toks) / std::max(1, rounds),
                      100.0 * tot_acc / std::max(1, tot_draft),
                      spec_ms / std::max(1, rounds), spec_ms, gen_toks * 1000.0 / spec_ms);
        }
        if (do_tap_scan) eng.set_dflash_tap_mode(1);
      }
    }

    // Cost of a W-row verify + commit round against a plain decode step, on the same greedy tokens. One WIDTH_JSON line per arm.
    if (!bench_widths_json.empty()) {
      std::ifstream wf(bench_widths_json);
      const auto spec = nlohmann::json::parse(wf);
      const int warm = spec.at("warm").get<int>(), count = spec.at("tokens").get<int>(), tail = 8;
      if (warm < 1 || count < 8) throw std::runtime_error("--bench-widths: warm >= 1 and tokens >= 8 required");
      for (const auto& p : spec.at("prompts")) {
        const auto ids = p.at("prompt_ids").get<std::vector<int32_t>>();
        eng.reset();
        std::vector<int32_t> ref{eng.prefill(ids)};
        while (static_cast<int>(ref.size()) < warm + count + tail + 1) ref.push_back(eng.decode_one(ref.back(), true, false));
        nlohmann::json arms = p.contains("arms") ? p.at("arms") : spec.value("arms", nlohmann::json::array());
        if (arms.empty()) for (const int W : spec.at("widths").get<std::vector<int>>()) arms.push_back({{"width", W}});
        for (size_t arm = 0; arm < arms.size(); ++arm) {
          const int W = arms[arm].at("width").get<int>();
          const bool fill = arms[arm].value("fill", false), profile = arms[arm].value("profile", false), m2 = arms[arm].value("m2", false);
          eng.set_expert_cache_verify_fill(fill);
          eng.set_verify_dense_m2(m2);
          eng.reset();
          int warm_bad = eng.prefill(ids) != ref[0], bad = 0, tail_bad = 0;
          for (int i = 0; i < warm; ++i) warm_bad += eng.decode_one(ref[i], true, false) != ref[i + 1];
          std::vector<double> ms;
          const int used = (profile ? std::min(count, 48) : count) / W * W;
          const auto before = eng.expert_cache_stats();
          if (profile) eng.bench_profile_begin();
          if (W == 1) {
            for (int i = 0; i < used; ++i) {
              const auto t0 = std::chrono::steady_clock::now();
              const int32_t next = eng.decode_one(ref[warm + i], !profile, false);
              ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
              bad += next != ref[warm + i + 1];
            }
          } else {
            bad = eng.bench_verify_rounds(std::vector<int32_t>(ref.begin() + warm, ref.begin() + warm + used + 1), W, ms, !profile);
          }
          nlohmann::json ops = nlohmann::json::object();
          if (profile) for (const auto& [name, total] : eng.bench_profile_end()) ops[name] = total * W / used;
          const auto after = eng.expert_cache_stats();
          // Plain decode after the arm: wrong committed state would show here.
          for (int i = 0; i < tail; ++i) tail_bad += eng.decode_one(ref[warm + used + i], true, false) != ref[warm + used + i + 1];
          nlohmann::json row = {{"prompt", p.at("name")}, {"prompt_tokens", ids.size()}, {"arm", arm}, {"width", W},
                                {"fill", fill}, {"m2", m2}, {"profile", profile}, {"tokens", used}, {"mismatches", bad},
                                {"warm_mismatches", warm_bad}, {"tail_mismatches", tail_bad},
                                {"cache_hits", after.first - before.first}, {"cache_misses", after.second - before.second}, {"ms", ms}};
          if (profile) row["ops_ms_per_round"] = ops;
          std::printf("WIDTH_JSON %s\n", row.dump().c_str());
          std::fflush(stdout);
        }
      }
    }

    // Greedy decode of the same prompt with and without the MTP drafter (YSKN_Q4_MTP). One MTP_JSON line per arm.
    // Spec: {"tokens": N, "prompts": [{"name", "prompt_ids", "arms": ["plain", "mtp", "replay"], "replay_tokens": [..]}], "dump_dir": optional, "hash": optional}
    // replay: plain steps over replay_tokens (the text of an earlier arm); lists where the plain argmax is another token.
    // hash: also report a hash of the saved state after the prompt and at the end (is the arithmetic repeatable?).
    if (!bench_mtp_json.empty()) {
      std::ifstream mf(bench_mtp_json);
      const auto spec = nlohmann::json::parse(mf);
      const int count = spec.at("tokens").get<int>();
      if (count < 2) throw std::runtime_error("--bench-mtp: tokens >= 2 required");
      const std::string dump_dir = spec.value("dump_dir", std::string());
      const bool hashing = spec.value("hash", false);
      auto state_hash = [&]() -> std::string {
        if (!hashing) return "";
        std::vector<uint8_t> blob(eng.state_bytes());
        const uint64_t n = eng.state_save(blob.data(), blob.size());
        uint64_t h = 1469598103934665603ull;
        for (uint64_t i = 0; i < n; ++i) h = (h ^ blob[i]) * 1099511628211ull;
        return std::to_string(h);
      };
      for (const auto& p : spec.at("prompts")) {
        const auto ids = p.at("prompt_ids").get<std::vector<int32_t>>();
        for (const auto& mode : p.at("arms").get<std::vector<std::string>>()) {
          if (mode != "plain" && mode != "mtp" && mode != "replay") throw std::runtime_error("--bench-mtp: unknown arm " + mode);
          if (mode == "mtp" && !eng.has_mtp()) throw std::runtime_error("--bench-mtp: the mtp arm needs YSKN_Q4_MTP");
          Q4MtpDump dump;
          const bool dumping = mode == "mtp" && !dump_dir.empty();
          if (dumping) eng.set_mtp_dump(&dump);
          eng.reset();
          const auto before = eng.expert_cache_stats();
          const auto tp = std::chrono::steady_clock::now();
          std::vector<int32_t> toks{eng.prefill(ids)};
          const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
          const std::string hash_prompt = state_hash();
          std::vector<double> round_ms, draft_ms;
          std::vector<int> round_tokens;
          int drafted = 0, accepted = 0;
          std::vector<int> replay_differs;
          if (mode == "replay") {
            const auto text = p.at("replay_tokens").get<std::vector<int32_t>>();
            if (text.empty()) throw std::runtime_error("--bench-mtp: empty replay_tokens");
            if (toks[0] != text[0]) replay_differs.push_back(0);
            for (size_t i = 0; i + 1 < text.size(); ++i)
              if (eng.decode_one(text[i], use_graph, false) != text[i + 1]) replay_differs.push_back(static_cast<int>(i) + 1);
            toks = text;
          }
          while (mode != "replay" && static_cast<int>(toks.size()) <= count) {
            const auto t0 = std::chrono::steady_clock::now();
            Q4MtpRound r;
            if (mode == "mtp") {
              r = eng.mtp_round(toks.back(), count + 1 - static_cast<int>(toks.size()), use_graph);
            } else {
              r.tokens[0] = eng.decode_one(toks.back(), use_graph, false);
              r.n_tokens = 1;
            }
            round_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            round_tokens.push_back(r.n_tokens);
            draft_ms.push_back(r.draft_ms);
            drafted += r.drafted;
            accepted += r.accepted;
            toks.insert(toks.end(), r.tokens, r.tokens + r.n_tokens);
          }
          const auto after = eng.expert_cache_stats();
          const std::string hash_end = state_hash();
          size_t vram_free = 0, vram_total = 0;
          if (cudaMemGetInfo(&vram_free, &vram_total) != cudaSuccess) throw std::runtime_error("--bench-mtp: cudaMemGetInfo failed");
          if (dumping) {
            eng.set_mtp_dump(nullptr);
            auto save = [&](const char* name, const void* data, size_t bytes) {
              std::ofstream f(dump_dir + "/" + p.at("name").get<std::string>() + "." + name, std::ios::binary);
              f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
              if (!f) throw std::runtime_error(std::string("--bench-mtp: cannot write the dump file ") + name);
            };
            save("H.f32", dump.H.data(), dump.H.size() * 4);
            save("ids.i32", dump.ids.data(), dump.ids.size() * 4);
            save("hidden.f32", dump.hidden.data(), dump.hidden.size() * 4);
            save("pos.i32", dump.pos.data(), dump.pos.size() * 4);
            save("next.i32", dump.next.data(), dump.next.size() * 4);
            save("draft.i32", dump.draft.data(), dump.draft.size() * 4);
          }
          const nlohmann::json row = {{"prompt", p.at("name")}, {"prompt_tokens", ids.size()}, {"arm", mode},
                                      {"dump", dumping}, {"prefill_ms", prefill_ms}, {"drafted", drafted}, {"accepted", accepted},
                                      {"cache_hits", after.first - before.first}, {"cache_misses", after.second - before.second},
                                      {"vram_bytes", eng.vram_bytes()}, {"vram_free", vram_free}, {"hash_prompt", hash_prompt},
                                      {"hash_end", hash_end}, {"replay_differs", replay_differs}, {"tokens", toks}, {"round_tokens", round_tokens},
                                      {"round_ms", round_ms}, {"draft_ms", draft_ms}};
          std::printf("MTP_JSON %s\n", row.dump().c_str());
          std::fflush(stdout);
        }
      }
    }

    if (bench_steps > 0) {
      eng.reset();
      std::vector<int32_t> prompt(bench_prompt, 1000);
      prompt[0] = 248045;
      auto tp0 = std::chrono::steady_clock::now();
      int32_t tok = eng.prefill(prompt);
      double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      // Warmup 8 steps (update_draft=false -> pure target decode speed!)
      for (int w = 0; w < 8; ++w) tok = eng.decode_one(tok, use_graph, /*update_draft=*/false);
      auto td0 = std::chrono::steady_clock::now();
      for (int s = 0; s < bench_steps; ++s) tok = eng.decode_one(tok, use_graph, /*update_draft=*/false);
      double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      std::printf("\n=== Benchmark (ctx=%d, graph=%d, kv=%s) ===\n",
                  bench_prompt, use_graph ? 1 : 0, use_rotg4 ? "RotG4-256" : "BF16");
      std::printf("  Prefill %d tok: %.2f ms (%.1f tok/s)\n", bench_prompt, pf_ms, bench_prompt * 1000.0 / pf_ms);
      std::printf("  Decode  %d tok: %.2f ms (%.2f ms/tok -> %.1f tok/s) | VRAM=%.2f GiB\n",
                  bench_steps, dec_ms, dec_ms / bench_steps, bench_steps * 1000.0 / dec_ms,
                  double(eng.vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
      if (do_profile) {
        eng.profile_decode(16);
      }
      if (do_profile_m8) {
        eng.profile_verify_m8(16);
      }
    } else if (do_profile || do_profile_m8) {
      eng.reset();
      std::vector<int32_t> prompt(bench_prompt, 1000);
      prompt[0] = 248045;
      eng.prefill(prompt);
      if (do_profile) eng.profile_decode(16);
      if (do_profile_m8) eng.profile_verify_m8(16);
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "ERROR: %s\n", ex.what());
    return 1;
  }
  return 0;
}
