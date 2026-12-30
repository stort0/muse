// Deterministic throughput benchmark for Muse Glimmer.
//
// Measures prompt processing (pp) and greedy token generation (tg) at temperature 0
// across prose, code and structured inputs.  Each input reports medians over multiple
// repetitions plus speculative statistics, and can append summary rows to a CSV file
// for tracking optimizations over time.

#include "session.hpp"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace muse;

namespace {

struct Options {
    std::string model;
    std::string label = "baseline";
    std::string csv;
    std::string inputs = "prose,code,structured";
    int64_t ctx = 8192;
    int pp_tokens = 512;
    int tg_tokens = 128;
    int spec = 15;
    int runs = 5;
    int warmup = 1;
    int prompt_chunk = 896;
    bool profile = false;
};

void usage(const char* a0) {
    std::fprintf(stderr,
        "usage: %s MODEL.muse [options]\n"
        "  --ctx N            context length (default 8192)\n"
        "  --pp N             prompt tokens for prefill benchmark (default 512)\n"
        "  --tg N             tokens generated for decode benchmark (default 128)\n"
        "  --spec N           speculative draft tokens, 0 disables (default 15)\n"
        "  --runs N           measured repetitions (default 5)\n"
        "  --warmup N         warmup repetitions (default 1)\n"
        "  --prompt-chunk N   prompt chunk size (default 896)\n"
        "  --inputs LIST      comma-separated: prose,code,structured (default all)\n"
        "  --label TEXT       label for CSV row (default baseline)\n"
        "  --csv FILE         append median summary rows to CSV (header created if absent)\n"
        "  --profile          bracket measured runs with cudaProfilerStart/Stop (nsys/ncu capture)\n",
        a0);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string utc_now() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

struct InputSpec {
    std::string name;
    std::string corpus;
};

const std::vector<InputSpec>& input_specs() {
    static const std::vector<InputSpec> specs = {
        {"prose",
         "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the distant "
         "mountains. In a small workshop near the river, an engineer studies circuits, writes careful "
         "notes, and tests each design until it behaves exactly as expected. Reliable systems emerge "
         "from simple parts, clear measurements, and patience. Snow fell quietly across the valley as "
         "the evening train carried passengers toward the coast. A librarian sorted returned books, "
         "setting each volume beside the reading lamp before closing the oak cabinet. Meanwhile, a "
         "team of astronomers compared photographs of the same nebula, noting subtle changes in color "
         "and brightness from one month to the next. When the storm finally passed, the harbor looked "
         "calm again, with fishing boats resting in rows beneath a pale orange sky. Children ran along "
         "the seawall, laughing at the gulls and counting the waves that broke against the stones."},
        {"code",
         "#include <algorithm>\n"
         "#include <cstdint>\n"
         "#include <vector>\n\n"
         "struct Segment {\n"
         "    int64_t start;\n"
         "    int64_t length;\n"
         "    double weight;\n"
         "};\n\n"
         "static double score_segments(const std::vector<Segment>& items, int64_t limit) {\n"
         "    double total = 0.0;\n"
         "    std::vector<Segment> active;\n"
         "    for (const auto& seg : items) {\n"
         "        if (seg.start < 0 || seg.length <= 0) continue;\n"
         "        if (seg.start + seg.length > limit) break;\n"
         "        active.push_back(seg);\n"
         "    }\n"
         "    std::sort(active.begin(), active.end(), [](const Segment& a, const Segment& b) {\n"
         "        return a.start < b.start;\n"
         "    });\n"
         "    for (size_t i = 0; i < active.size(); ++i) {\n"
         "        const double overlap = i > 0 ? (double)(active[i - 1].start + active[i - 1].length) : 0.0;\n"
         "        total += active[i].weight * (active[i].length - std::min<double>(overlap, active[i].length));\n"
         "    }\n"
         "    return total;\n"
         "}\n\n"
         "def merge_intervals(intervals):\n"
         "    if not intervals:\n"
         "        return []\n"
         "    ordered = sorted(intervals, key=lambda pair: pair[0])\n"
         "    merged = [list(ordered[0])]\n"
         "    for lo, hi in ordered[1:]:\n"
         "        if lo <= merged[-1][1]:\n"
         "            merged[-1][1] = max(merged[-1][1], hi)\n"
         "        else:\n"
         "            merged.append([lo, hi])\n"
         "    return [tuple(pair) for pair in merged]\n"},
        {"structured",
         "{\n"
         "  \"service\": \"inference-gateway\",\n"
         "  \"version\": 4,\n"
         "  \"regions\": [\n"
         "    {\"id\": \"us-west\", \"replicas\": 3, \"healthy\": true, \"latency_ms\": 18},\n"
         "    {\"id\": \"us-east\", \"replicas\": 4, \"healthy\": true, \"latency_ms\": 21},\n"
         "    {\"id\": \"eu-central\", \"replicas\": 2, \"healthy\": false, \"latency_ms\": 44}\n"
         "  ],\n"
         "  \"limits\": {\"max_batch\": 64, \"max_tokens\": 4096, \"timeout_s\": 30},\n"
         "  \"rows\": [\n"
         "    {\"date\": \"2026-02-01\", \"model\": \"alpha\", \"requests\": 1204, \"errors\": 3, \"mean_ms\": 42.5},\n"
         "    {\"date\": \"2026-02-02\", \"model\": \"alpha\", \"requests\": 1388, \"errors\": 5, \"mean_ms\": 40.9},\n"
         "    {\"date\": \"2026-02-03\", \"model\": \"beta\", \"requests\": 994, \"errors\": 1, \"mean_ms\": 36.2},\n"
         "    {\"date\": \"2026-02-04\", \"model\": \"beta\", \"requests\": 1102, \"errors\": 2, \"mean_ms\": 37.8}\n"
         "  ],\n"
         "  \"notes\": [\"retry with backoff\", \"keep audit log\", \"validate schema before write\"],\n"
         "  \"checks\": {\"disk_free_gb\": 182.4, \"queue_depth\": 7, \"workers_ready\": 12}\n"
         "}\n"},
    };
    return specs;
}

bool make_prompt(Engine& eng, const std::string& corpus, int n_tokens, std::vector<int32_t>& out,
                 std::string& err) {
    std::vector<int32_t> base;
    if (!eng.tokenizer.encode(corpus, true, {}, {}, base, err)) return false;
    std::vector<int32_t> clean;
    clean.reserve(base.size());
    for (int32_t t : base)
        if (!eng.tokenizer.is_special(t)) clean.push_back(t);
    if (clean.empty()) { err = "empty filtered benchmark corpus"; return false; }
    out.clear();
    out.reserve((size_t) n_tokens);
    size_t i = 0;
    while ((int) out.size() < n_tokens) {
        out.push_back(clean[i % clean.size()]);
        ++i;
    }
    return true;
}

struct KindResult {
    std::string name;
    double pp_ms = 0.0, pp_tps = 0.0;
    double tg_ms = 0.0, tg_tps = 0.0;
    double acc = 0.0, rows_per_tok = 0.0;
};

double geomean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += std::log(std::max(x, 1e-12));
    return std::exp(s / (double) v.size());
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing argument for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--ctx") o.ctx = std::stoll(need("--ctx"));
        else if (a == "--pp") o.pp_tokens = std::stoi(need("--pp"));
        else if (a == "--tg") o.tg_tokens = std::stoi(need("--tg"));
        else if (a == "--spec") o.spec = std::stoi(need("--spec"));
        else if (a == "--runs") o.runs = std::stoi(need("--runs"));
        else if (a == "--warmup") o.warmup = std::stoi(need("--warmup"));
        else if (a == "--prompt-chunk") o.prompt_chunk = std::stoi(need("--prompt-chunk"));
        else if (a == "--inputs") o.inputs = need("--inputs");
        else if (a == "--label") o.label = need("--label");
        else if (a == "--csv") o.csv = need("--csv");
        else if (a == "--profile") o.profile = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        } else {
            if (!o.model.empty()) { std::fprintf(stderr, "unexpected argument %s\n", a.c_str()); return 2; }
            o.model = a;
        }
    }
    if (o.model.empty()) { std::fprintf(stderr, "error: model file is required\n\n"); usage(argv[0]); return 2; }
    if (o.pp_tokens < 1 || o.tg_tokens < 1 || o.runs < 1 || o.ctx < 1024) {
        std::fprintf(stderr, "invalid benchmark parameters\n");
        return 2;
    }
    if ((int64_t) o.pp_tokens + o.tg_tokens + 16 > o.ctx) {
        std::fprintf(stderr, "pp + tg does not fit in --ctx %lld\n", (long long) o.ctx);
        return 2;
    }

    std::vector<InputSpec> selected;
    {
        size_t pos = 0;
        while (pos <= o.inputs.size()) {
            size_t comma = o.inputs.find(',', pos);
            std::string name = o.inputs.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!name.empty()) {
                bool found = false;
                for (const InputSpec& s : input_specs()) {
                    if (s.name == name) { selected.push_back(s); found = true; break; }
                }
                if (!found) { std::fprintf(stderr, "unknown input kind %s\n", name.c_str()); return 2; }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if (selected.empty()) { std::fprintf(stderr, "no input kinds selected\n"); return 2; }

    Engine eng;
    std::string err;
    if (!eng.init(o.model, o.ctx, o.spec, o.prompt_chunk, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }

    SampleOptions sopt;
    sopt.greedy = true;
    sopt.temperature = 0.0f;
    std::vector<int32_t> out;
    GenStats st;
    std::vector<KindResult> results;

    std::printf("# muse-bench ctx=%lld pp=%d tg=%d spec=%d runs=%d warmup=%d chunk=%d\n",
                (long long) o.ctx, o.pp_tokens, o.tg_tokens, o.spec, o.runs, o.warmup, o.prompt_chunk);
    std::printf("input,run,pp_tokens,pp_ms,pp_tok_s,tg_tokens,tg_ms,tg_tok_s,drafted,accepted,decoded_rows\n");
    std::fflush(stdout);
    if (o.profile) cudaProfilerStart();

    for (const InputSpec& spec : selected) {
        std::vector<int32_t> pp_prompt, tg_prompt;
        if (!make_prompt(eng, spec.corpus, o.pp_tokens, pp_prompt, err) ||
            !make_prompt(eng, spec.corpus, std::min(o.pp_tokens, 128), tg_prompt, err)) {
            std::fprintf(stderr, "prompt setup failed for %s: %s\n", spec.name.c_str(), err.c_str());
            return 1;
        }
        for (int i = 0; i < o.warmup; ++i) {
            eng.clear_prompt_cache();
            if (!eng.generate(pp_prompt, 1, o.spec, sopt, false, out, st, err)) {
                std::fprintf(stderr, "warmup pp failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            eng.clear_prompt_cache();
            if (!eng.generate(tg_prompt, o.tg_tokens + 1, o.spec, sopt, false, out, st, err)) {
                std::fprintf(stderr, "warmup tg failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
        }
        std::vector<double> pp_ms, pp_tps, tg_ms, tg_tps;
        double acc_ratio = 0.0, rows_per_tok = 0.0;
        for (int r = 0; r < o.runs; ++r) {
            eng.clear_prompt_cache();
            if (!eng.generate(pp_prompt, 1, o.spec, sopt, false, out, st, err)) {
                std::fprintf(stderr, "pp run failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            const double pms = st.prompt_ms;
            const double ptps = pms > 0.0 ? (double) o.pp_tokens / (pms / 1000.0) : 0.0;

            eng.clear_prompt_cache();
            if (!eng.generate(tg_prompt, o.tg_tokens + 1, o.spec, sopt, false, out, st, err)) {
                std::fprintf(stderr, "tg run failed for %s: %s\n", spec.name.c_str(), err.c_str());
                return 1;
            }
            const double dtok = (double) std::max<int64_t>(0, st.generated - 1);
            const double tms = st.decode_ms;
            const double ttps = tms > 0.0 ? dtok / (tms / 1000.0) : 0.0;
            pp_ms.push_back(pms);
            pp_tps.push_back(ptps);
            tg_ms.push_back(tms);
            tg_tps.push_back(ttps);
            if (st.drafted > 0) acc_ratio = (double) st.accepted / (double) st.drafted;
            if (dtok > 0.0) rows_per_tok = (double) st.decoded_rows / dtok;

            std::printf("%s,%d,%d,%.3f,%.2f,%lld,%.3f,%.2f,%lld,%lld,%lld\n",
                        spec.name.c_str(), r + 1, o.pp_tokens, pms, ptps, (long long) dtok, tms, ttps,
                        (long long) st.drafted, (long long) st.accepted, (long long) st.decoded_rows);
            std::fflush(stdout);
        }
        KindResult kr;
        kr.name = spec.name;
        kr.pp_ms = median(pp_ms);
        kr.pp_tps = median(pp_tps);
        kr.tg_ms = median(tg_ms);
        kr.tg_tps = median(tg_tps);
        kr.acc = acc_ratio * 100.0;
        kr.rows_per_tok = rows_per_tok;
        results.push_back(kr);
        std::printf("# %s median pp=%.2f tok/s (%.3f ms) | tg=%.2f tok/s (%.3f ms) | spec_acc=%.1f%% rows/tok=%.2f\n",
                    spec.name.c_str(), kr.pp_tps, kr.pp_ms, kr.tg_tps, kr.tg_ms, kr.acc, kr.rows_per_tok);
        std::fflush(stdout);
    }
    if (o.profile) cudaProfilerStop();

    KindResult all;
    all.name = "all";
    {
        std::vector<double> a, b, c, d;
        double acc = 0.0, rows = 0.0;
        for (const KindResult& kr : results) {
            a.push_back(kr.pp_ms); b.push_back(kr.pp_tps);
            c.push_back(kr.tg_ms); d.push_back(kr.tg_tps);
            acc += kr.acc; rows += kr.rows_per_tok;
        }
        all.pp_ms = geomean(a); all.pp_tps = geomean(b);
        all.tg_ms = geomean(c); all.tg_tps = geomean(d);
        all.acc = acc / (double) results.size();
        all.rows_per_tok = rows / (double) results.size();
        std::printf("# all geomean pp=%.2f tok/s (%.3f ms) | tg=%.2f tok/s (%.3f ms) | spec_acc=%.1f%% rows/tok=%.2f\n",
                    all.pp_tps, all.pp_ms, all.tg_tps, all.tg_ms, all.acc, all.rows_per_tok);
        std::fflush(stdout);
    }

    if (!o.csv.empty()) {
        bool exists = false;
        {
            std::ifstream in(o.csv);
            exists = in.good() && in.peek() != std::ifstream::traits_type::eof();
        }
        std::ofstream f(o.csv, std::ios::app);
        if (!f) { std::fprintf(stderr, "cannot open csv %s\n", o.csv.c_str()); return 1; }
        if (!exists) {
            f << "timestamp,label,model,ctx,input,pp_tokens,pp_ms,pp_tok_s,tg_tokens,tg_ms,tg_tok_s,"
                 "spec,spec_acc_pct,rows_per_tok,runs,warmup,prompt_chunk\n";
        }
        const std::string ts = utc_now();
        auto append = [&](const KindResult& kr) {
            f << ts << ',' << o.label << ',' << "muse-glimmer-1.5-30b" << ',' << o.ctx << ','
              << kr.name << ',' << o.pp_tokens << ',' << kr.pp_ms << ',' << kr.pp_tps << ','
              << o.tg_tokens << ',' << kr.tg_ms << ',' << kr.tg_tps << ','
              << o.spec << ',' << kr.acc << ',' << kr.rows_per_tok << ','
              << o.runs << ',' << o.warmup << ',' << o.prompt_chunk << '\n';
        };
        for (const KindResult& kr : results) append(kr);
        if (results.size() > 1) append(all);
        if (!f) { std::fprintf(stderr, "failed writing csv %s\n", o.csv.c_str()); return 1; }
    }
    return 0;
}
