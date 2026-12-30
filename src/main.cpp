#include "session.hpp"
#include "chat.hpp"
#include "server.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace muse;

static std::string slurp(const std::string& path, bool& ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { ok = false; return {}; }
    std::ostringstream ss;
    ss << f.rdbuf();
    ok = true;
    return ss.str();
}

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s MODEL.muse [options]\n"
        "\n"
        "Modes:\n"
        "  (default)              interactive chat (prompt <> answer loop on stdin/stdout)\n"
        "  --serve                OpenAI-compatible HTTP server (/v1/models, /v1/chat/completions, /v1/completions)\n"
        "  --prompt TEXT          one-shot raw completion (also --prompt-file / --tokens / --score-file)\n"
        "\n"
        "Options:\n"
        "  --model FILE           model pack path (positional MODEL.muse is equivalent; required)\n"
        "  --ctx N                context length (default 262144)\n"
        "  --spec N               max speculative draft tokens, 0 disables (default 15)\n"
        "  --max-tokens N         max tokens per response (default: uncapped; 0 = uncapped)\n"
        "  --prompt-chunk N       prompt chunk size (default 896)\n"
        "  --temp T --top-p P --top-k K --seed S   sampling (default greedy)\n"
        "  --image FILE           image for one-shot --prompt (repeatable)\n"
        "  --image-max-tokens N   max image cells (default: uncapped; 0 = uncapped)\n"
        "  --system TEXT          default system instructions for interactive chat\n"
        "  --reasoning-effort E   low | medium | high | xhigh (default xhigh)\n"
        "  --hide-reasoning       do not display the model's thinking in interactive chat\n"
        "  --host ADDR            server bind address (default 127.0.0.1)\n"
        "  --port N               server port (default 8080)\n"
        "  --served-model-name ID model id returned by /v1/models (default muse-glimmer-1.5-30b)\n"
        "  --no-stop-eos --no-print --print-ids --score-file FILE --bench\n"
        "\n"
        "Chat commands: /exit, /reset, /help\n",
        argv0);
}

static void print_stats(const GenStats& st) {
    const double dec_tok = (double) std::max<int64_t>(0, st.generated - 1);
    const double tps = st.decode_ms > 0 ? dec_tok / (st.decode_ms / 1000.0) : 0.0;
    std::fprintf(stderr,
                 "[muse] prompt=%lld tok in %.1f ms (%.1f t/s) | gen=%lld tok in %.1f ms (%.1f t/s) | "
                 "rounds=%lld drafted=%lld accepted=%lld (%.1f%%) rows=%lld cached=%lld\n",
                 (long long) st.prompt_tokens, st.prompt_ms,
                 st.prompt_ms > 0 ? st.prompt_tokens / (st.prompt_ms / 1000.0) : 0.0,
                 (long long) st.generated, st.decode_ms, tps,
                 (long long) st.rounds, (long long) st.drafted, (long long) st.accepted,
                 st.drafted ? 100.0 * (double) st.accepted / (double) st.drafted : 0.0,
                 (long long) st.decoded_rows, (long long) st.cached_tokens);
}

static int run_chat_mode(Engine& eng, int max_new, int spec, const SampleOptions& opt,
                         const std::string& reasoning_effort, const std::string& system_text,
                         bool show_reasoning, std::string& err) {
    int32_t eot = -1, end_text = -1;
    if (!special_token_id(eng.tokenizer, "<|eot|>", eot, err) ||
        !special_token_id(eng.tokenizer, "<|end_of_text|>", end_text, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const std::vector<int32_t> stop_ids = {eot, end_text};
    std::vector<ChatMessage> history;
    if (!system_text.empty()) history.push_back({"system", system_text, {}});

    const std::string max_desc = max_new > 0 ? std::to_string(max_new) : std::string("uncapped");
    std::fprintf(stderr, "[muse] chat mode (ctx=%lld, spec=%d, max-tokens=%s) — /exit to quit, /reset to clear history\n",
                 (long long) eng.m.context, spec, max_desc.c_str());
    std::string line;
    for (;;) {
        std::fputc('>', stdout);
        std::fputc(' ', stdout);
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/help") {
            std::fprintf(stderr, "chat commands: /exit, /quit, /reset, /help\n");
            continue;
        }
        if (line == "/reset") {
            history.clear();
            if (!system_text.empty()) history.push_back({"system", system_text, {}});
            std::fprintf(stderr, "[muse] history cleared\n");
            continue;
        }
        history.push_back({"user", line, {}});
        std::vector<int32_t> prompt_tokens;
        std::vector<ChatMessage> used;
        if (!build_chat_tokens(eng.tokenizer, history, reasoning_effort, eng.m.context, max_new,
                               prompt_tokens, &used, err)) {
            std::fprintf(stderr, "[muse] %s\n", err.c_str());
            history.pop_back();
            continue;
        }
        std::vector<int32_t> out;
        GenStats st;
        ChatStreamParser parser;
        const bool ansi = isatty(fileno(stdout)) != 0;
        bool reasoning_open = false;
        bool reasoning_printed = false;
        auto begin_reasoning = [&] {
            if (reasoning_open) return;
            if (ansi) std::fputs("\x1b[2m", stdout);
            std::fputs("[thinking]\n", stdout);
            reasoning_open = true;
            reasoning_printed = true;
        };
        auto emit_reasoning = [&](const std::string& r) {
            if (!show_reasoning || r.empty()) return;
            begin_reasoning();
            std::fwrite(r.data(), 1, r.size(), stdout);
            std::fflush(stdout);
        };
        auto end_reasoning = [&] {
            if (!reasoning_open) return;
            if (ansi) std::fputs("\x1b[0m", stdout);
            std::fputs("\n[/thinking]\n\n", stdout);
            reasoning_open = false;
            std::fflush(stdout);
        };
        auto emit_content = [&](const std::string& c) {
            if (c.empty()) return;
            end_reasoning();
            std::fwrite(c.data(), 1, c.size(), stdout);
            std::fflush(stdout);
        };
        auto on_token = [&](int32_t id) {
            ChatDelta d;
            parser.feed(eng.tokenizer, id, d);
            if (!d.reasoning.empty()) emit_reasoning(d.reasoning);
            if (!d.content.empty()) emit_content(d.content);
        };
        if (!eng.generate(prompt_tokens, max_new, spec, opt, false, out, st, err, nullptr, &stop_ids, on_token)) {
            end_reasoning();
            std::fprintf(stderr, "[muse] generate failed: %s\n", err.c_str());
            history.pop_back();
            continue;
        }
        ChatDelta tail;
        parser.finish(tail);
        if (!tail.reasoning.empty()) emit_reasoning(tail.reasoning);
        if (!tail.content.empty()) emit_content(tail.content);
        std::string content = parser.content();
        std::string reasoning = parser.reasoning();
        if (content.empty() && !reasoning.empty()) {
            content = reasoning;
            reasoning.clear();
            if (!show_reasoning || !reasoning_printed) emit_content(content);
        }
        end_reasoning();
        std::fputc('\n', stdout);
        std::fflush(stdout);
        print_stats(st);
        history = std::move(used);
        history.push_back({"assistant", content, reasoning});
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string model_path;
    bool model_set = false;
    std::string prompt_text, prompt_file, tokens_arg, score_file;
    std::vector<std::string> image_paths;
    int image_max_tokens = 0;
    int64_t ctx = 262144;
    int spec = 15;
    int max_new = 0;
    int prompt_chunk = 896;
    bool stop_eos = true;
    bool print_text = true;
    bool print_ids = false;
    bool bench = false;
    bool serve = false;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "muse-glimmer-1.5-30b";
    std::string reasoning_effort = "xhigh";
    bool show_reasoning = true;
    std::string system_text;
    SampleOptions opt;
    opt.greedy = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing argument for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") {
            if (model_set) { std::fprintf(stderr, "model file specified more than once\n"); return 2; }
            model_path = need("--model");
            model_set = true;
        }
        else if (a == "--ctx") ctx = std::stoll(need("--ctx"));
        else if (a == "--spec" || a == "--spec-n") spec = std::stoi(need("--spec"));
        else if (a == "--max-tokens" || a == "-n") max_new = std::stoi(need("--max-tokens"));
        else if (a == "--prompt" || a == "-p") prompt_text = need("--prompt");
        else if (a == "--prompt-file") prompt_file = need("--prompt-file");
        else if (a == "--tokens") tokens_arg = need("--tokens");
        else if (a == "--image") image_paths.push_back(need("--image"));
        else if (a == "--image-max-tokens") image_max_tokens = std::stoi(need("--image-max-tokens"));
        else if (a == "--score-file") score_file = need("--score-file");
        else if (a == "--prompt-chunk") prompt_chunk = std::stoi(need("--prompt-chunk"));
        else if (a == "--temp") { opt.temperature = std::stof(need("--temp")); opt.greedy = opt.temperature <= 0.f; }
        else if (a == "--top-p") opt.top_p = std::stof(need("--top-p"));
        else if (a == "--top-k") opt.top_k = std::stof(need("--top-k"));
        else if (a == "--seed") opt.seed = std::stoull(need("--seed"));
        else if (a == "--no-stop-eos") stop_eos = false;
        else if (a == "--no-print") print_text = false;
        else if (a == "--print-ids") print_ids = true;
        else if (a == "--bench") { bench = true; print_text = false; }
        else if (a == "--serve") serve = true;
        else if (a == "--host") host = need("--host");
        else if (a == "--port") port = std::stoi(need("--port"));
        else if (a == "--served-model-name" || a == "--model-name") model_id = need("--served-model-name");
        else if (a == "--reasoning-effort") reasoning_effort = need("--reasoning-effort");
        else if (a == "--hide-reasoning") show_reasoning = false;
        else if (a == "--system") system_text = need("--system");
        else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        } else {
            if (model_set) { std::fprintf(stderr, "unexpected argument %s\n", a.c_str()); return 2; }
            model_path = a;
            model_set = true;
        }
    }

    if (!model_set || model_path.empty()) {
        std::fprintf(stderr, "error: model file is required\n\n");
        print_usage(argv[0]);
        return 2;
    }
    if (port <= 0 || port > 65535) { std::fprintf(stderr, "invalid --port %d\n", port); return 2; }

    if (!prompt_file.empty()) {
        bool ok = false;
        prompt_text = slurp(prompt_file, ok);
        if (!ok) { std::fprintf(stderr, "cannot read %s\n", prompt_file.c_str()); return 1; }
    }

    Engine eng;
    std::string err;
    if (!eng.init(model_path, ctx, spec, prompt_chunk, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }

    const bool one_shot = !prompt_text.empty() || !prompt_file.empty() || !tokens_arg.empty() || !score_file.empty();
    if (serve && one_shot) {
        std::fprintf(stderr, "error: --serve cannot be combined with --prompt/--prompt-file/--tokens/--score-file\n");
        return 2;
    }
    if (serve) {
        ServerOptions so;
        so.host = host;
        so.port = port;
        so.model_id = model_id;
        so.spec_drafts = spec;
        so.max_new_default = max_new;
        if (!run_server(eng, so, err)) {
            std::fprintf(stderr, "server failed: %s\n", err.c_str());
            return 1;
        }
        (void) reasoning_effort;
        return 0;
    }

    if (!one_shot) {
        if (!image_paths.empty()) {
            std::fprintf(stderr, "error: --image requires one-shot use (--prompt/--tokens/--prompt-file)\n");
            return 2;
        }
        return run_chat_mode(eng, max_new, spec, opt, reasoning_effort, system_text, show_reasoning, err);
    }

    std::vector<int32_t> prompt;
    if (!tokens_arg.empty()) {
        std::stringstream ss(tokens_arg);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) prompt.push_back(std::stoi(item));
    } else {
        if (prompt_text.empty()) prompt_text = "Hello";
        if (!eng.tokenizer.encode(prompt_text, true, {}, {}, prompt, err)) {
            std::fprintf(stderr, "tokenize failed: %s\n", err.c_str());
            return 1;
        }
    }
    std::vector<ImageEmbedding> image_embeds;
    if (!image_paths.empty()) {
        auto one = [&](const char* s, int32_t& id) -> bool {
            std::vector<int32_t> t;
            if (!eng.tokenizer.encode(s, true, {}, {}, t, err) || t.size() != 1) {
                err = std::string("tokenizer: cannot encode ") + s;
                return false;
            }
            id = t[0];
            return true;
        };
        int32_t tok_start = -1, tok_end = -1;
        if (!one("<|image_start|>", tok_start) || !one("<|image_end|>", tok_end)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::vector<std::vector<float>> rows(image_paths.size());
        std::vector<int> nrows(image_paths.size());
        for (size_t i = 0; i < image_paths.size(); ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!eng.encode_image(image_paths[i], image_max_tokens, rows[i], nrows[i], err)) {
                std::fprintf(stderr, "image %s failed: %s\n", image_paths[i].c_str(), err.c_str());
                return 1;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[muse] image %s: %d cells (CPU mmproj, %d threads) in %.0f ms\n",
                         image_paths[i].c_str(), nrows[i], (int) std::max(1u, std::thread::hardware_concurrency()), ms);
        }
        const int32_t pad = eng.m.cfg.image_token;
        auto make_run = [&](std::vector<int32_t>& out, size_t j) {
            out.push_back(tok_start);
            ImageEmbedding emb;
            emb.start = (int64_t) out.size();
            emb.n_rows = nrows[j];
            emb.rows = std::move(rows[j]);
            out.insert(out.end(), (size_t) nrows[j], pad);
            out.push_back(tok_end);
            image_embeds.push_back(std::move(emb));
        };
        std::vector<int32_t> expanded;
        size_t found = 0;
        for (int32_t t : prompt) {
            if (t == pad) {
                if (found < image_paths.size()) make_run(expanded, found);
                ++found;
            } else {
                expanded.push_back(t);
            }
        }
        if (found == 0) {
            std::vector<int32_t> prefixed;
            for (size_t j = 0; j < image_paths.size(); ++j) make_run(prefixed, j);
            prefixed.insert(prefixed.end(), expanded.begin(), expanded.end());
            expanded.swap(prefixed);
        } else if (found != image_paths.size()) {
            std::fprintf(stderr, "prompt has %zu <|patch|> placeholder(s) but %zu --image file(s)\n", found, image_paths.size());
            return 1;
        }
        prompt.swap(expanded);
    }
    if (!score_file.empty()) {
        bool ok = false;
        const std::string text = slurp(score_file, ok);
        if (!ok) { std::fprintf(stderr, "cannot read %s\n", score_file.c_str()); return 1; }
        std::vector<int32_t> stoks;
        if (!eng.tokenizer.encode(text, true, {}, {}, stoks, err)) {
            std::fprintf(stderr, "tokenize failed: %s\n", err.c_str());
            return 1;
        }
        double nll = 0.0;
        int64_t scored = 0;
        if (!eng.score_tokens(stoks.data(), (int64_t) stoks.size(), nll, scored, err)) {
            std::fprintf(stderr, "score failed: %s\n", err.c_str());
            return 1;
        }
        const double avg = scored ? nll / (double) scored : 0.0;
        std::printf("score: tokens=%zu scored=%lld nll=%.6f ppl=%.4f\n", stoks.size(), (long long) scored, avg, std::exp(avg));
        return 0;
    }
    if (print_ids) { for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "prompt ids: ", prompt[i]); std::fputc('\n', stderr); }
    std::vector<int32_t> out;
    GenStats st;
    if (!eng.generate(prompt, max_new, spec, opt, stop_eos, out, st, err,
                      image_embeds.empty() ? nullptr : &image_embeds)) {
        std::fprintf(stderr, "generate failed: %s\n", err.c_str());
        return 1;
    }
    if (print_text) {
        for (size_t i = 0; i < out.size(); ++i) {
            const std::string& s = eng.tokenizer.token_bytes(out[i]);
            if (!s.empty()) std::fwrite(s.data(), 1, s.size(), stdout);
        }
        std::fflush(stdout);
        std::fputc('\n', stdout);
    }
    if (print_ids) {
        for (size_t i = 0; i < out.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "ids: ", out[i]);
        std::fputc('\n', stderr);
    }
    print_stats(st);
    (void) bench;
    return 0;
}
