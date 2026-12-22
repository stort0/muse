#include "server.hpp"

#include "chat.hpp"

#include "glaze/glaze.hpp"
#include "glaze/net/http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

struct MuseApiModelKv {
    std::vector<std::string> supported = {"fp16", "fp8", "int8", "nvfp4"};
    std::string default_format = "fp16";
    std::vector<std::string> experimental;
};

template <>
struct glz::meta<MuseApiModelKv> {
    static constexpr auto value = glz::object(
        "supported", &MuseApiModelKv::supported,
        "default", &MuseApiModelKv::default_format,
        "experimental", &MuseApiModelKv::experimental);
};

namespace muse {

namespace {

using Json = glz::generic;

struct ApiModelStatus {
    std::string value = "loaded";
};

struct ApiModelMeta {
    long long n_ctx = 0;
};

struct ApiModelArchitecture {
    std::vector<std::string> input_modalities;
    std::vector<std::string> output_modalities = {"text"};
};

struct ApiModelReasoning {
    std::vector<std::string> supported_efforts = {"xhigh", "high", "medium", "low", "none"};
    std::string default_effort = "xhigh";
};

struct ApiModelBasalt {
    int gpus = 1;
    std::vector<int> gpu_ids = {0};
};

struct ApiModel {
    std::string id;
    std::string object = "model";
    long long created = 0;
    std::string owned_by = "basalt";
    std::string source = "preset";
    ApiModelStatus status;
    bool asleep = false;
    ApiModelMeta meta;
    ApiModelArchitecture architecture = {{"text"}, {"text"}};
    ApiModelReasoning reasoning;
    MuseApiModelKv kv;
    ApiModelBasalt basalt;
    long long context_length = 0;
};

struct ApiModelList {
    std::string object = "list";
    std::vector<ApiModel> data;
    std::vector<ApiModel> models;
};

struct ApiErrorBody {
    std::string message;
    std::string type = "invalid_request_error";
    std::optional<std::string> param;
    std::optional<std::string> code;
};

struct ApiErrorResponse {
    ApiErrorBody error;
};

struct ApiOutMessage {
    std::string role = "assistant";
    std::string content;
    std::optional<std::string> reasoning_content;
};

struct ApiChatChoice {
    int index = 0;
    ApiOutMessage message;
    std::string finish_reason;
};

struct ApiUsage {
    long long prompt_tokens = 0;
    long long completion_tokens = 0;
    long long total_tokens = 0;
};

struct ApiChatResponse {
    std::string id;
    std::string object = "chat.completion";
    long long created = 0;
    std::string model;
    std::vector<ApiChatChoice> choices;
    ApiUsage usage;
};

struct ApiDelta {
    std::optional<std::string> role;
    std::optional<std::string> content;
    std::optional<std::string> reasoning_content;
};

struct ApiStreamChoice {
    int index = 0;
    ApiDelta delta;
    std::optional<std::string> finish_reason;
};

struct ApiChatChunk {
    std::string id;
    std::string object = "chat.completion.chunk";
    long long created = 0;
    std::string model;
    std::vector<ApiStreamChoice> choices;
};

struct ApiCompletionChoice {
    std::string text;
    int index = 0;
    std::optional<double> logprobs;
    std::string finish_reason;
};

struct ApiCompletionResponse {
    std::string id;
    std::string object = "text_completion";
    long long created = 0;
    std::string model;
    std::vector<ApiCompletionChoice> choices;
    ApiUsage usage;
};

struct ApiCompletionChunkChoice {
    std::string text;
    int index = 0;
    std::optional<double> logprobs;
    std::optional<std::string> finish_reason;
};

struct ApiCompletionChunk {
    std::string id;
    std::string object = "text_completion";
    long long created = 0;
    std::string model;
    std::vector<ApiCompletionChunkChoice> choices;
};

struct ServerState {
    Engine* eng = nullptr;
    ServerOptions opts;
    long long created = 0;
    std::vector<int32_t> stop_ids;
    std::mutex engine_mu;
    std::mutex active_mu;
    std::condition_variable active_cv;
    int active = 0;
};

struct ActiveDone {
    std::shared_ptr<ServerState> s;
    ~ActiveDone() {
        std::lock_guard<std::mutex> lk(s->active_mu);
        if (--s->active == 0) s->active_cv.notify_all();
    }
};

std::atomic<uint64_t> g_counter{0};

std::string make_id(const char* prefix) {
    uint64_t n = ++g_counter;
    auto now = std::chrono::system_clock::now().time_since_epoch();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    char b[96];
    std::snprintf(b, sizeof b, "%s-%lld-%llu", prefix, (long long) ms, (unsigned long long) n);
    return b;
}

long long unix_now() {
    return (long long) std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

template <class T>
std::string write_json(const T& value) {
    std::string out;
    auto ec = glz::write<glz::opts{.skip_null_members = false}>(value, out);
    if (ec) return "{}";
    return out;
}

ApiModel model_obj(const ServerOptions& opts, long long created, long long context) {
    ApiModel m;
    m.id = opts.model_id;
    m.created = created;
    m.meta.n_ctx = context;
    m.context_length = context;
    return m;
}

ApiErrorResponse error_obj(const std::string& msg, const std::string& type = "invalid_request_error") {
    ApiErrorResponse r;
    r.error.message = msg;
    r.error.type = type;
    return r;
}

const Json* field(const Json& obj, std::string_view key) {
    if (!obj.is_object()) return nullptr;
    const auto& m = obj.get_object();
    auto it = m.find(std::string(key));
    return it == m.end() ? nullptr : &it->second;
}

bool get_string(const Json* v, std::string& out) {
    if (!v || !v->is_string()) return false;
    out = v->get_string();
    return true;
}

bool get_number(const Json* v, double& out) {
    if (!v || !v->is_number()) return false;
    out = v->get_number();
    return true;
}

bool get_bool(const Json* v, bool& out) {
    if (!v || !v->is_boolean()) return false;
    out = v->get_boolean();
    return true;
}

bool read_json_body(const std::string& body, Json& root, std::string& err) {
    auto ec = glz::read_json(root, body);
    if (ec) {
        err = glz::format_error(ec, body);
        return false;
    }
    if (!root.is_object()) { err = "request body must be a JSON object"; return false; }
    return true;
}

bool extract_message_content(const Json* c, std::string& out, std::string& err) {
    out.clear();
    if (!c || c->is_null()) return true;
    if (c->is_string()) { out = c->get_string(); return true; }
    if (c->is_array()) {
        for (const Json& part : c->get_array()) {
            if (!part.is_object()) { err = "message content part must be an object"; return false; }
            std::string t = "text";
            get_string(field(part, "type"), t);
            if (t == "text" || t == "input_text" || t == "output_text") {
                std::string tx;
                if (get_string(field(part, "text"), tx)) out += tx;
            } else if (t == "image_url" || t == "input_image") {
                err = "image content parts are not supported by the server endpoint";
                return false;
            }
        }
        return true;
    }
    err = "message content must be a string or array";
    return false;
}

bool parse_chat_messages(const Json& root, std::vector<ChatMessage>& msgs, std::string& err) {
    const Json* m = field(root, "messages");
    if (!m || !m->is_array() || m->get_array().empty()) {
        err = "messages must be a non-empty array";
        return false;
    }
    msgs.clear();
    for (const Json& jm : m->get_array()) {
        if (!jm.is_object()) { err = "each message must be an object"; return false; }
        std::string role;
        if (!get_string(field(jm, "role"), role)) { err = "message missing role"; return false; }
        ChatMessage cm;
        cm.role = role;
        if (!extract_message_content(field(jm, "content"), cm.content, err)) return false;
        std::string reasoning;
        if (get_string(field(jm, "reasoning_content"), reasoning) || get_string(field(jm, "reasoning"), reasoning))
            cm.reasoning = reasoning;
        msgs.push_back(std::move(cm));
    }
    return true;
}

void parse_sampling(const Json& root, SampleOptions& opt, int& max_new, int default_max_new,
                    std::vector<std::string>& stops, std::string& reasoning_effort, bool& stream) {
    opt = SampleOptions{};
    double v = 0.0;
    float t = get_number(field(root, "temperature"), v) ? (float) v : 0.0f;
    opt.temperature = t;
    opt.greedy = t <= 0.0f;
    if (get_number(field(root, "top_p"), v)) opt.top_p = (float) v;
    if (get_number(field(root, "top_k"), v)) opt.top_k = (float) v;
    if (get_number(field(root, "seed"), v)) opt.seed = (uint64_t) v;

    max_new = default_max_new;
    if (get_number(field(root, "max_tokens"), v) || get_number(field(root, "max_completion_tokens"), v)) {
        if (v <= 0.0) max_new = 0;
        else max_new = (int) std::min<double>(v, 2147483647.0);
    }
    if (max_new < 0) max_new = 0;

    stops.clear();
    if (const Json* st = field(root, "stop")) {
        std::string one;
        if (get_string(st, one) && !one.empty()) stops.push_back(one);
        else if (st->is_array())
            for (const Json& x : st->get_array()) {
                std::string s;
                if (get_string(&x, s) && !s.empty()) stops.push_back(s);
            }
    }
    reasoning_effort = "xhigh";
    std::string re;
    if (get_string(field(root, "reasoning_effort"), re)) reasoning_effort = re;
    bool sb = false;
    stream = get_bool(field(root, "stream"), sb) && sb;
}

std::string trim_stops(std::string s, const std::vector<std::string>& stops, bool& hit) {
    hit = false;
    size_t cut = std::string::npos;
    for (const std::string& st : stops) {
        if (st.empty()) continue;
        size_t p = s.find(st);
        if (p != std::string::npos && (cut == std::string::npos || p < cut)) { cut = p; hit = true; }
    }
    if (cut != std::string::npos) s.resize(cut);
    return s;
}

bool is_stop_id(const std::vector<int32_t>& stop_ids, int32_t id) {
    return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
}

size_t utf8_ready_prefix(const std::string& s) {
    if (s.empty()) return 0;
    const size_t n = s.size();
    for (size_t i = 1; i <= 4 && i <= n; ++i) {
        const unsigned char c = (unsigned char) s[n - i];
        if ((c & 0xC0) != 0x80) {
            size_t need = 1;
            if ((c & 0x80) == 0) need = 1;
            else if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else return n;
            return i >= need ? n : n - i;
        }
    }
    return n;
}

size_t max_stop_len(const std::vector<std::string>& stops) {
    size_t m = 0;
    for (const std::string& s : stops) m = std::max(m, s.size());
    return m;
}

// Holds back a stop-string-sized suffix while streaming and reports the prefix safe to send.
std::string stream_stop_prefix(std::string& hold, const std::vector<std::string>& stops,
                               size_t keep_tail, bool final, bool& hit) {
    hit = false;
    if (!final) {
        for (const std::string& st : stops) {
            if (st.empty()) continue;
            size_t p = hold.find(st);
            if (p != std::string::npos) {
                std::string emit = hold.substr(0, p);
                hold.clear();
                hit = true;
                return emit;
            }
        }
        if (hold.size() <= keep_tail) return {};
        size_t n = hold.size() - keep_tail;
        while (n > 0 && ((unsigned char) hold[n] & 0xC0) == 0x80) --n;
        if (n == 0) return {};
        std::string emit = hold.substr(0, n);
        hold.erase(0, n);
        return emit;
    }
    if (!stops.empty()) {
        for (const std::string& st : stops) {
            if (st.empty()) continue;
            size_t p = hold.find(st);
            if (p != std::string::npos) {
                std::string emit = hold.substr(0, p);
                hold.clear();
                hit = true;
                return emit;
            }
        }
    }
    std::string emit = std::move(hold);
    hold.clear();
    return emit;
}

void send_stream_json(glz::streaming_response& res, int code, const std::string& body) {
    res.start_stream(code, {{"Content-Type", "application/json"}});
    res.send(body);
    res.close();
}

void send_stream_error(glz::streaming_response& res, int code, const std::string& msg) {
    send_stream_json(res, code, write_json(error_obj(msg)));
}

struct ChatSetup {
    std::vector<ChatMessage> msgs;
    SampleOptions sopt;
    int max_new = 0;
    std::vector<std::string> stops;
    std::string effort;
    bool stream = false;
    std::vector<int32_t> prompt;
};

bool prepare_chat(ServerState& st, const glz::request& req, const Json& root, ChatSetup& setup, std::string& err) {
    if (!parse_chat_messages(root, setup.msgs, err)) return false;
    parse_sampling(root, setup.sopt, setup.max_new, st.opts.max_new_default, setup.stops, setup.effort, setup.stream);
    if (!build_chat_tokens(st.eng->tokenizer, setup.msgs, setup.effort, st.eng->m.context, setup.max_new,
                           setup.prompt, nullptr, err)) return false;
    const int64_t room = st.eng->m.context - (int64_t) setup.prompt.size();
    if (room < 1) { err = "prompt leaves no room for generation"; return false; }
    setup.max_new = setup.max_new > 0 ? (int) std::min<int64_t>(setup.max_new, room) : (int) room;
    (void) req;
    return true;
}

struct ChatResult {
    std::string content;
    std::string reasoning;
    std::string finish_reason;
    long long prompt_tokens = 0;
    long long completion_tokens = 0;
};

void handle_chat_completions(ServerState& st, const glz::request& req, glz::streaming_response& res) {
    Json root;
    std::string err;
    if (!read_json_body(req.body, root, err)) { send_stream_error(res, 400, err); return; }
    ChatSetup setup;
    if (!prepare_chat(st, req, root, setup, err)) { send_stream_error(res, 400, err); return; }

    if (!setup.stream) {
        ChatResult out;
        {
            std::lock_guard<std::mutex> lock(st.engine_mu);
            std::vector<int32_t> tokens;
            GenStats stats;
            if (!st.eng->generate(setup.prompt, setup.max_new, st.opts.spec_drafts, setup.sopt, false, tokens,
                                  stats, err, nullptr, &st.stop_ids)) {
                send_stream_error(res, 400, err);
                return;
            }
            const std::string raw = decode_tokens(st.eng->tokenizer, tokens, true);
            parse_assistant_text(raw, out.content, out.reasoning);
            bool stop_hit = false;
            out.content = trim_stops(out.content, setup.stops, stop_hit);
            if (stop_hit || (!tokens.empty() && is_stop_id(st.stop_ids, tokens.back()))) out.finish_reason = "stop";
            else if ((int64_t) tokens.size() >= setup.max_new) out.finish_reason = "length";
            else out.finish_reason = "stop";
            out.prompt_tokens = (long long) setup.prompt.size();
            out.completion_tokens = (long long) tokens.size();
        }
        const std::string id = make_id("chatcmpl");
        ApiChatResponse r;
        r.id = id;
        r.created = unix_now();
        r.model = st.opts.model_id;
        ApiChatChoice c;
        c.message.role = "assistant";
        c.message.content = out.content;
        if (!out.reasoning.empty()) c.message.reasoning_content = out.reasoning;
        c.finish_reason = out.finish_reason;
        r.choices.push_back(std::move(c));
        r.usage = {out.prompt_tokens, out.completion_tokens, out.prompt_tokens + out.completion_tokens};
        send_stream_json(res, 200, write_json(r));
        return;
    }

    res.as_event_stream();
    auto stream = res.stream;
    const std::string id = make_id("chatcmpl");
    const long long created = unix_now();
    const std::string model = st.opts.model_id;
    auto send_chunk = [stream](const ApiChatChunk& ch) {
        if (stream) stream->send_event("", write_json(ch));
    };
    {
        ApiChatChunk ch;
        ch.id = id;
        ch.created = created;
        ch.model = model;
        ApiStreamChoice sc;
        sc.delta.role = "assistant";
        ch.choices.push_back(std::move(sc));
        send_chunk(ch);
    }

    auto st_ptr = std::shared_ptr<ServerState>(&st, [](ServerState*) {});
    {
        std::lock_guard<std::mutex> lk(st.active_mu);
        ++st.active;
    }
    std::thread([st_ptr, stream, setup = std::move(setup), id, created, model]() {
        ServerState& state = *st_ptr;
        ActiveDone active_done{st_ptr};
        auto send_delta = [&](ApiDelta delta) {
            if (!stream) return;
            ApiChatChunk ch;
            ch.id = id;
            ch.created = created;
            ch.model = model;
            ApiStreamChoice sc;
            sc.delta = std::move(delta);
            ch.choices.push_back(std::move(sc));
            stream->send_event("", write_json(ch));
        };
        auto send_final = [&](const std::string& finish) {
            if (!stream) return;
            ApiChatChunk ch;
            ch.id = id;
            ch.created = created;
            ch.model = model;
            ApiStreamChoice sc;
            sc.finish_reason = finish;
            ch.choices.push_back(std::move(sc));
            stream->send_event("", write_json(ch));
            stream->send_event("", "[DONE]");
            stream->close();
        };

        const size_t keep_tail = setup.stops.empty() ? 0 : max_stop_len(setup.stops) - 1;
        std::string hold;
        bool stop_hit = false;
        ChatStreamParser parser;
        auto emit_content = [&](const std::string& text, bool final) {
            if (text.empty() || stop_hit) return;
            if (setup.stops.empty()) {
                ApiDelta d;
                d.content = text;
                send_delta(std::move(d));
                return;
            }
            hold += text;
            bool hit = false;
            std::string prefix = stream_stop_prefix(hold, setup.stops, keep_tail, final, hit);
            if (hit) stop_hit = true;
            if (!prefix.empty()) {
                ApiDelta d;
                d.content = prefix;
                send_delta(std::move(d));
            }
        };

        std::string err;
        std::vector<int32_t> tokens;
        GenStats stats;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(state.engine_mu);
            auto on_token = [&](int32_t tok) {
                ChatDelta d;
                parser.feed(state.eng->tokenizer, tok, d);
                if (!d.reasoning.empty()) {
                    ApiDelta rd;
                    rd.reasoning_content = d.reasoning;
                    send_delta(std::move(rd));
                }
                if (!d.content.empty()) emit_content(d.content, false);
            };
            ok = state.eng->generate(setup.prompt, setup.max_new, state.opts.spec_drafts, setup.sopt, false, tokens,
                                     stats, err, nullptr, &state.stop_ids, on_token);
        }
        if (!ok) {
            if (stream) {
                stream->send_event("", write_json(error_obj(err, "server_error")));
                stream->close();
            }
            return;
        }
        ChatDelta tail;
        parser.finish(tail);
        if (!tail.reasoning.empty()) {
            ApiDelta rd;
            rd.reasoning_content = tail.reasoning;
            send_delta(std::move(rd));
        }
        if (!tail.content.empty()) emit_content(tail.content, false);
        emit_content({}, true);
        std::string finish;
        if (stop_hit || (!tokens.empty() && is_stop_id(state.stop_ids, tokens.back()))) finish = "stop";
        else if ((int64_t) tokens.size() >= setup.max_new) finish = "length";
        else finish = "stop";
        send_final(finish);
    }).detach();
}

void handle_completions(ServerState& st, const glz::request& req, glz::streaming_response& res) {
    Json root;
    std::string err;
    if (!read_json_body(req.body, root, err)) { send_stream_error(res, 400, err); return; }
    const Json* p = field(root, "prompt");
    std::string prompt_text;
    if (!p) { send_stream_error(res, 400, "prompt is required"); return; }
    if (!get_string(p, prompt_text)) {
        if (p->is_array() && !p->get_array().empty() && get_string(&p->get_array()[0], prompt_text)) {}
        else { send_stream_error(res, 400, "prompt must be a string"); return; }
    }

    SampleOptions sopt;
    int max_new = st.opts.max_new_default;
    std::vector<std::string> stops;
    std::string effort;
    bool stream = false;
    parse_sampling(root, sopt, max_new, st.opts.max_new_default, stops, effort, stream);

    std::vector<int32_t> prompt;
    {
        Engine& eng = *st.eng;
        if (!eng.tokenizer.encode(prompt_text, true, {}, {}, prompt, err)) { send_stream_error(res, 400, err); return; }
        if (prompt.empty()) { send_stream_error(res, 400, "empty prompt"); return; }
        if ((int64_t) prompt.size() + 1 > eng.m.context) {
            const size_t keep = (size_t) (eng.m.context - 1);
            prompt.erase(prompt.begin(), prompt.end() - (ptrdiff_t) keep);
        }
        const int64_t room = eng.m.context - (int64_t) prompt.size();
        if (room < 1) { send_stream_error(res, 400, "prompt leaves no room for generation"); return; }
        max_new = max_new > 0 ? (int) std::min<int64_t>(max_new, room) : (int) room;
    }
    const std::string id = make_id("cmpl");
    const long long created = unix_now();
    const std::string model = st.opts.model_id;

    if (!stream) {
        std::string content;
        std::string finish;
        long long completion_tokens = 0;
        {
            std::lock_guard<std::mutex> lock(st.engine_mu);
            std::vector<int32_t> tokens;
            GenStats stats;
            if (!st.eng->generate(prompt, max_new, st.opts.spec_drafts, sopt, false, tokens, stats, err, nullptr,
                                  &st.stop_ids)) {
                send_stream_error(res, 400, err);
                return;
            }
            content = decode_tokens(st.eng->tokenizer, tokens, false);
            bool stop_hit = false;
            content = trim_stops(content, stops, stop_hit);
            finish = (stop_hit || (!tokens.empty() && is_stop_id(st.stop_ids, tokens.back()))) ? "stop"
                   : ((int64_t) tokens.size() >= max_new ? "length" : "stop");
            completion_tokens = (long long) tokens.size();
        }
        ApiCompletionResponse r;
        r.id = id;
        r.created = created;
        r.model = model;
        ApiCompletionChoice c;
        c.text = content;
        c.finish_reason = finish;
        r.choices.push_back(std::move(c));
        r.usage = {(long long) prompt.size(), completion_tokens, (long long) prompt.size() + completion_tokens};
        send_stream_json(res, 200, write_json(r));
        return;
    }

    res.as_event_stream();
    auto stream_ptr = res.stream;
    auto send_text_chunk = [stream_ptr, id, created, model](const std::string& text, const std::string& finish) {
        if (!stream_ptr) return;
        ApiCompletionChunk ch;
        ch.id = id;
        ch.created = created;
        ch.model = model;
        ApiCompletionChunkChoice c;
        c.text = text;
        if (!finish.empty()) c.finish_reason = finish;
        ch.choices.push_back(std::move(c));
        stream_ptr->send_event("", write_json(ch));
    };

    auto st_ptr = std::shared_ptr<ServerState>(&st, [](ServerState*) {});
    {
        std::lock_guard<std::mutex> lk(st.active_mu);
        ++st.active;
    }
    std::thread([st_ptr, stream_ptr, prompt, sopt, max_new, stops, id, created, model,
                 send_text_chunk]() {
        ServerState& state = *st_ptr;
        ActiveDone active_done{st_ptr};
        const size_t keep_tail = stops.empty() ? 0 : max_stop_len(stops) - 1;
        std::string hold;
        std::string utf8_pending;
        bool stop_hit = false;
        auto emit_raw = [&](const std::string& bytes, bool final) {
            if (bytes.empty() || stop_hit) return;
            if (stops.empty()) {
                send_text_chunk(bytes, "");
                return;
            }
            hold += bytes;
            bool hit = false;
            std::string prefix = stream_stop_prefix(hold, stops, keep_tail, final, hit);
            if (hit) stop_hit = true;
            if (!prefix.empty()) send_text_chunk(prefix, "");
        };
        auto feed_bytes = [&](const std::string& bytes, bool final) {
            utf8_pending += bytes;
            size_t n = final ? utf8_pending.size() : utf8_ready_prefix(utf8_pending);
            if (n) {
                std::string part = utf8_pending.substr(0, n);
                utf8_pending.erase(0, n);
                emit_raw(part, final);
            }
        };
        std::string err;
        std::vector<int32_t> tokens;
        GenStats stats;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(state.engine_mu);
            auto on_token = [&](int32_t tok) {
                if (state.eng->tokenizer.is_special(tok)) return;
                feed_bytes(state.eng->tokenizer.token_bytes(tok), false);
            };
            ok = state.eng->generate(prompt, max_new, state.opts.spec_drafts, sopt, false, tokens, stats, err,
                                     nullptr, &state.stop_ids, on_token);
        }
        if (!ok) {
            if (stream_ptr) {
                stream_ptr->send_event("", write_json(error_obj(err, "server_error")));
                stream_ptr->close();
            }
            return;
        }
        feed_bytes({}, true);
        emit_raw({}, true);
        std::string finish;
        if (stop_hit || (!tokens.empty() && is_stop_id(state.stop_ids, tokens.back()))) finish = "stop";
        else if ((int64_t) tokens.size() >= max_new) finish = "length";
        else finish = "stop";
        send_text_chunk("", finish);
        if (stream_ptr) {
            stream_ptr->send_event("", "[DONE]");
            stream_ptr->close();
        }
    }).detach();
}

}  // namespace

bool run_server(Engine& eng, const ServerOptions& opts, std::string& err) {
    auto st = std::make_shared<ServerState>();
    st->eng = &eng;
    st->opts = opts;
    st->created = unix_now();
    std::string terr;
    for (const char* lit : {"<|eot|>", "<|end_of_text|>"}) {
        int32_t id = -1;
        if (!special_token_id(eng.tokenizer, lit, id, terr)) { err = terr; return false; }
        st->stop_ids.push_back(id);
    }

    glz::http_server<> server;
    server.max_request_body_size(64u << 20);
    server.enable_cors();

    auto get_models = [st](const glz::request&, glz::response& res) {
        ApiModelList list;
        list.data.push_back(model_obj(st->opts, st->created, st->eng->m.context));
        list.models = list.data;
        res.json(list);
    };
    auto get_model = [st](const glz::request& req, glz::response& res) {
        const std::string id = req.params.at("id");
        if (id == st->opts.model_id) res.json(model_obj(st->opts, st->created, st->eng->m.context));
        else res.status(404).json(error_obj("model not found: " + id));
    };
    auto chat = [st](glz::request& req, glz::streaming_response& res) {
        handle_chat_completions(*st, req, res);
    };
    auto completions = [st](glz::request& req, glz::streaming_response& res) {
        handle_completions(*st, req, res);
    };

    server.get("/health", [](const glz::request&, glz::response& res) {
        res.json(glz::generic{{"status", "ok"}});
    });
    server.get("/v1/models", get_models);
    server.get("/models", get_models);
    server.get("/v1/models/:id", get_model);
    server.get("/models/:id", get_model);
    server.stream_post("/v1/chat/completions", chat);
    server.stream_post("/chat/completions", chat);
    server.stream_post("/v1/completions", completions);
    server.stream_post("/completions", completions);

    server.bind(opts.host, (uint16_t) opts.port);
    server.with_signals();
    server.keep_alive(true);
    server.start(1);
    std::fprintf(stderr, "[muse] OpenAI-compatible server listening on http://%s:%d/v1 (model: %s)\n",
                 opts.host.c_str(), opts.port, opts.model_id.c_str());
    std::fflush(stderr);
    server.wait_for_signal();
    {
        std::unique_lock<std::mutex> lk(st->active_mu);
        st->active_cv.wait(lk, [&] { return st->active == 0; });
    }
    return true;
}

}  // namespace muse
