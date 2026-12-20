#include "chat.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace muse {

namespace {

std::string trim_ascii(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string escape_content(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "<|") == 0) { o += "< |"; i += 2; }
        else if (s.compare(i, 7, "<image>") == 0) { o += "< image>"; i += 7; }
        else if (s.compare(i, 7, "<video>") == 0) { o += "< video>"; i += 7; }
        else o += s[i++];
    }
    return o;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) {
        s.replace(p, from.size(), to);
        p += to.size();
    }
    return s;
}

std::string escape_header(const std::string& s) {
    std::string o = escape_content(s);
    std::replace(o.begin(), o.end(), '\r', ' ');
    std::replace(o.begin(), o.end(), '\n', ' ');
    return o;
}

std::string current_date() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%d", &tm);
    return b;
}

int reasoning_strength(const std::string& effort) {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    return 512;
}

std::string render_content(const ChatMessage& m) {
    return escape_content(m.content);
}

}  // namespace

std::string render_chat_prompt(const std::vector<ChatMessage>& messages, const std::string& reasoning_effort) {
    std::string out = "<|begin_of_text|>";
    size_t first = 0;
    std::string instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
        instructions = escape_content(messages[0].content);
        instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
        instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
        instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        first = 1;
    }

    std::vector<std::string> sys;
    sys.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys.push_back("Knowledge cutoff: 2026-02-28.");
    sys.push_back("Current date: " + current_date() + ".");
    if (!instructions.empty()) sys.push_back(instructions);
    std::string lower = instructions;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    if (lower.find("reasoning strength:") == std::string::npos)
        sys.push_back("Reasoning strength: " + std::to_string(reasoning_strength(reasoning_effort)) + ".");
    sys.push_back("Use the appropriate recipient for each message:\n\n"
                  "- \"self\": private reasoning and tool planning.\n"
                  "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                  "including messages sent to the user before or between tool calls.\n"
                  "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
                  "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                  "# Valid recipients: \"self\", \"commentary\", \"user\".");

    std::string system_text;
    for (size_t i = 0; i < sys.size(); ++i) {
        if (i) system_text += "\n\n";
        system_text += sys[i];
    }
    out += "<|start|>system<|message|>";
    out += system_text;
    out += "<|eot|>";

    const std::vector<ChatMessage>& rest = messages;
    for (size_t mi = first; mi < rest.size(); ++mi) {
        const ChatMessage& m = rest[mi];
        const bool same_next = (mi + 1 < rest.size() && rest[mi + 1].role == m.role);
        const char* end_token = same_next ? "<|eom|>" : "<|eot|>";
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>" + m.role + "<|message|>" + render_content(m) + "<|eot|>";
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>" + render_content(m) + "<|eot|>";
        } else if (m.role == "tool") {
            std::string name = escape_header(m.content.empty() ? "tool" : "tool");
            out += "<|start|>tool " + name + "<|message|><tool_output name=\"" + name + "\">\n" +
                   render_content(m) + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + escape_content(m.reasoning) + "<|eom|>";
            }
            std::string body = render_content(m);
            if (!body.empty() || m.reasoning.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + end_token;
            }
        }
    }
    out += "<|start|>assistant";
    return out;
}

bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err) {
    if (context <= 1) { err = "context must be greater than 1"; return false; }
    // max_new <= 0 means uncapped output: reserve only one token for generation.
    const int64_t reserve = max_new > 0 ? std::min<int64_t>(max_new, context - 1) : 1;
    std::vector<ChatMessage> msgs = messages;
    while (true) {
        const std::string text = render_chat_prompt(msgs, reasoning_effort);
        tokens.clear();
        if (!tok.encode(text, true, {}, {}, tokens, err)) return false;
        if ((int64_t) tokens.size() + reserve <= context && (int64_t) tokens.size() + 1 <= context) {
            if (used) *used = msgs;
            return true;
        }
        // Drop the oldest non-system message (and a following assistant reply) to make room.
        size_t drop = (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) ? 1 : 0;
        if (drop >= msgs.size()) { err = "prompt does not fit in context"; return false; }
        msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        if (drop < msgs.size() && msgs[drop].role == "assistant")
            msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        if (msgs.empty()) { err = "prompt does not fit in context"; return false; }
    }
}

std::string decode_tokens(const basalt::program::Tokenizer& tok, const std::vector<int32_t>& ids,
                          bool include_special) {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (!include_special && tok.is_special(id)) continue;
        const std::string& b = tok.token_bytes(id);
        if (!b.empty()) out += b;
    }
    return out;
}


namespace {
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
}  // namespace

void ChatStreamParser::emit(bool is_reasoning, const std::string& bytes, ChatDelta& out) {
    if (bytes.empty()) return;
    if (is_reasoning) {
        reasoning_ += bytes;
        out.reasoning += bytes;
    } else {
        content_ += bytes;
        out.content += bytes;
    }
}

void ChatStreamParser::flush_pending(bool is_reasoning, bool all, ChatDelta& out) {
    std::string& pending = is_reasoning ? pending_reasoning_ : pending_content_;
    if (pending.empty()) return;
    size_t n = all ? pending.size() : utf8_ready_prefix(pending);
    if (n == 0) return;
    emit(is_reasoning, pending.substr(0, n), out);
    pending.erase(0, n);
}

void ChatStreamParser::feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    if (done_) return;
    const std::string& b = tok.token_bytes(id);

    if (b == "<|message|>") {
        std::string head = header_;
        size_t eq = head.find("to=");
        recipient_ = "user";
        if (eq != std::string::npos) {
            recipient_ = head.substr(eq + 3);
            size_t sp = recipient_.find_first_of(" \t\r\n");
            if (sp != std::string::npos) recipient_.resize(sp);
        }
        header_.clear();
        state_ = State::Body;
        saw_message_ = true;
        return;
    }
    if (b == "<|eom|>") {
        state_ = State::Header;
        header_.clear();
        recipient_.clear();
        return;
    }
    if (b == "<|eot|>" || b == "<|end_of_text|>") {
        state_ = State::Header;
        header_.clear();
        recipient_.clear();
        done_ = true;
        return;
    }
    if (b == "<|start|>") {
        state_ = State::Header;
        header_.clear();
        recipient_.clear();
        return;
    }
    if (state_ == State::Header) {
        if (!tok.is_special(id)) header_ += b;
        return;
    }
    if (tok.is_special(id)) return;
    const bool is_reasoning = recipient_ != "user";
    if (is_reasoning) pending_reasoning_ += b;
    else pending_content_ += b;
    flush_pending(is_reasoning, false, out);
}

void ChatStreamParser::finish(ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    if (!saw_message_ && !header_.empty()) {
        pending_content_ += header_;
        header_.clear();
    }
    flush_pending(false, true, out);
    flush_pending(true, true, out);
    done_ = true;
}

void parse_assistant_text(const std::string& raw, std::string& content, std::string& reasoning) {
    content.clear();
    reasoning.clear();
    std::string s = raw;
    if (s.rfind(" to=", 0) == 0) s = "<|start|>assistant" + s;

    const std::string start = "<|start|>assistant";
    const std::string msg_mark = "<|message|>";
    const std::string eom = "<|eom|>";
    const std::string eot = "<|eot|>";
    const std::string end_text = "<|end_of_text|>";
    const std::string start_mark = "<|start|>";
    size_t pos = 0;
    bool saw_protocol = false;
    while (pos < s.size()) {
        size_t at = s.find(start, pos);
        if (at == std::string::npos) break;
        size_t msg = s.find(msg_mark, at + start.size());
        if (msg == std::string::npos) break;
        std::string head = trim_ascii(s.substr(at + start.size(), msg - (at + start.size())));
        std::string recipient = "user";
        size_t eq = head.find("to=");
        if (eq != std::string::npos) {
            recipient = trim_ascii(head.substr(eq + 3));
            size_t sp = recipient.find_first_of(" \t\r\n");
            if (sp != std::string::npos) recipient.resize(sp);
        }
        const size_t body_start = msg + msg_mark.size();
        size_t term = std::string::npos;
        const std::string* term_s = nullptr;
        for (const std::string* t : {&eom, &eot, &end_text, &start_mark}) {
            size_t p = s.find(*t, body_start);
            if (p != std::string::npos && (term == std::string::npos || p < term)) {
                term = p;
                term_s = t;
            }
        }
        std::string body = s.substr(body_start, term == std::string::npos ? std::string::npos : term - body_start);
        saw_protocol = true;
        if (recipient == "self" || recipient == "commentary") {
            if (!reasoning.empty() && !body.empty()) reasoning += "\n";
            reasoning += body;
        } else {
            if (!content.empty() && !body.empty()) content += "\n";
            content += body;
        }
        if (term == std::string::npos || !term_s) break;
        if (*term_s == eot || *term_s == end_text) break;
        pos = (term_s == &start_mark) ? term : term + term_s->size();
    }

    if (!saw_protocol) {
        std::string plain = raw;
        for (const char* sp : {"<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<|end_of_text|>"}) {
            size_t p;
            while ((p = plain.find(sp)) != std::string::npos) plain.erase(p, std::strlen(sp));
        }
        plain = trim_ascii(plain);
        if (!plain.empty()) content = plain;
    } else if (content.empty() && !reasoning.empty()) {
        content = reasoning;
        reasoning.clear();
    }
    content = trim_ascii(content);
    reasoning = trim_ascii(reasoning);
}

bool special_token_id(basalt::program::Tokenizer& tok, const char* literal, int32_t& id, std::string& err) {
    std::vector<int32_t> t;
    if (!tok.encode(literal, true, {}, {}, t, err) || t.size() != 1) {
        err = std::string("tokenizer: cannot resolve special token ") + literal;
        return false;
    }
    id = t[0];
    return true;
}

}  // namespace muse
