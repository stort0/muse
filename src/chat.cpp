#include "chat.hpp"

#include "program/grammar/json_value.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <optional>

namespace muse {

namespace {

using JsonValue = basalt::program::grammar::JsonValue;
using JsonReader = basalt::program::grammar::JsonReader;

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

std::string escape_attr(const std::string& s) {
    std::string o = escape_header(s);
    o = replace_all(o, "&", "&amp;");
    o = replace_all(o, "\"", "&quot;");
    o = replace_all(o, "'", "&#39;");
    o = replace_all(o, "<", "&lt;");
    o = replace_all(o, ">", "&gt;");
    return o;
}

std::string unattr(std::string s) {
    s = replace_all(s, "&quot;", "\"");
    s = replace_all(s, "&#39;", "'");
    s = replace_all(s, "&lt;", "<");
    s = replace_all(s, "&gt;", ">");
    s = replace_all(s, "&amp;", "&");
    return s;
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
    if (effort == "low" || effort == "none" || effort == "minimal") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    if (effort == "xhigh") return 512;
    return 512;
}

bool json_parse(const std::string& text, JsonValue& out) {
    std::string err;
    return JsonReader::parse(text, out, err);
}

// Python json.dumps default formatting (ensure_ascii=False, separators (", ", ": ")).
std::string dump_python(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Type::Null: return "null";
        case JsonValue::Type::Bool: return v.b ? "true" : "false";
        case JsonValue::Type::Number: return v.number_text();
        case JsonValue::Type::String: return JsonValue::quote(v.s);
        case JsonValue::Type::Array: {
            std::string o = "[";
            for (size_t i = 0; i < v.items.size(); ++i) o += (i ? ", " : "") + dump_python(v.items[i]);
            return o + "]";
        }
        case JsonValue::Type::Object: {
            std::string o = "{";
            for (size_t i = 0; i < v.members.size(); ++i) {
                o += (i ? ", " : "") + JsonValue::quote(v.members[i].first) + ": " + dump_python(v.members[i].second);
            }
            return o + "}";
        }
    }
    return "null";
}

// ---- Tool definitions rendering, matching Basalt's museglimmer_chat_template.jinja ----

std::string render_fn_line(const std::string& name, const ChatToolDef& fn, bool deferred) {
    const std::string desc = fn.description;
    const bool deferred_render = deferred;
    if (deferred_render) {
        const std::string d = (desc.empty() ? std::string() : desc + " ") + "[deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + escape_content(JsonValue::quote(name)) +
               ", \"description\": " + escape_content(JsonValue::quote(d)) +
               ", \"defer_loading\": true}";
    }
    JsonValue params;
    bool has_params = false;
    if (!fn.parameters_json.empty()) has_params = json_parse(fn.parameters_json, params);
    if (!has_params || params.type != JsonValue::Type::Object) {
        params = JsonValue{};
        params.type = JsonValue::Type::Object;
    }
    std::string p;
    if (params.members.empty()) {
        p = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (!params.get("additionalProperties")) {
        p = dump_python(params);
        if (!p.empty() && p.back() == '}') p.pop_back();
        p += ", \"additionalProperties\": false}";
    } else {
        p = dump_python(params);
    }
    return "\n{\"name\": " + escape_content(JsonValue::quote(name)) +
           ", \"description\": " + escape_content(JsonValue::quote(desc)) +
           ", \"parameters\": " + escape_content(p) + "}";
}

std::string render_tool_defs(const std::vector<ChatToolDef>& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";
    out += "// Tool metadata";
    std::string meta, fns;
    bool loose = false;
    for (const ChatToolDef& tool : tools) {
        if (tool.is_namespace) {
            const bool ns_deferred = tool.namespace_deferred.value_or(false);
            std::string ns_desc = tool.namespace_description;
            bool has_t = false, has_f = false;
            for (const ChatToolDef& m : tool.namespace_tools) {
                const bool d_is_false = m.defer_loading.has_value() && !*m.defer_loading;
                if (!d_is_false) has_t = true;
                if (d_is_false) has_f = true;
            }
            if (ns_deferred) {
                ns_desc = (ns_desc.empty() ? std::string() : ns_desc + " ") +
                          "[deferred: use tool_search to discover functions]";
            }
            meta += "\n{\"name\": " + escape_content(JsonValue::quote(tool.name)) +
                    ", \"description\": " + escape_content(JsonValue::quote(ns_desc)) +
                    (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            for (const ChatToolDef& m : tool.namespace_tools) {
                const bool eager = has_t && has_f && m.defer_loading.has_value() && !*m.defer_loading;
                if (!ns_deferred || eager) {
                    const bool dline = ns_deferred ? !eager : (m.defer_loading.has_value() && *m.defer_loading);
                    fns += render_fn_line(tool.name + "." + m.name, m, dline);
                }
            }
        } else {
            if (!loose) {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            const bool dline = tool.defer_loading.has_value() && *tool.defer_loading;
            fns += render_fn_line(tool.name, tool, dline);
        }
    }
    out += meta;
    out += "\n// Function schemas";
    out += fns;
    out += "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string render_valid_recipients(const std::vector<ChatToolDef>& tools) {
    std::string out = "Use the appropriate recipient for each message:\n\n";
    out += "- \"self\": private reasoning and tool planning.\n";
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
           "including messages sent to the user before or between tool calls.\n";
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    if (!tools.empty()) {
        std::vector<std::string> names;
        bool first_fn = false;
        for (const ChatToolDef& tool : tools) {
            if (tool.is_namespace) {
                names.push_back(tool.name + ".*");
            } else if (!first_fn) {
                first_fn = true;
                names.push_back("[func_name] (e.g., " + tool.name + ")");
            }
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const std::string& name : names) recipients.push_back("\"" + escape_header(name) + "\"");
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
           "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    recipients.push_back("\"user\"");
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

bool parse_history_arguments(const std::string& text, JsonValue& obj) {
    obj = JsonValue{};
    obj.type = JsonValue::Type::Object;
    const std::string t = trim_ascii(text);
    if (t.empty()) return true;
    JsonValue parsed;
    if (json_parse(text, parsed)) {
        if (parsed.type == JsonValue::Type::Object) {
            obj = std::move(parsed);
        } else if (parsed.type != JsonValue::Type::Null) {
            obj.set("arguments", std::move(parsed));
        }
        return true;
    }
    JsonValue v;
    v.type = JsonValue::Type::String;
    v.s = text;
    obj.set("arguments", std::move(v));
    return true;
}

std::string render_atem(const ChatToolCall& call) {
    JsonValue args;
    parse_history_arguments(call.arguments, args);
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + escape_attr(call.name) + "\">\n";
    for (const auto& m : args.members) {
        out += "<atem:parameter name=\"" + escape_attr(m.first) + "\">";
        const JsonValue& v = m.second;
        if (v.type == JsonValue::Type::Bool) out += v.b ? "true" : "false";
        else if (v.type == JsonValue::Type::Null) out += "null";
        else if (v.type == JsonValue::Type::Object || v.type == JsonValue::Type::Array)
            out += escape_content(dump_python(v));
        else if (v.type == JsonValue::Type::String) out += escape_content(v.s);
        else out += escape_content(v.dump());
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

// ---- Tool call output parsing ----

bool is_word_char(char c) {
    return std::isalnum((unsigned char) c) || c == '_';
}

// Finds `\bname="` inside [from, to), returning the index of `name`.
size_t find_name_attr(const std::string& s, size_t from, size_t to) {
    size_t p = from;
    while (p < to) {
        size_t f = s.find("name=\"", p);
        if (f == std::string::npos || f + 6 > to) break;
        if (f == from || !is_word_char(s[f - 1])) return f;
        p = f + 1;
    }
    return std::string::npos;
}

// Are any of the declared JSON schema types text or null? Mirrors Basalt's _text_kinds closely enough for all
// common schemas.
void collect_schema_types(const JsonValue* schema, bool& has_string, bool& has_null, bool& has_object, bool& ambiguous) {
    if (!schema || schema->type != JsonValue::Type::Object) return;
    if (const JsonValue* e = schema->get("enum"); e && e->type == JsonValue::Type::Array) {
        for (const auto& v : e->items) {
            if (v.type == JsonValue::Type::String) has_string = true;
            else if (v.type == JsonValue::Type::Null) has_null = true;
            else if (v.type == JsonValue::Type::Object) has_object = true;
            else ambiguous = true;
        }
        return;
    }
    if (const JsonValue* t = schema->get("type")) {
        if (t->type == JsonValue::Type::String) {
            if (t->s == "string") has_string = true;
            else if (t->s == "null") has_null = true;
            else if (t->s == "object") has_object = true;
        } else if (t->type == JsonValue::Type::Array) {
            for (const auto& v : t->items) if (v.type == JsonValue::Type::String) {
                if (v.s == "string") has_string = true;
                else if (v.s == "null") has_null = true;
                else if (v.s == "object") has_object = true;
            }
        }
        return;
    }
    if (schema->get("properties") || schema->get("items") || schema->get("const")) {
        if (schema->get("properties")) has_object = true;
        return;
    }
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        const JsonValue* u = schema->get(k);
        if (u && u->type == JsonValue::Type::Array) {
            for (const auto& b : u->items) collect_schema_types(&b, has_string, has_null, has_object, ambiguous);
            return;
        }
    }
}

std::pair<bool, bool> text_kinds(const JsonValue* schema) {
    if (!schema || schema->type != JsonValue::Type::Object) return {false, false};
    if (const JsonValue* e = schema->get("enum"); e && e->type == JsonValue::Type::Array && !e->items.empty()) {
        bool all_str = true;
        for (const auto& v : e->items) if (v.type != JsonValue::Type::String) { all_str = false; break; }
        return {all_str, false};
    }
    if (const JsonValue* t = schema->get("type")) {
        if (t->type == JsonValue::Type::String) return {t->s == "string", t->s == "null"};
        if (t->type == JsonValue::Type::Array) {
            bool ts = false, tn = false;
            for (const auto& v : t->items) if (v.type == JsonValue::Type::String) {
                if (v.s == "string") ts = true;
                if (v.s == "null") tn = true;
            }
            return {ts, tn};
        }
    }
    if (schema->get("type") || schema->get("enum") || schema->get("const") ||
        schema->get("properties") || schema->get("items")) return {false, false};
    bool hs = false, hn = false, ho = false, amb = false;
    collect_schema_types(schema, hs, hn, ho, amb);
    if (hs && !ho && !amb) return {true, hn};
    return {false, false};
}

JsonValue decode_param(const std::string& value, const JsonValue* schema) {
    const auto [is_text, is_null] = text_kinds(schema);
    if (is_text) {
        if (is_null && trim_ascii(value) == "null") return JsonValue{};
        JsonValue v;
        v.type = JsonValue::Type::String;
        v.s = value;
        return v;
    }
    JsonValue decoded;
    if (json_parse(value, decoded)) {
        bool hs = false, hn = false, ho = false, amb = false;
        collect_schema_types(schema, hs, hn, ho, amb);
        if (hs && ho && !amb && decoded.type != JsonValue::Type::Object && decoded.type != JsonValue::Type::String) {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.s = value;
            return v;
        }
        return decoded;
    }
    JsonValue v;
    v.type = JsonValue::Type::String;
    v.s = value;
    return v;
}

struct ParsedCall {
    std::string name;
    JsonValue args;
};

bool parse_calls_text(const std::string& body, const std::vector<ChatToolDef>& tools,
                      std::vector<ParsedCall>& out) {
    out.clear();
    size_t pos = 0;
    while (true) {
        const size_t start = body.find("<atem:invoke", pos);
        if (start == std::string::npos) break;
        const size_t after = start + 12;
        if (after < body.size() && is_word_char(body[after])) { pos = after; continue; }
        const size_t gt = body.find('>', after);
        if (gt == std::string::npos) break;
        const size_t name_at = find_name_attr(body, after, gt);
        if (name_at == std::string::npos) { pos = after; continue; }
        const size_t q1 = name_at + 6;
        const size_t q2 = body.find('"', q1);
        if (q2 == std::string::npos || q2 >= gt || q1 == q2 || q2 + 1 != gt) { pos = after; continue; }
        const std::string name = unattr(body.substr(q1, q2 - q1));
        const size_t inv_end = body.find("</atem:invoke>", gt + 1);
        if (inv_end == std::string::npos) break;
        const std::string seg = body.substr(gt + 1, inv_end - (gt + 1));
        const ChatToolDef* tdef = nullptr;
        for (const ChatToolDef& t : tools) {
            if (!t.is_namespace && t.name == name) { tdef = &t; break; }
        }
        JsonValue props;
        bool has_props = false;
        if (tdef && !tdef->parameters_json.empty()) {
            JsonValue root;
            if (json_parse(tdef->parameters_json, root) && root.type == JsonValue::Type::Object) {
                if (const JsonValue* p = root.get("properties"); p && p->type == JsonValue::Type::Object) {
                    props = *p;
                    has_props = true;
                }
            }
        }
        JsonValue args;
        args.type = JsonValue::Type::Object;
        size_t ppos = 0;
        while (true) {
            const size_t pst = seg.find("<atem:parameter", ppos);
            if (pst == std::string::npos) break;
            const size_t pafter = pst + 15;
            if (pafter < seg.size() && is_word_char(seg[pafter])) { ppos = pafter; continue; }
            const size_t pgt = seg.find('>', pafter);
            if (pgt == std::string::npos) break;
            const size_t key_at = find_name_attr(seg, pafter, pgt);
            if (key_at == std::string::npos) { ppos = pafter; continue; }
            const size_t kq1 = key_at + 6;
            const size_t kq2 = seg.find('"', kq1);
            if (kq2 == std::string::npos || kq2 >= pgt) { ppos = pafter; continue; }
            const std::string key = unattr(seg.substr(kq1, kq2 - kq1));
            const size_t close = seg.find("</atem:parameter>", pgt + 1);
            if (close == std::string::npos) break;
            const std::string value = seg.substr(pgt + 1, close - (pgt + 1));
            const JsonValue* pschema = nullptr;
            if (has_props) {
                for (const auto& m : props.members) if (m.first == key) { pschema = &m.second; break; }
            }
            args.set(key, decode_param(value, pschema));
            ppos = close + 17;
        }
        out.push_back({name, std::move(args)});
        pos = inv_end + 14;
    }
    return !out.empty();
}

std::string make_call_id() {
    static std::atomic<uint64_t> seq{0};
    uint64_t z = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (++seq * 0x9e3779b97f4a7c15ull);
    auto next = [&]() {
        z += 0x9e3779b97f4a7c15ull;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    char b[40];
    std::snprintf(b, sizeof b, "call_%016llx%08llx",
                  (unsigned long long) next(), (unsigned long long) (next() & 0xffffffffull));
    return b;
}

}  // namespace

std::string render_chat_prompt(const std::vector<ChatMessage>& messages, const std::string& reasoning_effort,
                               const std::vector<ChatToolDef>& tools) {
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
    if (!tools.empty()) sys.push_back(trim_ascii(render_tool_defs(tools)));
    std::string lower = instructions;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    if (lower.find("reasoning strength:") == std::string::npos)
        sys.push_back("Reasoning strength: " + std::to_string(reasoning_strength(reasoning_effort)) + ".");
    sys.push_back(trim_ascii(render_valid_recipients(tools)));

    std::string system_text;
    for (size_t i = 0; i < sys.size(); ++i) {
        if (i) system_text += "\n\n";
        system_text += sys[i];
    }
    out += "<|start|>system<|message|>";
    out += system_text;
    out += "<|eot|>";

    // Resolve OpenAI tool results to the call that produced them, as Basalt's _Renderer does:
    // a result following an assistant's calls takes the n-th call's name, else "tool".
    std::vector<ChatMessage> msgs = messages;
    std::vector<std::string> calls;
    size_t n_tool = 0;
    for (ChatMessage& m : msgs) {
        if (m.role == "tool") {
            if (m.name.empty() && n_tool < calls.size()) m.name = calls[n_tool];
            if (m.name.empty()) m.name = "tool";
            ++n_tool;
        } else if (m.role == "assistant" && !m.tool_calls.empty()) {
            calls.clear();
            n_tool = 0;
            for (const auto& c : m.tool_calls) calls.push_back(c.name);
        } else {
            calls.clear();
            n_tool = 0;
        }
    }

    const std::vector<ChatMessage>& rest = msgs;
    for (size_t mi = first; mi < rest.size(); ++mi) {
        const ChatMessage& m = rest[mi];
        const bool same_next = (mi + 1 < rest.size() && rest[mi + 1].role == m.role);
        const char* end_token = same_next ? "<|eom|>" : "<|eot|>";
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>system<|message|>" + escape_content(m.content) + "<|eot|>";
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>" + escape_content(m.content) + "<|eot|>";
        } else if (m.role == "tool") {
            out += "<|start|>tool " + escape_header(m.name) + "<|message|><tool_output name=\"" +
                   escape_attr(m.name) + "\">\n" + escape_content(m.content) + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + escape_content(m.reasoning) + "<|eom|>";
            }
            const std::string body = escape_content(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                for (size_t ci = 0; ci < m.tool_calls.size(); ++ci) {
                    const ChatToolCall& c = m.tool_calls[ci];
                    out += "<|start|>assistant to=" + escape_header(c.name) + "<|message|>" + render_atem(c);
                    out += (ci + 1 == m.tool_calls.size()) ? end_token : "<|eom|>";
                }
            } else if (!body.empty() || m.reasoning.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
            }
        }
    }
    out += "<|start|>assistant";
    return out;
}

bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err,
                       const std::vector<ChatToolDef>& tools, const std::string& suffix) {
    if (context <= 1) { err = "context must be greater than 1"; return false; }
    // max_new <= 0 means uncapped output: reserve only one token for generation.
    const int64_t reserve = max_new > 0 ? std::min<int64_t>(max_new, context - 1) : 1;
    std::vector<ChatMessage> msgs = messages;
    while (true) {
        const std::string text = render_chat_prompt(msgs, reasoning_effort, tools) + suffix;
        tokens.clear();
        if (!tok.encode(text, true, {}, {}, tokens, err)) return false;
        if ((int64_t) tokens.size() + reserve <= context && (int64_t) tokens.size() + 1 <= context) {
            if (used) *used = msgs;
            return true;
        }
        // Drop the oldest non-system message (and a following assistant reply/tool results) to make room.
        size_t drop = (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) ? 1 : 0;
        if (drop >= msgs.size()) { err = "prompt does not fit in context"; return false; }
        const bool dropped_assistant = msgs[drop].role == "assistant";
        msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        if (!dropped_assistant && drop < msgs.size() && msgs[drop].role == "assistant")
            msgs.erase(msgs.begin() + (ptrdiff_t) drop);
        while (drop < msgs.size() && msgs[drop].role == "tool")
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

ChatStreamParser::ChatStreamParser(const std::vector<ChatToolDef>& tools, bool stream_tools)
    : stream_tools_(stream_tools), tools_(tools) {}

void ChatStreamParser::start_forced(const std::string& opening, const std::string& tool_name) {
    const std::string msg = "<|message|>";
    const size_t at = opening.find(msg);
    if (at != std::string::npos) {
        state_ = State::Call;
        body_reasoning_ = false;
        recipient_ = tool_name;
        call_body_ = opening.substr(at + msg.size());
        header_.clear();
        saw_message_ = true;
    } else {
        state_ = State::Header;
        header_ = opening;
        recipient_.clear();
    }
}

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

void ChatStreamParser::handle_calls(const std::string& body, ChatDelta& out, bool at_finish) {
    std::vector<ParsedCall> calls;
    if (!parse_calls_text(body, tools_, calls)) {
        if (!at_finish && !body.empty()) {
            pending_content_ += body;
            flush_pending(false, false, out);
        }
        return;
    }
    for (const ParsedCall& parsed : calls) {
        ChatToolCall call;
        call.id = make_call_id();
        call.name = parsed.name;
        call.arguments = parsed.args.dump();
        tool_calls_.push_back(call);
        const int index = next_call_index_++;
        if (stream_tools_) {
            ChatToolDelta start;
            start.kind = ChatToolDelta::Kind::Start;
            start.index = index;
            start.id = call.id;
            start.name = call.name;
            out.tool_deltas.push_back(std::move(start));
            ChatToolDelta args;
            args.kind = ChatToolDelta::Kind::Arguments;
            args.index = index;
            args.arguments = call.arguments;
            out.tool_deltas.push_back(std::move(args));
        }
    }
}

void ChatStreamParser::end_message(ChatDelta& out) {
    if (state_ == State::Call) {
        const std::string body = std::move(call_body_);
        call_body_.clear();
        handle_calls(body, out, false);
    } else if (state_ == State::Body) {
        flush_pending(body_reasoning_, true, out);
    }
    state_ = State::Header;
    header_.clear();
    recipient_.clear();
    body_reasoning_ = false;
}

void ChatStreamParser::feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    out.tool_deltas.clear();
    if (done_) return;
    const std::string& b = tok.token_bytes(id);

    if (b == "<|message|>") {
        std::string head = trim_ascii(header_);
        if (head.rfind("assistant", 0) == 0) head = trim_ascii(head.substr(9));
        if (head.rfind("to=", 0) == 0) head = trim_ascii(head.substr(3));
        size_t sp = head.find_first_of(" \t\r\n");
        if (sp != std::string::npos) head.resize(sp);
        recipient_ = head;
        header_.clear();
        saw_message_ = true;
        if (recipient_.empty()) recipient_ = "user";
        if (recipient_ == "self") {
            state_ = State::Body;
            body_reasoning_ = true;
        } else if (recipient_ == "user" || recipient_ == "commentary" || tools_.empty()) {
            state_ = State::Body;
            body_reasoning_ = false;
        } else {
            state_ = State::Call;
            body_reasoning_ = false;
            call_body_.clear();
        }
        return;
    }
    if (b == "<|eom|>") {
        end_message(out);
        return;
    }
    if (b == "<|eot|>" || b == "<|end_of_text|>") {
        end_message(out);
        done_ = true;
        return;
    }
    if (b == "<|start|>") {
        end_message(out);
        return;
    }
    if (state_ == State::Header) {
        if (!tok.is_special(id)) header_ += b;
        return;
    }
    if (tok.is_special(id)) return;
    if (state_ == State::Call) {
        call_body_ += b;
        return;
    }
    if (body_reasoning_) pending_reasoning_ += b;
    else pending_content_ += b;
    flush_pending(body_reasoning_, false, out);
}

void ChatStreamParser::finish(ChatDelta& out) {
    out.content.clear();
    out.reasoning.clear();
    out.tool_deltas.clear();
    if (done_) return;
    if (state_ == State::Call) {
        const std::string body = std::move(call_body_);
        call_body_.clear();
        handle_calls(body, out, true);
    } else if (state_ == State::Header) {
        if (!saw_message_ && !header_.empty()) pending_content_ += header_;
    }
    header_.clear();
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
        if (recipient == "self") {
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
