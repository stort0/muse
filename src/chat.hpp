// Muse Glimmer chat prompt formatting, response decoding, and token helpers shared by
// the interactive CLI chat and the OpenAI-compatible server.
#pragma once

#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace muse {

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments;   // JSON object text
};

struct ChatToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;   // JSON schema object text (empty: none)
    std::optional<bool> defer_loading;
    bool is_namespace = false;
    std::string namespace_description;
    std::optional<bool> namespace_deferred;
    std::vector<ChatToolDef> namespace_tools;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string name;
    std::string tool_call_id;
    std::vector<ChatToolCall> tool_calls;
};

// Formats a Muse Glimmer chat prompt exactly in the release chat-template shape,
// including the default system block and the `<|start|>assistant` generation prompt.
std::string render_chat_prompt(const std::vector<ChatMessage>& messages,
                               const std::string& reasoning_effort = "xhigh",
                               const std::vector<ChatToolDef>& tools = {});

// Encodes render_chat_prompt(), trimming oldest non-system turns when needed so that
// prompt_tokens + max_new fits in context (max_new <= 0 means uncapped: reserve only
// one token for generation). `used` receives the trimmed message list.
bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err,
                       const std::vector<ChatToolDef>& tools = {}, const std::string& suffix = {});

std::string decode_tokens(const basalt::program::Tokenizer& tok, const std::vector<int32_t>& ids,
                          bool include_special = true);

// Splits a generated Muse Glimmer assistant protocol stream into the user-visible answer
// (`content`) and optional private `reasoning` (`to=self`).
void parse_assistant_text(const std::string& raw, std::string& content, std::string& reasoning);

struct ChatToolDelta {
    enum class Kind { Start, Arguments };
    Kind kind = Kind::Start;
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatDelta {
    std::string content;
    std::string reasoning;
    std::vector<ChatToolDelta> tool_deltas;
};

// Incremental version of parse_assistant_text(): feed token IDs as they are generated
// and receive complete UTF-8 deltas for the visible answer, reasoning, and tool calls.
class ChatStreamParser {
public:
    ChatStreamParser() = default;
    ChatStreamParser(const std::vector<ChatToolDef>& tools, bool stream_tools = true);
    // Continues after a prompt suffix such as the forced opening written by tool_choice.
    void start_forced(const std::string& opening, const std::string& tool_name);
    void feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out);
    void finish(ChatDelta& out);
    bool done() const { return done_; }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::vector<ChatToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum class State { Header, Body, Call };
    State state_ = State::Header;
    bool body_reasoning_ = false;
    bool stream_tools_ = true;
    std::vector<ChatToolDef> tools_;
    std::string header_;
    std::string recipient_;
    std::string call_body_;
    std::string pending_content_;
    std::string pending_reasoning_;
    std::string content_;
    std::string reasoning_;
    std::vector<ChatToolCall> tool_calls_;
    int next_call_index_ = 0;
    bool saw_message_ = false;
    bool done_ = false;

    void emit(bool is_reasoning, const std::string& bytes, ChatDelta& out);
    void flush_pending(bool is_reasoning, bool all, ChatDelta& out);
    void handle_calls(const std::string& body, ChatDelta& out, bool at_finish);
    void end_message(ChatDelta& out);
};

bool special_token_id(basalt::program::Tokenizer& tok, const char* literal, int32_t& id, std::string& err);

}  // namespace muse
