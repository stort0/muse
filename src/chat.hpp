// Muse Glimmer chat prompt formatting, response decoding, and token helpers shared by
// the interactive CLI chat and the OpenAI-compatible server.
#pragma once

#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace muse {

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
};

// Formats a Muse Glimmer chat prompt exactly in the release chat-template shape,
// including the default system block and the `<|start|>assistant` generation prompt.
std::string render_chat_prompt(const std::vector<ChatMessage>& messages,
                               const std::string& reasoning_effort = "xhigh");

// Encodes render_chat_prompt(), trimming oldest non-system turns when needed so that
// prompt_tokens + max_new fits in context (max_new <= 0 means uncapped: reserve only
// one token for generation). `used` receives the trimmed message list.
bool build_chat_tokens(basalt::program::Tokenizer& tok, const std::vector<ChatMessage>& messages,
                       const std::string& reasoning_effort, int64_t context, int max_new,
                       std::vector<int32_t>& tokens, std::vector<ChatMessage>* used, std::string& err);

std::string decode_tokens(const basalt::program::Tokenizer& tok, const std::vector<int32_t>& ids,
                          bool include_special = true);

// Splits a generated Muse Glimmer assistant protocol stream into the user-visible answer
// (`content`) and optional private `reasoning` (`to=self`).
void parse_assistant_text(const std::string& raw, std::string& content, std::string& reasoning);

struct ChatDelta {
    std::string content;
    std::string reasoning;
};

// Incremental version of parse_assistant_text(): feed token IDs as they are generated
// and receive complete UTF-8 deltas for the visible answer and (optionally) reasoning.
class ChatStreamParser {
public:
    void feed(const basalt::program::Tokenizer& tok, int32_t id, ChatDelta& out);
    void finish(ChatDelta& out);
    bool done() const { return done_; }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }

private:
    enum class State { Header, Body };
    State state_ = State::Header;
    std::string header_;
    std::string recipient_;
    std::string pending_content_;
    std::string pending_reasoning_;
    std::string content_;
    std::string reasoning_;
    bool saw_message_ = false;
    bool done_ = false;

    void emit(bool is_reasoning, const std::string& bytes, ChatDelta& out);
    void flush_pending(bool is_reasoning, bool all, ChatDelta& out);
};

bool special_token_id(basalt::program::Tokenizer& tok, const char* literal, int32_t& id, std::string& err);

}  // namespace muse
