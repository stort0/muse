// OpenAI-compatible HTTP server for the Muse Glimmer engine.
#pragma once

#include "session.hpp"

#include <string>

namespace muse {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "muse-glimmer-1.5-30b";
    int spec_drafts = 6;
    int max_new_default = 0;  // <= 0 means uncapped
};

bool run_server(Engine& eng, const ServerOptions& opts, std::string& err);

}  // namespace muse
