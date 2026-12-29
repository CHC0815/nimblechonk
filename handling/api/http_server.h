// http_server.h — OpenAI-compatible HTTP server, live SSE telemetry, and static SvelteKit console serving.
#pragma once

#include <atomic>
#include <string>

#include "api/http_proto.h"
#include "api/runtime.h"

namespace nc {

// Runs the POSIX OpenAI-compatible HTTP server until stop_flag is set.
int run_http_server(Runtime& rt, const NimbleConfig& cfg, const std::string& root_dir,
                    std::atomic<bool>& stop_flag);

} // namespace nc
