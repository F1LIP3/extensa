#pragma once

// Internal HTTP authentication, CORS, and loopback security helpers.

#include "extensa/server/http_server.hpp"

#include <string>
#include <string_view>

namespace extensa::server {

std::string to_lower_ascii(std::string_view sv);
bool iequals_ascii(std::string_view a, std::string_view b);

// Length-hiding constant-time comparison (never early-returns on length mismatch).
bool constant_time_eq(std::string_view a, std::string_view b);

bool has_configured_auth(const ServerConfig& cfg);
std::string sanitize_header_value(std::string_view v);
std::string build_security_and_cors_headers(std::string_view cors_origin);
bool allowed_loopback_host(std::string_view value);
bool is_public_unauthenticated_endpoint(const HttpRequest& req);

}  // namespace extensa::server
