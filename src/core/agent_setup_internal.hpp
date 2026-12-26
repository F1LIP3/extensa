// Internal shared utilities and per-harness entrypoints for `extensa setup`.
#pragma once

#include "extensa/core/agent_setup.hpp"
#include "extensa/core/json.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::setup::detail {

std::string trim_trailing_slash(std::string s);
std::string ensure_v1_url(std::string url);
std::string strip_v1_url(std::string url);
std::string url_origin(std::string_view url);

std::string_view trim_ascii_ws(std::string_view s);
std::vector<std::string> split_lines(const std::string& text);
std::string join_lines(const std::vector<std::string>& lines);

std::string json_escape(std::string_view s);
std::string dump_json(const json::Value& v);

json::Value make_str(std::string s);
json::Value make_bool(bool b);
json::Value make_i64(int64_t n);
json::Value make_double(double d);
json::Value make_null();
json::Value make_arr(json::Array a);
json::Value make_obj(json::Object o);
json::Object& ensure_object_field(json::Object& parent, const std::string& key);
bool json_values_equal(const json::Value& a, const json::Value& b);

std::string redact_key_for_preview(const std::string& key);
bool parse_toml_string_value(std::string_view raw, std::string& out);

bool read_file_text(const std::filesystem::path& p, std::string& out, bool& existed, std::string& err);
bool write_file_atomic(const std::filesystem::path& p_in, const std::string& content, std::string& err);

SetupResult run_codex_setup(const SetupOptions& opts, const std::filesystem::path& target);
SetupResult run_omp_yaml_setup(const SetupOptions& opts, const std::filesystem::path& target);
SetupResult run_json_agent_setup(const SetupOptions& opts, const std::filesystem::path& target);

}  // namespace extensa::setup::detail
