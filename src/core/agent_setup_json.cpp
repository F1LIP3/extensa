// JSON coding-agent harness setup: pi, legacy omp JSON, claude-code, opencode.
// Preserves sibling models and custom user fields, guards against type/value conflicts,
// and writes atomically with dry-run secret redaction.

#include "agent_setup_internal.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace extensa::setup::detail {

namespace fs = std::filesystem;

namespace {

json::Value build_pi_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object think_map;
    think_map["off"] = make_str("none");
    think_map["minimal"] = make_null();
    think_map["low"] = make_str("low");
    think_map["medium"] = make_null();
    think_map["high"] = make_str("high");
    think_map["xhigh"] = make_str("xhigh");
    think_map["max"] = make_null();

    json::Object cost;
    cost["input"] = make_i64(0);
    cost["output"] = make_i64(0);
    cost["cacheRead"] = make_i64(0);
    cost["cacheWrite"] = make_i64(0);

    json::Object sampling;
    sampling["temperature"] = make_double(1.0);
    sampling["top_p"] = make_double(0.95);
    sampling["top_k"] = make_i64(20);

    json::Object sampling_off;
    sampling_off["temperature"] = make_double(0.7);
    sampling_off["top_p"] = make_double(0.95);
    sampling_off["top_k"] = make_i64(20);

    json::Object sampling_by_level;
    sampling_by_level["off"] = make_obj(std::move(sampling_off));

    json::Object compat;
    compat["supportsStore"] = make_bool(false);
    compat["supportsDeveloperRole"] = make_bool(true);
    compat["supportsMidConvoSystemMessages"] = make_bool(true);
    compat["supportsReasoningEffort"] = make_bool(true);
    compat["maxTokensField"] = make_str("max_tokens");
    compat["thinkingFormat"] = make_str("openai");

    json::Object model;
    model["id"] = make_str(opts.model_id);
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["reasoning"] = make_bool(true);
    model["thinkingLevelMap"] = make_obj(std::move(think_map));
    model["input"] = make_arr({make_str("text"), make_str("image")});
    model["contextWindow"] = make_i64(static_cast<int64_t>(opts.context_window));
    model["maxTokens"] = make_i64(static_cast<int64_t>(opts.max_tokens));
    model["cost"] = make_obj(std::move(cost));
    model["samplingParams"] = make_obj(std::move(sampling));
    model["samplingParamsByThinkingLevel"] = make_obj(std::move(sampling_by_level));
    model["compat"] = make_obj(std::move(compat));

    json::Object provider;
    provider["baseUrl"] = make_str(ensure_v1_url(opts.base_url));
    provider["api"] = make_str("openai-completions");
    provider["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);
    provider["models"] = make_arr({make_obj(std::move(model))});
    return make_obj(std::move(provider));
}

json::Value build_opencode_provider(const SetupOptions& opts, bool redact_secret) {
    json::Object options;
    options["baseURL"] = make_str(ensure_v1_url(opts.base_url));
    options["apiKey"] = make_str(redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key);

    json::Object limit;
    limit["context"] = make_i64(static_cast<int64_t>(opts.context_window));
    limit["output"] = make_i64(static_cast<int64_t>(opts.max_tokens));

    json::Object model;
    model["name"] = make_str("Extensa (" + opts.model_id + ")");
    model["limit"] = make_obj(std::move(limit));

    json::Object models;
    models[opts.model_id] = make_obj(std::move(model));

    json::Object provider;
    provider["npm"] = make_str("@ai-sdk/openai-compatible");
    provider["name"] = make_str("Extensa (local)");
    provider["options"] = make_obj(std::move(options));
    provider["models"] = make_obj(std::move(models));
    return make_obj(std::move(provider));
}

}  // namespace

SetupResult run_json_agent_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    json::Value root = make_obj({});
    if (existed && !raw.empty()) {
        auto pr = json::parse(raw);
        if (!pr.ok || !pr.value.is_object()) {
            res.error = "existing config " + res.target_path + " is not a valid JSON object: " + pr.error;
            return res;
        }
        root = std::move(pr.value);
    }
    auto& root_obj = std::get<json::Object>(root.data);

    const std::string anth_url = strip_v1_url(opts.base_url);
    const std::string oai_url = ensure_v1_url(opts.base_url);

    if (opts.mode == Mode::Check) {
        bool ok = false;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const bool url_ok = p->get("baseUrl") && p->get("baseUrl")->as_string_or("") == oai_url;
                    const bool api_ok = p->get("api") && p->get("api")->as_string_or("") == "openai-completions";
                    bool model_ok = false;
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        for (const auto& m : mods->as_array()) {
                            if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                                model_ok = true;
                                break;
                            }
                        }
                    }
                    ok = url_ok && api_ok && model_ok;
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                const bool url_ok =
                    env->get("ANTHROPIC_BASE_URL") && env->get("ANTHROPIC_BASE_URL")->as_string_or("") == anth_url;
                const bool model_ok =
                    env->get("ANTHROPIC_MODEL") && env->get("ANTHROPIC_MODEL")->as_string_or("") == opts.model_id;
                const std::string cur_tok =
                    env->get("ANTHROPIC_AUTH_TOKEN") ? env->get("ANTHROPIC_AUTH_TOKEN")->as_string_or("") : "";
                const bool token_ok = opts.api_key_explicit ? (cur_tok == opts.api_key) : !cur_tok.empty();
                const bool attribution_ok =
                    env->get("CLAUDE_CODE_ATTRIBUTION_HEADER") &&
                    env->get("CLAUDE_CODE_ATTRIBUTION_HEADER")->as_string_or("") == "0";
                const bool traffic_ok =
                    env->get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC") &&
                    env->get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")->as_string_or("") == "1";
                const bool haiku_ok =
                    env->get("ANTHROPIC_DEFAULT_HAIKU_MODEL") &&
                    env->get("ANTHROPIC_DEFAULT_HAIKU_MODEL")->as_string_or("") == opts.model_id;
                const bool small_fast_ok =
                    env->get("ANTHROPIC_SMALL_FAST_MODEL") &&
                    env->get("ANTHROPIC_SMALL_FAST_MODEL")->as_string_or("") == opts.model_id;
                ok = url_ok && model_ok && token_ok && attribution_ok && traffic_ok && haiku_ok && small_fast_ok;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    const bool npm_ok =
                        p->get("npm") && p->get("npm")->as_string_or("") == "@ai-sdk/openai-compatible";
                    const bool url_ok = p->get("options") && p->get("options")->is_object() &&
                                        p->get("options")->get("baseURL") &&
                                        p->get("options")->get("baseURL")->as_string_or("") == oai_url;
                    const bool model_ok = p->get("models") && p->get("models")->is_object() &&
                                          p->get("models")->get(opts.model_id) &&
                                          p->get("models")->get(opts.model_id)->is_object();
                    ok = npm_ok && url_ok && model_ok;
                }
            }
        }
        res.configured = ok;
        res.ok = ok;
        res.message = ok
            ? (opts.agent + " is configured for Extensa in " + res.target_path)
            : (opts.agent + " is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        bool removed = false;
        std::string extra_note;
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (auto it = root_obj.find("providers"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    const std::string existing_url =
                        (pit->second.is_object() && pit->second.get("baseUrl"))
                            ? pit->second.get("baseUrl")->as_string_or("")
                            : "";
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, _] : pobj) {
                            if (k != "baseUrl" && k != "api" && k != "apiKey" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_array()) {
                            auto& arr = std::get<json::Array>(mit->second.data);
                            const size_t before = arr.size();
                            arr.erase(std::remove_if(arr.begin(), arr.end(), [&](const json::Value& m) {
                                          return m.is_object() && m.get("id") &&
                                                 m.get("id")->as_string_or("") == opts.model_id;
                                      }),
                                      arr.end());
                            removed = (arr.size() < before);
                            if (arr.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` array, but custom user fields exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            removed = (pobj.erase("baseUrl") > 0) || removed;
                            if (const auto ait = pobj.find("api");
                                ait != pobj.end() && ait->second.as_string_or("") == "openai-completions") {
                                pobj.erase(ait);
                                removed = true;
                            }
                            if (const auto kit = pobj.find("apiKey");
                                kit != pobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                pobj.erase(kit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (auto it = root_obj.find("env"); it != root_obj.end() && it->second.is_object()) {
                auto& env = std::get<json::Object>(it->second.data);
                const auto url_it = env.find("ANTHROPIC_BASE_URL");
                const std::string existing_url =
                    (url_it != env.end()) ? url_it->second.as_string_or("") : "";
                if (!opts.force && existing_url != anth_url) {
                    if (existing_url.empty()) {
                        res.ok = true;
                        res.message = "No Extensa ANTHROPIC_BASE_URL found in " + res.target_path +
                                      " (nothing to remove).";
                        return res;
                    }
                    res.error = "existing ANTHROPIC_BASE_URL ('" + existing_url + "') does not match '" +
                                anth_url + "' (pass --force to remove)";
                    return res;
                }
                removed = (env.erase("ANTHROPIC_BASE_URL") > 0) || removed;
                // B4e + P2-6: only remove ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL if they match Extensa's values
                // (or --force is passed), so pre-existing/customized user values are preserved, and warn when kept.
                std::string preserved;
                if (const auto tok_it = env.find("ANTHROPIC_AUTH_TOKEN"); tok_it != env.end()) {
                    const std::string cur_tok = tok_it->second.as_string_or("");
                    if (opts.force || cur_tok == opts.api_key) {
                        env.erase(tok_it);
                        removed = true;
                    } else if (!cur_tok.empty()) {
                        preserved += "ANTHROPIC_AUTH_TOKEN";
                    }
                }
                if (const auto mod_it = env.find("ANTHROPIC_MODEL"); mod_it != env.end()) {
                    const std::string cur_mod = mod_it->second.as_string_or("");
                    if (opts.force || cur_mod == opts.model_id) {
                        env.erase(mod_it);
                        removed = true;
                    } else if (!cur_mod.empty()) {
                        if (!preserved.empty()) preserved += ", ";
                        preserved += "ANTHROPIC_MODEL";
                    }
                }
                const std::pair<std::string_view, std::string_view> claude_env[] = {
                    {"CLAUDE_CODE_ATTRIBUTION_HEADER", "0"},
                    {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"},
                    {"ANTHROPIC_DEFAULT_HAIKU_MODEL", opts.model_id},
                    {"ANTHROPIC_SMALL_FAST_MODEL", opts.model_id},
                };
                for (const auto& [key, expected] : claude_env) {
                    const auto it = env.find(key);
                    if (it == env.end()) continue;
                    const std::string value = it->second.as_string_or("");
                    if (opts.force || value == expected) {
                        env.erase(it);
                        removed = true;
                    } else if (!value.empty()) {
                        if (!preserved.empty()) preserved += ", ";
                        preserved += key;
                    }
                }
                if (!preserved.empty()) {
                    extra_note = " (WARNING: preserved non-matching " + preserved +
                                 "; pass --force to remove them too)";
                }
            }
        } else if (opts.agent == "opencode") {
            if (auto it = root_obj.find("provider"); it != root_obj.end() && it->second.is_object()) {
                auto& provs = std::get<json::Object>(it->second.data);
                if (auto pit = provs.find(opts.provider_id); pit != provs.end()) {
                    std::string existing_url;
                    if (pit->second.is_object()) {
                        if (const auto* o = pit->second.get("options"); o && o->is_object() && o->get("baseURL")) {
                            existing_url = o->get("baseURL")->as_string_or("");
                        }
                    }
                    if (!opts.force && !existing_url.empty() && existing_url != oai_url) {
                        res.error = "provider '" + opts.provider_id + "' points to '" + existing_url +
                                    "' instead of '" + oai_url + "' (pass --force to remove)";
                        return res;
                    }
                    // Preserve sibling models and custom user fields/options under the same provider unless --force.
                    if (!opts.force && pit->second.is_object()) {
                        auto& pobj = std::get<json::Object>(pit->second.data);
                        bool has_custom_fields = false;
                        for (const auto& [k, v] : pobj) {
                            if (k != "npm" && k != "name" && k != "options" && k != "models") {
                                has_custom_fields = true;
                                break;
                            }
                            if (k == "options" && v.is_object()) {
                                for (const auto& [ok, _] : v.as_object()) {
                                    if (ok != "baseURL" && ok != "apiKey") {
                                        has_custom_fields = true;
                                        break;
                                    }
                                }
                                if (has_custom_fields) break;
                            }
                        }
                        if (auto mit = pobj.find("models"); mit != pobj.end() && mit->second.is_object()) {
                            auto& mobj = std::get<json::Object>(mit->second.data);
                            removed = (mobj.erase(opts.model_id) > 0);
                            if (mobj.empty() && removed && !has_custom_fields) {
                                provs.erase(pit);
                            }
                        } else if (!has_custom_fields) {
                            removed = (provs.erase(opts.provider_id) > 0);
                        } else {
                            // No `models` object, but custom user fields/options exist: remove only Extensa's
                            // matching fields and preserve the provider shell.
                            if (auto oit = pobj.find("options"); oit != pobj.end() && oit->second.is_object()) {
                                auto& oobj = std::get<json::Object>(oit->second.data);
                                removed = (oobj.erase("baseURL") > 0) || removed;
                                if (const auto kit = oobj.find("apiKey");
                                    kit != oobj.end() && kit->second.as_string_or("") == opts.api_key) {
                                    oobj.erase(kit);
                                    removed = true;
                                }
                            }
                            if (const auto nit = pobj.find("npm");
                                nit != pobj.end() && nit->second.as_string_or("") == "@ai-sdk/openai-compatible") {
                                pobj.erase(nit);
                                removed = true;
                            }
                            if (const auto namit = pobj.find("name");
                                namit != pobj.end() && namit->second.as_string_or("") == "Extensa (local)") {
                                pobj.erase(namit);
                                removed = true;
                            }
                        }
                    } else {
                        removed = (provs.erase(opts.provider_id) > 0);
                    }
                }
            }
        }
        if (!removed) {
            res.ok = true;
            res.message = "No Extensa entry found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!write_file_atomic(target, dump_json(root), res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path + extra_note;
        return res;
    }

    // P2-2: refuse to silently overwrite wrong-typed JSON containers (e.g. `"providers": [...]`, `"env": "x"`).
    const bool validate = opts.mode == Mode::Apply || (opts.mode == Mode::DryRun && opts.validate_preview);
    if (validate) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers")) {
                if (!provs->is_object()) {
                    res.error = "'providers' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* mods = p->get("models"); mods && !mods->is_array()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON array (refusing to overwrite)";
                        return res;
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && !env->is_object()) {
                res.error = "'env' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                return res;
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider")) {
                if (!provs->is_object()) {
                    res.error = "'provider' in " + res.target_path + " is not a JSON object (refusing to overwrite)";
                    return res;
                }
                if (const auto* p = provs->get(opts.provider_id)) {
                    if (!p->is_object()) {
                        res.error = "provider '" + opts.provider_id + "' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* o = p->get("options"); o && !o->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".options' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                    if (const auto* m = p->get("models"); m && !m->is_object()) {
                        res.error = "provider '" + opts.provider_id + ".models' in " + res.target_path +
                                    " is not a JSON object (refusing to overwrite)";
                        return res;
                    }
                }
            }
        }
    }

    // Conflict protection on Apply: refuse to silently overwrite conflicting URLs, API keys,
    // or customized model entries unless --force is given (P1-3, B4e).
    if (validate && !opts.force) {
        if (opts.agent == "pi" || opts.agent == "omp") {
            if (const auto* provs = root.get("providers"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* u = p->get("baseUrl")) {
                        const std::string cur = u->as_string_or("");
                        if (!cur.empty() && cur != oai_url) {
                            res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                        "' (pass --force to overwrite or use --provider <name>)";
                            return res;
                        }
                    }
                    if (const auto* a = p->get("api")) {
                        const std::string cur = a->as_string_or("");
                        if (!cur.empty() && cur != "openai-completions") {
                            res.error = "provider '" + opts.provider_id + "' already sets api='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* k = p->get("apiKey")) {
                        const std::string cur = k->as_string_or("");
                        if (!cur.empty() && cur != opts.api_key) {
                            res.error = "provider '" + opts.provider_id + "' already sets apiKey in " +
                                        res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_array()) {
                        const json::Value fresh_prov = build_pi_provider(opts, /*redact_secret=*/false);
                        const json::Value& expected_model = fresh_prov.get("models")->as_array()[0];
                        for (const auto& m : mods->as_array()) {
                            if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                                if (!json_values_equal(m, expected_model)) {
                                    res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                                "' already has custom settings in " + res.target_path +
                                                " (pass --force to overwrite)";
                                    return res;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        } else if (opts.agent == "claude-code") {
            if (const auto* env = root.get("env"); env && env->is_object()) {
                if (const auto* u = env->get("ANTHROPIC_BASE_URL")) {
                    const std::string cur = u->as_string_or("");
                    if (!cur.empty() && cur != anth_url) {
                        res.error = "ANTHROPIC_BASE_URL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                // B4e: refuse to silently overwrite pre-existing user ANTHROPIC_MODEL or ANTHROPIC_AUTH_TOKEN.
                if (const auto* m = env->get("ANTHROPIC_MODEL")) {
                    const std::string cur = m->as_string_or("");
                    if (!cur.empty() && cur != opts.model_id) {
                        res.error = "ANTHROPIC_MODEL is already set to '" + cur +
                                    "' in " + res.target_path + " (pass --force to overwrite)";
                        return res;
                    }
                }
                if (const auto* t = env->get("ANTHROPIC_AUTH_TOKEN")) {
                    const std::string cur = t->as_string_or("");
                    if (!cur.empty() && cur != opts.api_key) {
                        res.error = "ANTHROPIC_AUTH_TOKEN is already set in " + res.target_path +
                                    " (pass --force to overwrite)";
                        return res;
                    }
                }
                const std::pair<std::string_view, std::string_view> claude_env[] = {
                    {"CLAUDE_CODE_ATTRIBUTION_HEADER", "0"},
                    {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"},
                    {"ANTHROPIC_DEFAULT_HAIKU_MODEL", opts.model_id},
                    {"ANTHROPIC_SMALL_FAST_MODEL", opts.model_id},
                };
                for (const auto& [key, expected] : claude_env) {
                    if (const auto* value = env->get(key)) {
                        const std::string cur = value->as_string_or("");
                        if (!cur.empty() && cur != expected) {
                            res.error = std::string(key) + " is already set to a different value in " +
                                        res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                }
            }
        } else if (opts.agent == "opencode") {
            if (const auto* provs = root.get("provider"); provs && provs->is_object()) {
                if (const auto* p = provs->get(opts.provider_id); p && p->is_object()) {
                    if (const auto* npm = p->get("npm")) {
                        const std::string cur = npm->as_string_or("");
                        if (!cur.empty() && cur != "@ai-sdk/openai-compatible") {
                            res.error = "provider '" + opts.provider_id + "' already sets npm='" + cur +
                                        "' in " + res.target_path + " (pass --force to overwrite)";
                            return res;
                        }
                    }
                    if (const auto* o = p->get("options"); o && o->is_object()) {
                        if (const auto* u = o->get("baseURL")) {
                            const std::string cur = u->as_string_or("");
                            if (!cur.empty() && cur != oai_url) {
                                res.error = "provider '" + opts.provider_id + "' already points to '" + cur +
                                            "' (pass --force to overwrite or use --provider <name>)";
                                return res;
                            }
                        }
                        if (const auto* k = o->get("apiKey")) {
                            const std::string cur = k->as_string_or("");
                            if (!cur.empty() && cur != opts.api_key) {
                                res.error = "provider '" + opts.provider_id + "' already sets options.apiKey in " +
                                            res.target_path + " (pass --api-key matching it, or --force to overwrite)";
                                return res;
                            }
                        }
                    }
                    if (const auto* mods = p->get("models"); mods && mods->is_object()) {
                        if (const auto* existing_m = mods->get(opts.model_id)) {
                            const json::Value fresh_prov = build_opencode_provider(opts, /*redact_secret=*/false);
                            const json::Value* expected_m = fresh_prov.get("models")->get(opts.model_id);
                            if (expected_m && !json_values_equal(*existing_m, *expected_m)) {
                                res.error = "model '" + opts.model_id + "' under provider '" + opts.provider_id +
                                            "' already has custom settings in " + res.target_path +
                                            " (pass --force to overwrite)";
                                return res;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build preview snippet (redacted) and mutated full JSON object, preserving sibling models
    // and custom nested fields on an existing matching provider.
    json::Value preview_snippet = make_obj({});
    if (opts.agent == "pi" || opts.agent == "omp") {
        auto& provs = ensure_object_field(root_obj, "providers");
        json::Value fresh = build_pi_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["baseUrl"] = std::move(fresh_obj["baseUrl"]);
        dst["api"] = std::move(fresh_obj["api"]);
        dst["apiKey"] = std::move(fresh_obj["apiKey"]);
        json::Value new_model = std::move(std::get<json::Array>(fresh_obj["models"].data)[0]);
        if (auto mit = dst.find("models"); mit != dst.end() && mit->second.is_array()) {
            auto& arr = std::get<json::Array>(mit->second.data);
            bool replaced = false;
            for (auto& m : arr) {
                if (m.is_object() && m.get("id") && m.get("id")->as_string_or("") == opts.model_id) {
                    m = new_model;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) arr.push_back(std::move(new_model));
        } else {
            dst["models"] = make_arr({std::move(new_model)});
        }
        json::Object pwrap;
        pwrap[opts.provider_id] = build_pi_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["providers"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "claude-code") {
        auto& env = ensure_object_field(root_obj, "env");
        env["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        env["ANTHROPIC_AUTH_TOKEN"] = make_str(opts.api_key);
        env["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        env["CLAUDE_CODE_ATTRIBUTION_HEADER"] = make_str("0");
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = make_str("1");
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = make_str(opts.model_id);
        env["ANTHROPIC_SMALL_FAST_MODEL"] = make_str(opts.model_id);
        json::Object eprev;
        eprev["ANTHROPIC_BASE_URL"] = make_str(anth_url);
        eprev["ANTHROPIC_AUTH_TOKEN"] = make_str(redact_key_for_preview(opts.api_key));
        eprev["ANTHROPIC_MODEL"] = make_str(opts.model_id);
        eprev["CLAUDE_CODE_ATTRIBUTION_HEADER"] = make_str("0");
        eprev["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = make_str("1");
        eprev["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = make_str(opts.model_id);
        eprev["ANTHROPIC_SMALL_FAST_MODEL"] = make_str(opts.model_id);
        json::Object top;
        top["env"] = make_obj(std::move(eprev));
        preview_snippet = make_obj(std::move(top));
    } else if (opts.agent == "opencode") {
        auto& provs = ensure_object_field(root_obj, "provider");
        json::Value fresh = build_opencode_provider(opts, /*redact_secret=*/false);
        auto& fresh_obj = std::get<json::Object>(fresh.data);
        auto& dst = ensure_object_field(provs, opts.provider_id);
        dst["npm"] = std::move(fresh_obj["npm"]);
        dst["name"] = std::move(fresh_obj["name"]);
        auto& dst_opts = ensure_object_field(dst, "options");
        auto& fresh_opts = std::get<json::Object>(fresh_obj["options"].data);
        dst_opts["baseURL"] = std::move(fresh_opts["baseURL"]);
        dst_opts["apiKey"] = std::move(fresh_opts["apiKey"]);
        auto& dst_models = ensure_object_field(dst, "models");
        auto& fresh_models = std::get<json::Object>(fresh_obj["models"].data);
        dst_models[opts.model_id] = std::move(fresh_models[opts.model_id]);
        json::Object pwrap;
        pwrap[opts.provider_id] = build_opencode_provider(opts, /*redact_secret=*/true);
        json::Object top;
        top["provider"] = make_obj(std::move(pwrap));
        preview_snippet = make_obj(std::move(top));
    }

    res.preview = dump_json(preview_snippet);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    if (!write_file_atomic(target, dump_json(root), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured " + opts.agent + " in " + res.target_path;
    return res;
}

}  // namespace extensa::setup::detail
