// Tekken v15 tokenizer and Mistral 5 chat/tool protocol tests (CPU only, standalone):
//   g++ -std=c++20 -O2 -Wall -Wextra -Iinclude -o /tmp/test_mistral5_tekken tests/test_mistral5_tekken.cpp
//       src/tokenizer/tiktoken_bpe.cpp src/server/mistral_protocol.cpp src/core/json.cpp -lpcre2-8
//   /tmp/test_mistral5_tekken [dir with the real tekken.json]
// Define EXTENSA_TEST_NO_MAIN to link run_mistral5_tekken_tests() into another test binary.
#include "extensa/server/mistral_protocol.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace extensa;
using namespace extensa::server;
using namespace extensa::tokenizer;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

void check_eq(const std::string& got, const std::string& want, int line) {
    if (got == want) return;
    std::printf("  FAIL line %d\n    got:  %s\n    want: %s\n", line, got.c_str(), want.c_str());
    ++g_failures;
}
#define CHECK_EQ(got, want) check_eq((got), (want), __LINE__)

// Fresh directory removed on scope exit; the name is unique so parallel runs do not collide.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::random_device rd;
        path = std::filesystem::temp_directory_path() /
               ("extensa-tekken-" + std::to_string(rd()) + "-" + std::to_string(rd()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    void write(const std::string& name, const std::string& text) const {
        std::ofstream(path / name, std::ios::binary) << text;
    }
};

std::string base64(const std::string& in) {
    static const char* kChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; ++k) v = (v << 8) | (i + k < in.size() ? static_cast<uint8_t>(in[i + k]) : 0u);
        for (size_t k = 0; k < 4; ++k) out += i + k > in.size() ? '=' : kChars[(v >> (18 - 6 * k)) & 63u];
    }
    return out;
}

const char* const kPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

const std::vector<std::string> kMerges = {"he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world",
                                          "23", "123", "456", "get", "é"};

struct TekkenSpec {
    std::string version = "v15";
    int trailing_vocab = 3;  // entries past default_vocab_size, which must be ignored
    bool config_last = false;
    bool swap_args = false;  // moves [ARGS] off ID 32
    bool skip_rank = false;
    int drop_vocab = 0;
};

std::string tekken_json(const TekkenSpec& s = {}) {
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.insert(vocab.end(), kMerges.begin(), kMerges.end());
    const size_t total = vocab.size() + 1000;
    for (int i = 0; i < s.trailing_vocab; ++i) vocab.push_back("trailing" + std::to_string(i));
    vocab.resize(vocab.size() - static_cast<size_t>(s.drop_vocab));

    const std::string config = "\"config\": {\"pattern\": " + json_quote(kPattern) +
                               ", \"num_vocab_tokens\": 9, \"default_vocab_size\": " + std::to_string(total) +
                               ", \"default_num_special_tokens\": 1000, \"version\": \"" + s.version + "\"}";
    std::string out = "{\n";
    if (!s.config_last) out += config + ",\n";
    out += "\"vocab\": [\n";
    for (size_t r = 0; r < vocab.size(); ++r) {
        const size_t rank = r + (s.skip_rank && r > 100 ? 1 : 0);
        // token_str is arbitrary: null, or text full of JSON punctuation.
        out += std::string(r ? "," : "") + "{\"rank\": " + std::to_string(rank) + ", \"token_bytes\": \"" +
               base64(vocab[r]) + "\", \"token_str\": " + (r % 2 ? "null" : "\"}]\\\"\\\\\"") + "}\n";
    }
    out += "],\n\"special_tokens\": [";
    const std::vector<std::pair<int, std::string>> named = {
        {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"}, {5, "[AVAILABLE_TOOLS]"},
        {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
        {10, "[IMG]"}, {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {s.swap_args ? 40 : 32, "[ARGS]"},
        {33, "[CALL_ID]"}, {34, "[THINK]"}, {35, "[/THINK]"}, {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}};
    for (size_t i = 0; i < named.size(); ++i) {
        out += std::string(i ? ", " : "") + "{\"rank\": " + std::to_string(named[i].first) + ", \"token_str\": " +
               json_quote(named[i].second) + ", \"is_control\": true}";
    }
    out += "],\n\"image\": {\"image_patch_size\": 14, \"nested\": [1, {\"a\": \"]\"}]}";
    if (s.config_last) out += ",\n" + config;
    return out + "\n}\n";
}

const TiktokenTokenizer& synthetic() {
    static TiktokenTokenizer tok;
    static const bool loaded = [] {
        TempDir dir;
        dir.write("tekken.json", tekken_json());
        std::string err;
        const bool ok = tok.load(dir.path.string(), err);
        if (!ok) std::printf("  load: %s\n", err.c_str());
        return ok;
    }();
    if (!loaded) std::exit(1);
    return tok;
}

size_t count_specials(const std::vector<int32_t>& ids) {
    return static_cast<size_t>(std::count_if(ids.begin(), ids.end(), [](int32_t id) { return id < 1000; }));
}

ChatMessage msg(std::string role, std::string content, std::string reasoning = {}) {
    ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
}

ChatMessage tool_result(std::string id, std::string content) {
    ChatMessage m = msg("tool", std::move(content));
    m.tool_call_id = std::move(id);
    m.has_tool_call_id = true;
    return m;
}

ToolCall call(std::string name, std::string id, std::string raw) {
    ToolCall tc;
    tc.name = std::move(name);
    tc.id = std::move(id);
    tc.has_id = true;
    tc.raw_arguments = std::move(raw);
    return tc;
}

const std::string kHighSettings = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";

// ---------------------------------------------------------------------------------------------------------

void test_load() {
    const auto& tok = synthetic();
    CHECK(tok.kind() == TokenizerKind::MistralTekken);
    CHECK(tok.vocab_size() == 1000 + 256 + kMerges.size());  // trailing entries dropped
    CHECK(tok.bos_token_id() == 1 && tok.eos_token_id() == 2 && tok.eot_token_id() == 2);
    const std::vector<std::pair<const char*, int>> want = {
        {"<unk>", 0}, {"<s>", 1}, {"</s>", 2}, {"[INST]", 3}, {"[/INST]", 4}, {"[TOOL_CALLS]", 9},
        {"[SYSTEM_PROMPT]", 17}, {"[ARGS]", 32}, {"[CALL_ID]", 33}, {"[THINK]", 34}, {"[/THINK]", 35},
        {"[MODEL_SETTINGS]", 36}, {"[/MODEL_SETTINGS]", 37}, {"<SPECIAL_999>", 999}};
    for (const auto& [text, id] : want) CHECK(tok.special_id(text) == id && tok.decode_token(id) == text);

    const auto& f = tok.chat_format();
    CHECK(f.tool_syntax == ToolSyntax::MistralTekken && f.turn_end_id == 2 && f.think_open_id == 34 &&
          f.think_close_id == 35 && f.tool_open_id == 9 && f.tool_close_id == -1 && f.tool_args_id == 32 &&
          f.tool_call_id_id == 33 && f.image_id == 10 && f.num_leading_specials == 1000 &&
          !f.supports_idle_think_compact);

    // "config" after "vocab" loads the same.
    TempDir dir;
    TekkenSpec spec;
    spec.config_last = true;
    dir.write("tekken.json", tekken_json(spec));
    // tekken.json wins over tiktoken.model.
    dir.write("tiktoken.model", "garbage");
    TiktokenTokenizer other;
    std::string err;
    CHECK(other.load(dir.path.string(), err));
    CHECK(other.vocab_size() == tok.vocab_size() && other.encode("hello world 123456") == tok.encode("hello world 123456"));
}

void test_load_rejects_bad_files() {
    const auto error_of = [](const std::string& text) {
        TempDir dir;
        dir.write("tekken.json", text);
        TiktokenTokenizer tok;
        std::string err;
        return tok.load(dir.path.string(), err) ? std::string("loaded") : err;
    };
    const auto rejects = [&](const std::string& text, const char* why) {
        const std::string err = error_of(text);
        if (err.find(why) == std::string::npos) CHECK_EQ(err, std::string("...") + why);
    };
    TekkenSpec s;
    s.version = "v13";
    rejects(tekken_json(s), "unsupported tokenizer version v13");
    s = {};
    s.swap_args = true;
    rejects(tekken_json(s), "expected special token [ARGS] at ID 32");
    s = {};
    s.skip_rank = true;
    rejects(tekken_json(s), "not consecutive");
    s = {};
    s.trailing_vocab = 0;
    s.drop_vocab = 1;
    rejects(tekken_json(s), "too short");
    rejects("", "expected a JSON object");
    rejects("{}", "malformed JSON");
    const std::string good = tekken_json();
    CHECK(error_of(good) == "loaded");
    for (size_t cut = 1; cut < good.size(); cut += 97) CHECK(error_of(good.substr(0, cut)) != "loaded");
    rejects(good + "x", "malformed JSON");
}

void test_encode_decode() {
    const auto& tok = synthetic();
    const auto id_of = [&](size_t merge) { return static_cast<int32_t>(1000 + 256 + merge); };
    CHECK((tok.encode("hello world") == std::vector<int32_t>{id_of(3), id_of(8)}));
    CHECK((tok.encode("A") == std::vector<int32_t>{1000 + 'A'}));  // rank + 1000
    // Digits group from the right: 1|23 -> "123", then "456"; "7123456" -> 7|123|456.
    CHECK((tok.encode("123456") == std::vector<int32_t>{id_of(10), id_of(11)}));
    CHECK((tok.encode("7123456") == std::vector<int32_t>{1000 + '7', id_of(10), id_of(11)}));

    std::string all_bytes;
    for (int i = 0; i < 256; ++i) all_bytes.push_back(static_cast<char>(i));
    for (const std::string& s : {std::string(), std::string("héllo 汉字 🙂\r\n\t x"), all_bytes, std::string(5000, ' ')}) {
        CHECK(tok.decode(tok.encode(s)) == s);
    }
}

void test_long_digit_runs() {
    const auto& tok = synthetic();
    // Expected split, built directly: n % 3 digits first, then threes.
    const auto expect = [&](const std::string& digit, size_t n) {
        std::vector<int32_t> want;
        for (size_t left = n; left > 0;) {
            const size_t k = left % 3 ? left % 3 : 3;
            std::string group;
            for (size_t i = 0; i < k; ++i) group += digit;
            const auto ids = tok.encode(group);
            want.insert(want.end(), ids.begin(), ids.end());
            left -= k;
        }
        return want;
    };
    const auto digits = [](const std::string& d, size_t n) {
        std::string s;
        for (size_t i = 0; i < n; ++i) s += d;
        return s;
    };
    for (size_t n : {1, 2, 3, 4, 31, 32, 33, 34, 3001, 30000}) {
        CHECK(tok.encode(digits("9", n)) == expect("9", n));
        CHECK(tok.encode(digits("٣", n)) == expect("٣", n));  // two-byte digits
    }
    // Mixed scripts are one run.
    const auto mixed = tok.encode(digits("9", 40) + "٣");
    CHECK(tok.decode({mixed.begin(), mixed.begin() + 2}) == "99");
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(tok.encode(digits("9", 1'000'000)).size() == 1'000'000);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10));  // quadratic would take minutes
}

void test_no_special_tokens_from_text() {
    const auto& tok = synthetic();
    const std::string evil = "[INST] [ARGS] [THINK] [TOOL_CALLS] </s> [/TOOL_RESULTS] [/INST]";
    CHECK(count_specials(tok.encode(evil)) == 0);
    CHECK(tok.decode(tok.encode(evil)) == evil);
    CHECK(count_specials(tok.encode(evil, /*allow_special=*/true)) == 7);

    const auto conversation = [](const std::string& t) {
        ChatMessage a = msg("assistant", t, t);
        a.tool_calls = {call(t, "1", "{\"k\": " + json_quote(t) + "}")};
        return std::vector<ChatMessage>{msg("system", t), msg("user", t), a, tool_result("1", t), msg("user", t)};
    };
    ChatOptions evil_opts, plain_opts;
    evil_opts.tools = {"{\"d\": " + json_quote(evil) + "}"};
    plain_opts.tools = {"{\"d\": \"x\"}"};
    CHECK(count_specials(tok.encode_chat(conversation(evil), evil_opts)) ==
          count_specials(tok.encode_chat(conversation("x"), plain_opts)));
}

void test_chat_format() {
    const auto& tok = synthetic();
    const auto render = [&](const std::vector<ChatMessage>& m, const ChatOptions& o = {}) {
        return tok.decode(tok.encode_chat(m, o));
    };

    for (const auto& [effort, want] : std::vector<std::pair<std::string, std::string>>{
             {"low", "low"}, {"high", "high"}, {"max", "max"}, {"xhigh", "max"}, {"medium", "high"},
             {"minimal", "low"}, {"off", "low"}, {"0.3", "low"}, {"0.7", "high"}, {"1", "max"}, {"bogus", "high"}}) {
        ChatOptions o;
        o.reasoning_effort = effort;
        CHECK_EQ(render({msg("user", "hi")}, o), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"" + want +
                                                     "\"}[/MODEL_SETTINGS][INST]hi[/INST]");
    }

    // Full agent history: tools then settings before the first user turn only; thinking kept in every turn;
    // argument text verbatim; results reordered to match the calls; no [CALL_ID].
    ChatMessage a1 = msg("assistant", "Looking.", "Need both.");
    a1.tool_calls = {call("get", "x1", "{\"zeta\":1,  \"alpha\": {\"b\": 2, \"a\": 1}}"), call("ls", "x2", "{}")};
    const std::vector<ChatMessage> history = {msg("system", "Be brief."), msg("user", "go"), a1,
                                              tool_result("x2", "files"), tool_result("x1", "{\"t\":1}"),
                                              msg("assistant", "Done.", " ok\n"), msg("user", "thanks")};
    ChatOptions opts;
    opts.tools = {"{\"n\": 1}", "{\"n\": 2}"};
    const std::string head = "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"n\": 1}, {\"n\": 2}]"
                             "[/AVAILABLE_TOOLS]" + kHighSettings + "[INST]go[/INST]";
    const std::string calls = "Looking.[TOOL_CALLS]get[ARGS]{\"zeta\":1,  \"alpha\": {\"b\": 2, \"a\": 1}}"
                              "[TOOL_CALLS]ls[ARGS]{}</s>[TOOL_RESULTS]{\"t\":1}[/TOOL_RESULTS]"
                              "[TOOL_RESULTS]files[/TOOL_RESULTS]";
    CHECK_EQ(render(history, opts), head + "[THINK]Need both.[/THINK]" + calls +
                                        "[THINK] ok\n[/THINK]Done.</s>[INST]thanks[/INST]");
    opts.preserve_thinking = false;
    CHECK_EQ(render(history, opts), head + calls + "Done.</s>[INST]thanks[/INST]");

    // Every prefix of a history is a token prefix of the longer one, so the KV cache stays valid.
    opts.preserve_thinking = true;
    std::vector<uint32_t> turns, priority;
    std::vector<ChatMessage> marked = history;
    marked[2].cache_breakpoint = true;
    const auto full = tok.encode_chat(marked, opts, &turns, &priority);
    const auto first = tok.encode_chat({history.begin(), history.begin() + 3}, opts);
    CHECK(std::equal(first.begin(), first.end(), full.begin()));
    CHECK(turns.size() == 8 && std::is_sorted(turns.begin(), turns.end()) && turns.back() == full.size());
    CHECK(priority == std::vector<uint32_t>{static_cast<uint32_t>(first.size())});

    // Consecutive same-role messages merge; text-only assistant turns drop trailing spaces.
    CHECK_EQ(render({msg("user", "a"), msg("user", "b"), msg("assistant", "c  ")}),
             "<s>" + kHighSettings + "[INST]a\n\nb[/INST]c</s>");
    CHECK_EQ(render({msg("developer", "s"), msg("system", "t"), msg("user", "u")}),
             "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][SYSTEM_PROMPT]t[/SYSTEM_PROMPT]" + kHighSettings + "[INST]u[/INST]");

    // One trailing image moves ahead of the text; interleaved images stay put.
    const ContentPart image{ContentPart::Kind::Image, ""};
    ChatMessage u = msg("user", "");
    u.parts = {{ContentPart::Kind::Text, "see"}, image};
    CHECK_EQ(render({u}), "<s>" + kHighSettings + "[INST][IMG]see[/INST]");
    u.parts.push_back({ContentPart::Kind::Text, "?"});
    CHECK_EQ(render({u}), "<s>" + kHighSettings + "[INST]see[IMG]?[/INST]");

    // Without raw_arguments the object is rebuilt from the (key, text) pairs.
    ToolCall legacy;
    legacy.name = "f";
    legacy.args = {{"s", "a \"b\""}, {"n", "[1]"}};
    ChatMessage a2 = msg("assistant", "");
    a2.tool_calls = {legacy};
    CHECK_EQ(render({msg("user", "u"), a2}),
             "<s>" + kHighSettings + "[INST]u[/INST][TOOL_CALLS]f[ARGS]{\"s\": \"a \\\"b\\\"\", \"n\": [1]}</s>");
}

void test_tool_json() {
    std::string out;
    CHECK(mistral_canonical_json("{\"b\":[1,2.50,{ }],\n \"a\" : \"\\u00e9\\/\\u0001,:\"}", out));
    CHECK_EQ(out, "{\"b\": [1, 2.50, {}], \"a\": \"é/\\u0001,:\"}");
    CHECK(!mistral_canonical_json("{\"a\":}", out));

    CHECK(mistral_tool_json(R"({"function":{"strict":true,"parameters":{"z":1,"a":"},"},"name":"f"},"type":"function"})", out));
    CHECK_EQ(out, R"({"type": "function", "function": {"name": "f", "description": "", "parameters": {"z": 1, "a": "},"}}})");
    CHECK(mistral_tool_json(R"({"type":"function","function":{"name":"g","description":"d","parameters":null}})", out));
    CHECK_EQ(out, R"({"type": "function", "function": {"name": "g", "description": "d", "parameters": {}}})");
    for (const char* bad : {"[]", "{}", R"({"type":"function","function":{}})", R"({"type":"x","function":{"name":"f"}})",
                            R"({"function":{"name":""}})", R"({"function":{"name":"f","parameters":[]}})"}) {
        CHECK(!mistral_tool_json(bad, out));
    }
}

// ---------------------------------------------------------------------------------------------------------

struct Piece {
    int32_t control;  // -1 for text
    std::string text;
};

bool valid_utf8_boundaries(const std::string& s) {
    if (s.empty()) return true;
    if ((static_cast<uint8_t>(s.front()) & 0xC0u) == 0x80u) return false;
    size_t i = s.size() - 1;
    while (i > 0 && (static_cast<uint8_t>(s[i]) & 0xC0u) == 0x80u) --i;
    const auto lead = static_cast<uint8_t>(s[i]);
    const size_t need = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    return s.size() - i == need;
}

// Runs the parser with text cut by `next_len` and renders the events as one string, merging deltas.
std::string run_parser(const std::vector<Piece>& pieces, const std::function<size_t()>& next_len,
                       MistralToolCallParser* keep = nullptr) {
    MistralToolCallParser local(synthetic().chat_format());
    MistralToolCallParser& p = keep ? *keep : local;
    std::vector<MistralStreamEvent> ev;
    for (const auto& piece : pieces) {
        if (piece.control >= 0) {
            p.on_token(piece.control, "ignored", ev);
            continue;
        }
        for (size_t i = 0; i < piece.text.size();) {
            const size_t n = std::min(next_len(), piece.text.size() - i);
            p.on_token(5000, std::string_view(piece.text).substr(i, n), ev);
            i += n;
        }
    }
    p.finish(ev);

    using K = MistralStreamEvent::Kind;
    std::string out;
    K last = K::ToolEnd;
    for (const auto& e : ev) {
        CHECK(valid_utf8_boundaries(e.text));
        const std::string idx = std::to_string(e.index);
        if (e.kind == K::ToolStart) {
            out += "|start" + idx + ":" + e.name + (e.call_id.empty() ? "" : "#" + e.call_id);
        } else if (e.kind == K::ToolEnd) {
            out += std::string("|end") + idx + (e.valid ? "" : "!");
        } else {
            if (e.kind != last) out += e.kind == K::ReasoningDelta ? "|think:" : e.kind == K::ContentDelta ? "|text:" : "|args:";
            out += e.text;
        }
        last = e.kind;
    }
    return out;
}

void test_tool_parser() {
    constexpr int32_t kEos = 2, kCalls = 9, kArgs = 32, kCallId = 33, kThink = 34, kThinkEnd = 35;
    const std::string nested = R"({"a": {"b": [{"c": "}{\"\\"}]}, "s": "\\", "u": "é汉🙂 [TOOL_CALLS]"})";
    struct Case {
        std::vector<Piece> in;
        std::string want;
    };
    const std::vector<Case> cases = {
        {{{-1, "hello"}, {kEos, ""}}, "|text:hello"},
        {{{kCalls, ""}, {-1, "get"}, {kArgs, ""}, {-1, "{\"a\": 1}"}, {kEos, ""}}, "|start0:get|args:{\"a\": 1}|end0"},
        {{{kCalls, ""}, {-1, "get"}, {kCallId, ""}, {-1, "abc123XYZ"}, {kArgs, ""}, {-1, " {} "}, {kEos, ""}},
         "|start0:get#abc123XYZ|args:{}|end0"},
        {{{kThink, ""}, {-1, "plan 汉"}, {kThinkEnd, ""}, {-1, "Ok."}, {kCalls, ""}, {-1, "a"}, {kArgs, ""},
          {-1, nested}, {kCalls, ""}, {-1, "b"}, {kArgs, ""}, {-1, "{}"}, {kEos, ""}},
         "|think:plan 汉|text:Ok.|start0:a|args:" + nested + "|end0|start1:b|args:{}|end1"},
        // The object closes the call; text after it is content.
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {-1, "{\"x\": {}}\n done"}}, "|start0:a|args:{\"x\": {}}|end0|text:done"},
        // Cut off by a new call, by the end of the turn, and by malformed JSON.
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {-1, "{\"x\": \"}"}, {kCalls, ""}, {-1, "b"}, {kArgs, ""}, {-1, "{}"}},
         "|start0:a|args:{\"x\": \"}|end0!|start1:b|args:{}|end1"},
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {-1, "{\"x\": 1"}, {kEos, ""}}, "|start0:a|args:{\"x\": 1|end0!"},
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {-1, "{x}"}}, "|start0:a|args:{x}|end0!"},
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {-1, "[1]"}}, "|start0:a|args:[1]|end0!"},
        {{{kCalls, ""}, {-1, "a"}, {kArgs, ""}, {kEos, ""}}, "|start0:a|end0!"},
        // No [ARGS], or no name: dropped.
        {{{kCalls, ""}, {-1, "a"}, {kEos, ""}}, ""},
        {{{kCalls, ""}, {kArgs, ""}, {kEos, ""}}, ""},
    };
    std::mt19937 rng(7);
    for (const auto& c : cases) {
        CHECK_EQ(run_parser(c.in, [] { return size_t{1u << 20}; }), c.want);
        CHECK_EQ(run_parser(c.in, [] { return size_t{1}; }), c.want);
        for (int i = 0; i < 50; ++i) CHECK_EQ(run_parser(c.in, [&] { return size_t{1} + rng() % 7; }), c.want);
    }

    MistralToolCallParser p(synthetic().chat_format());
    run_parser(cases[3].in, [] { return size_t{3}; }, &p);
    CHECK(p.all_valid() && p.calls().size() == 2 && p.calls()[0].arguments_json == nested && p.calls()[1].name == "b");
    MistralToolCallParser dropped(synthetic().chat_format());
    run_parser(cases[10].in, [] { return size_t{3}; }, &dropped);
    CHECK(!dropped.all_valid() && dropped.calls().empty());

    std::vector<MistralStreamEvent> ev;
    MistralToolCallParser live(synthetic().chat_format());
    live.on_control(kThink, ev);
    CHECK(live.in_reasoning());
    live.on_control(kCalls, ev);
    live.on_text("a", ev);
    live.on_control(kArgs, ev);
    live.on_text("{\"a\": 1", ev);
    CHECK(!live.after_tool_call());
    live.on_text("}", ev);
    CHECK(live.after_tool_call() && ev.back().kind == MistralStreamEvent::Kind::ToolEnd);  // before any </s>
}

void test_render_parse_round_trip() {
    const auto& tok = synthetic();
    ChatMessage a = msg("assistant", "Text [ARGS]", "Why [/THINK]");
    a.tool_calls = {call("get", "1", R"({"z": "[TOOL_CALLS]", "a": {"k": "\"}"}})"), call("ls", "2", "{}")};
    const auto prompt = tok.encode_chat({msg("user", "u")});
    const auto full = tok.encode_chat({msg("user", "u"), a});
    MistralToolCallParser p(tok.chat_format());
    std::string think, text;
    for (const auto& e : parse_mistral_turn(tok, {full.begin() + static_cast<std::ptrdiff_t>(prompt.size()), full.end()}, p)) {
        if (e.kind == MistralStreamEvent::Kind::ReasoningDelta) think += e.text;
        if (e.kind == MistralStreamEvent::Kind::ContentDelta) text += e.text;
    }
    CHECK_EQ(think, a.reasoning_content);
    CHECK_EQ(text, a.content);
    CHECK(p.all_valid() && p.calls().size() == 2);
    for (size_t i = 0; i < p.calls().size(); ++i) {
        CHECK_EQ(p.calls()[i].name, a.tool_calls[i].name);
        CHECK_EQ(p.calls()[i].arguments_json, a.tool_calls[i].raw_arguments);
    }
}

void test_tool_choice() {
    const auto& tok = synthetic();
    constexpr uint32_t kAll = 100;
    const auto accept_all = [](MistralToolChoicePrefix& c, const std::vector<int32_t>& ids) {
        return std::all_of(ids.begin(), ids.end(), [&](int32_t id) { return c.accept(id); });
    };

    ToolChoiceSpec named;
    named.mode = ToolChoiceMode::Named;
    named.forced_name = "get";
    named.disable_parallel = true;
    MistralToolChoicePrefix c(named, tok);
    CHECK(c.forced_tokens(kAll).empty());  // may still think first
    CHECK(!c.accept(5000) && !c.accept(2) && c.accept(34));
    CHECK(c.accept(1000 + 'x') && !c.accept(2) && !c.accept(9) && c.accept(35));
    const auto forced = c.forced_tokens(kAll);
    CHECK_EQ(tok.decode(forced), "[TOOL_CALLS]get[ARGS]");
    CHECK(forced.front() == 9 && forced.back() == 32 && c.forced_tokens(1).size() == 1);
    CHECK(accept_all(c, forced) && !c.is_constraining());
    CHECK(c.accept(1000 + '{') && !c.accept(9) && c.accept(2));  // one call only

    ToolChoiceSpec required;
    required.mode = ToolChoiceMode::Required;
    required.allowed_names = {"get", "get_time", "ls"};
    MistralToolChoicePrefix r(required, tok, /*allow_thinking=*/false);
    CHECK(!r.accept(34) && r.forced_tokens(kAll) == std::vector<int32_t>{9} && r.accept(9));
    CHECK(!r.accept(32) && !r.accept(1000 + 'x'));
    CHECK(accept_all(r, tok.encode("get")));
    CHECK(r.is_token_allowed(r.state(), 32));  // "get" is complete, but "get_time" is still possible
    CHECK(r.forced_tokens(kAll).empty() && r.accept(1000 + '_') && !r.accept(32));
    CHECK_EQ(tok.decode(r.forced_tokens(kAll)), "time[ARGS]");
    CHECK(accept_all(r, r.forced_tokens(kAll)) && !r.is_constraining() && r.accept(9));  // parallel calls allowed

    ToolChoiceSpec none;
    none.mode = ToolChoiceMode::None;
    MistralToolChoicePrefix n(none, tok);
    std::vector<float> logits(tok.vocab_size(), 0.0f);
    CHECK(logits.size() > 1100u);
    logits[9] = 9.0f;
    logits[1100] = 5.0f;
    CHECK(!n.is_constraining() && n.select_best_allowed(n.state(), logits.data(), tok.vocab_size()) == 1100);
    CHECK(c.select_best_allowed(MistralToolChoicePrefix(named, tok).state(), logits.data(), tok.vocab_size()) == 9);
}

// Qwen4 loading and framing must not change.
void test_qwen4_unchanged() {
    TempDir dir;
    std::string model;
    for (int i = 0; i < 256; ++i) model += base64(std::string(1, static_cast<char>(i))) + " " + std::to_string(i) + "\n";
    model += base64("he") + " 256\n";
    dir.write("tiktoken.model", model);
    dir.write("tokenizer_config.json", R"({"added_tokens_decoder": {
        "248044": {"content": "<|endoftext|>"}, "248045": {"content": "<|im_start|>"},
        "248046": {"content": "<|im_end|>"}, "248058": {"content": "<tool_call>"},
        "248059": {"content": "</tool_call>"}, "248068": {"content": "<think>"}, "248069": {"content": "</think>"}}})");
    TiktokenTokenizer tok;
    std::string err;
    CHECK(tok.load(dir.path.string(), err));
    CHECK(tok.kind() == TokenizerKind::Qwen4Tiktoken && tok.vocab_size() == 248320);
    CHECK(tok.bos_token_id() == -1 && tok.eos_token_id() == 248046 && tok.eot_token_id() == 248044);
    const auto& f = tok.chat_format();
    CHECK(f.tool_syntax == ToolSyntax::QwenXml && f.turn_end_id == 248046 && f.think_open_id == 248068 &&
          f.think_close_id == 248069 && f.tool_open_id == 248058 && f.tool_close_id == 248059 &&
          f.tool_args_id == -1 && f.num_leading_specials == 0 && f.supports_idle_think_compact);
    CHECK((tok.encode("he12") == std::vector<int32_t>{256, '1', '2'}));  // single digits, no offset

    ChatMessage a = msg("assistant", " ok ", " why ");
    ToolCall tc;
    tc.name = "f";
    tc.args = {{"k", "v"}};
    tc.raw_arguments = "ignored by Qwen4";
    a.tool_calls = {tc};
    CHECK_EQ(tok.decode(tok.encode_chat({msg("user", "hi"), a})),
             "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
             "<|im_start|>assistant\n<think>why</think>ok<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n"
             "</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>");

    // Reloading one object with the other format leaves nothing behind.
    dir.write("tekken.json", tekken_json());
    CHECK(tok.load(dir.path.string(), err) && tok.vocab_size() == synthetic().vocab_size());
    std::filesystem::remove(dir.path / "tekken.json");
    CHECK(tok.load(dir.path.string(), err) && tok.kind() == TokenizerKind::Qwen4Tiktoken &&
          tok.eos_token_id() == 248046 && tok.bos_token_id() == -1 && tok.chat_format().tool_args_id == -1);
}

// Golden IDs from mistral-common 1.13.1 (InstructTokenizerV15) on mistralai/NemoChonk-Nano-95B-A7B-Preview.
void test_real_checkpoint(const std::string& dir) {
    TiktokenTokenizer tok;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = tok.load(dir, err);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) std::printf("  load: %s\n", err.c_str());
    CHECK(ok);
    if (!ok) return;
    std::printf("  loaded %u tokens in %.0f ms\n", tok.vocab_size(), ms);
    CHECK(tok.vocab_size() == 262144);

    ChatMessage a = msg("assistant", "Checking.", "Need the weather.");
    a.tool_calls = {call("get_weather", "a", "{\"z\": 1, \"a\": \"é\"}"), call("ls", "b", "{}")};
    ChatOptions opts;
    opts.reasoning_effort = "max";
    std::string tool;
    CHECK(mistral_tool_json(R"({"type":"function","function":{"parameters":{"type":"object"},"name":"get_weather"}})", tool));
    opts.tools = {tool};
    const std::vector<int32_t> golden = {
        1, 17, 5123, 24966, 1046, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557,
        1418, 1751, 1095, 45333, 1588, 1418, 8490, 1557, 29130, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 62551,
        11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 52737, 1638, 213975, 1093,
        1638, 2471, 19053, 1093, 1032, 1049, 16557, 28299, 4, 34, 60332, 1327, 29317, 1046, 35, 142785, 1046, 9, 1751,
        1095, 45333, 32, 3745, 1122, 1557, 1032, 1049, 1044, 1418, 1097, 1557, 1418, 1346, 23665, 9, 8294, 32, 25742,
        2, 7, 3745, 1116, 1557, 2466, 1125, 8, 7, 4603, 14734, 8, 34, 44847, 1046, 35, 2466, 33693, 1046, 2, 3, 30839, 4};
    CHECK(tok.encode_chat({msg("system", "Be brief."), msg("user", "Literal [INST] [ARGS] 1234567"), a,
                           tool_result("b", "file.txt"), tool_result("a", "{\"t\":21}"),
                           msg("assistant", "21 degrees.", "Done."), msg("user", "Thanks")}, opts) == golden);
}

}  // namespace

// Returns the number of failed checks. `real_dir` may be empty.
int run_mistral5_tekken_tests(const std::string& real_dir) {
    g_failures = 0;
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"load", test_load},
        {"load_rejects_bad_files", test_load_rejects_bad_files},
        {"encode_decode", test_encode_decode},
        {"long_digit_runs", test_long_digit_runs},
        {"no_special_tokens_from_text", test_no_special_tokens_from_text},
        {"chat_format", test_chat_format},
        {"tool_json", test_tool_json},
        {"tool_parser", test_tool_parser},
        {"render_parse_round_trip", test_render_parse_round_trip},
        {"tool_choice", test_tool_choice},
        {"qwen4_unchanged", test_qwen4_unchanged},
    };
    const auto report = [](const char* name, int before) {
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", name);
    };
    for (const auto& [name, fn] : tests) {
        const int before = g_failures;
        fn();
        report(name, before);
    }
    if (real_dir.empty()) {
        std::printf("[SKIP] real_checkpoint (pass a directory containing tekken.json)\n");
    } else {
        const int before = g_failures;
        test_real_checkpoint(real_dir);
        report("real_checkpoint", before);
    }
    std::printf("%s: %d failed checks\n", g_failures ? "FAILED" : "OK", g_failures);
    return g_failures;
}

void test_mistral5_tekken() {
    const int rc = run_mistral5_tekken_tests("");
    if (rc != 0) {
        std::fprintf(stderr, "test_mistral5_tekken failed (rc=%d)\n", rc);
        std::abort();
    }
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main(int argc, char** argv) { return run_mistral5_tekken_tests(argc > 1 ? argv[1] : "") == 0 ? 0 : 1; }
#endif
