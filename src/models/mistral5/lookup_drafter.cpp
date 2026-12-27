#include "extensa/models/mistral5/lookup_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace extensa::models::mistral5 {
namespace {

size_t pow2_at_least(size_t n) {
  size_t p = 64;
  while (p < n) p <<= 1;
  return p;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_hex(char c) {
  return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
int hex_val(char c) {
  if (is_digit(c)) return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return c - 'A' + 10;
}
bool is_ws(char c) { return c == ' ' || c == '\t'; }

// One parsed field of a delimited-row item: either a verbatim text run or a numeric run
// (decimal / 0x-hex, optional sign, optional zero padding).
struct Field {
  bool numeric{false};
  size_t begin{0};  // byte range within the item body
  size_t end{0};
  int64_t value{0};
  int width{0};       // digit count (excluding sign and 0x prefix)
  bool hex{false};
  bool upper{false};   // hex digit case
  bool upper_x{false}; // 0X vs 0x prefix case
  bool pad{false};      // original run had leading zeros -> keep width when formatting
};

constexpr size_t kMaxFields = 24;

// Length of the numeric run starting at s[0], or 0 when s[0] does not start a number.
size_t scan_number(std::string_view s, Field& f) {
  size_t i = 0;
  bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
    if (i + 1 < s.size() && is_digit(s[i + 1])) {
      neg = s[i] == '-';
      ++i;
    } else {
      return 0;
    }
  }
  size_t digits_begin = i;
  f.hex = false;
  f.upper = false;
  f.upper_x = false;
  if (i + 2 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X') && is_hex(s[i + 2])) {
    f.hex = true;
    f.upper_x = s[i + 1] == 'X';
    i += 2;
    digits_begin = i;
    while (i < s.size() && is_hex(s[i])) ++i;
    for (size_t k = digits_begin; k < i; ++k) {
      if (s[k] >= 'A' && s[k] <= 'F') { f.upper = true; break; }
    }
  } else {
    if (i >= s.size() || !is_digit(s[i])) return 0;
    while (i < s.size() && is_digit(s[i])) ++i;
  }
  const size_t digits = i - digits_begin;
  if (digits == 0 || digits > 18) return 0;  // avoid int64 overflow
  f.width = static_cast<int>(digits);
  f.pad = digits > 1 && s[digits_begin] == '0';
  int64_t value = 0;
  if (f.hex) {
    for (size_t k = digits_begin; k < i; ++k) value = value * 16 + hex_val(s[k]);
  } else {
    for (size_t k = digits_begin; k < i; ++k) value = value * 10 + (s[k] - '0');
  }
  f.value = neg ? -value : value;
  return i;
}

// Splits an item body into alternating text / numeric fields. Returns the field count.
size_t parse_fields(std::string_view body, Field* fields, size_t max_fields) {
  size_t n = 0;
  size_t i = 0;
  while (i < body.size() && n < max_fields) {
    Field f;
    const size_t num_len = scan_number(body.substr(i), f);
    if (num_len > 0) {
      f.numeric = true;
      f.begin = i;
      f.end = i + num_len;
      fields[n++] = f;
      i += num_len;
    } else {
      size_t j = i + 1;
      while (j < body.size()) {
        Field probe;
        if (scan_number(body.substr(j), probe) > 0) break;
        ++j;
      }
      Field f2;
      f2.numeric = false;
      f2.begin = i;
      f2.end = j;
      fields[n++] = f2;
      i = j;
    }
  }
  return n;
}

// Appends the textual form of value, formatted like the prototype field (hex, case, padding).
void format_number(int64_t value, const Field& proto, std::string& out) {
  const bool neg = value < 0;
  uint64_t mag = neg ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
  char buf[24];
  int len = 0;
  if (proto.hex) {
    const char* digits = proto.upper ? "0123456789ABCDEF" : "0123456789abcdef";
    do {
      buf[len++] = digits[mag & 0xFull];
      mag >>= 4;
    } while (mag);
    if (proto.pad) while (len < proto.width) buf[len++] = '0';
    if (neg) out += '-';
    out += proto.upper_x ? "0X" : "0x";
    for (int k = len - 1; k >= 0; --k) out += buf[k];
  } else {
    do {
      buf[len++] = static_cast<char>('0' + (mag % 10));
      mag /= 10;
    } while (mag);
    if (proto.pad) while (len < proto.width) buf[len++] = '0';
    if (neg) out += '-';
    for (int k = len - 1; k >= 0; --k) out += buf[k];
  }
}

}  // namespace

LookupDrafter::LookupDrafter(size_t ring_capacity, size_t table_capacity) {
  const size_t rc = pow2_at_least(ring_capacity);
  const size_t tc = pow2_at_least(table_capacity);
  ring_.resize(rc);
  mask_ = rc - 1;
  table_.resize(tc);
  table_mask_ = tc - 1;
  text_.reserve(4096);
  pred_text_.reserve(4096);
  expected_.reserve(4096);
  tok_off_.reserve(256);
  enc_scratch_.reserve(8192);
  reset();
}

void LookupDrafter::reset() {
  fed_ = 0;
  count_ = 0;
  ring_start_ = 0;
  roll_.fill(0);
  std::memset(table_.data(), 0xFF, table_.size() * sizeof(Entry));  // q0 = q1 = kInvalidPos
  level_ = 0;
  ok_streak_ = 0;
  fail_streak_ = 0;
  ema_[0] = ema_[1] = ema_[2] = ema_[3] = 0.25f;
  min_match_ = 4;
  cycle_min_evidence_ = 6;
  table_min_items_ = 3;
}

void LookupDrafter::feed_prompt(const int32_t* tokens, size_t n) {
  reset();
  if (!tokens || n == 0) return;
  const size_t skip = n > ring_.size() ? n - ring_.size() : 0;
  for (size_t i = skip; i < n; ++i) feed_token(tokens[i]);
}

void LookupDrafter::feed_token(int32_t tok) {
  const size_t p = fed_++;
  ring_[p & mask_] = tok;
  if (count_ < ring_.size()) ++count_;
  ring_start_ = fed_ - count_;
  for (int n = 16; n >= 2; --n) roll_[n] = roll_[n - 1] * kHashBase + static_cast<uint32_t>(tok);
  roll_[1] = static_cast<uint32_t>(tok);
  const uint32_t next_pos = static_cast<uint32_t>(fed_);
  for (int n = 3; n <= 16; ++n) {
    if (count_ < static_cast<size_t>(n)) continue;  // n-gram not fully retained yet
    const uint64_t key = mix_key(roll_[n], static_cast<uint32_t>(n));
    Entry& e = table_[static_cast<size_t>(key & table_mask_)];
    if (e.q0 != kInvalidPos && e.key == key) {
      e.q1 = e.q0;
      e.q0 = next_pos;
    } else {
      e.key = key;
      e.q0 = next_pos;
      e.q1 = kInvalidPos;
    }
  }
}

void LookupDrafter::set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                                    std::function<bool(std::string_view, std::vector<int32_t>&)> encode) {
  decode_ = std::move(decode);
  encode_ = std::move(encode);
}

uint64_t LookupDrafter::mix_key(uint64_t h, uint32_t n) {
  h ^= static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 27;
  h *= 0x94D049BB133111EBull;
  h ^= h >> 31;
  return h;
}

int32_t LookupDrafter::at(size_t abs, size_t end, const int32_t* draft_buf) const {
  return abs < end ? ring_[abs & mask_] : draft_buf[abs - end];
}

int LookupDrafter::draft(int max_draft, int32_t* out_tokens, uint8_t* out_strategy) const {
  if (out_strategy) *out_strategy = static_cast<uint8_t>(LookupStrategy::kNone);
  if (!out_tokens || max_draft <= 0 || count_ < 3) return 0;
  const int cap = std::min(max_draft, kMaxDraft);
  const int budget = std::min(cap, kBudget[level_]);
  if (budget <= 0) return 0;

  int best_count = 0;
  int best_score = -1;
  uint8_t best_strategy = 0;

  int score = 0;
  int c = draft_suffix(budget, scratch_a_, score);
  if (c > 0) {
    best_count = c;
    best_score = score;
    best_strategy = static_cast<uint8_t>(LookupStrategy::kSuffix);
  }
  // Cycle detection is cheap, so it always runs and can outrank the suffix match on evidence.
  c = draft_cycle(budget, scratch_b_, score);
  if (c > 0 && (best_count == 0 || score > best_score || (score == best_score && c > best_count))) {
    std::memcpy(scratch_a_, scratch_b_, sizeof(int32_t) * static_cast<size_t>(c));
    best_count = c;
    best_score = score;
    best_strategy = static_cast<uint8_t>(LookupStrategy::kCycle);
  }
  // The table strategy decodes text, so it only runs while the evidence so far is not maximal.
  if (decode_ && encode_ && best_score < kMaxMatch) {
    c = draft_table(budget, scratch_b_, score);
    if (c > 0 && (best_count == 0 || score > best_score || (score == best_score && c > best_count))) {
      std::memcpy(scratch_a_, scratch_b_, sizeof(int32_t) * static_cast<size_t>(c));
      best_count = c;
      best_score = score;
      best_strategy = static_cast<uint8_t>(LookupStrategy::kTable);
    }
  }
  if (best_count > 0) {
    std::memcpy(out_tokens, scratch_a_, sizeof(int32_t) * static_cast<size_t>(best_count));
    if (out_strategy) *out_strategy = best_strategy;
  }
  return best_count;
}

void LookupDrafter::record_outcome(int proposed, int accepted, uint8_t strategy) {
  if (proposed <= 0) return;
  accepted = std::clamp(accepted, 0, proposed);
  const float ratio = static_cast<float>(accepted) / static_cast<float>(proposed);
  if (strategy >= 1 && strategy <= 3) ema_[strategy] = ema_[strategy] * 0.75f + ratio * 0.25f;
  if (accepted == proposed) {
    fail_streak_ = 0;
    min_match_ = std::max(3, min_match_ - 1);
    cycle_min_evidence_ = std::max(4, cycle_min_evidence_ - 2);
    table_min_items_ = std::max(2, table_min_items_ - 1);
    if (++ok_streak_ >= 2 && level_ < 3) {
      ++level_;
      ok_streak_ = 0;
    }
  } else if (accepted == 0) {
    ok_streak_ = 0;
    min_match_ = std::min(min_match_ * 2, 16);
    cycle_min_evidence_ = std::min(cycle_min_evidence_ * 2, 64);
    table_min_items_ = std::min(table_min_items_ + 1, 6);
    if (++fail_streak_ >= 2 && level_ > 0) {
      --level_;
      fail_streak_ = 0;
    }
  } else {
    ok_streak_ = 0;
    fail_streak_ = 0;
    if (ratio < 0.5f) min_match_ = std::min(min_match_ + 2, 16);
  }
}

float LookupDrafter::strategy_ema(uint8_t strategy) const {
  return strategy <= 3 ? ema_[strategy] : 0.0f;
}

// Strategy 1: exact suffix match. Hashes the current tail at every length n = 16..3 (longest
// first), verifies candidates token-by-token, extends the match backwards for confidence, then
// copies what followed the earlier occurrence. Chaining re-looks-up the tail including already
// drafted tokens, so a match that continues into recently generated tokens extends across the
// full budget within one call.
int LookupDrafter::draft_suffix(int budget, int32_t* out, int& score) const {
  score = 0;
  const size_t E = fed_;
  if (count_ < 3 || budget <= 0) return 0;
  size_t V = E;  // virtual end: real context + tokens drafted so far (V == E + k)
  int k = 0;
  int best_m_seen = 0;
  while (k < budget) {
    int best_m = 0;
    size_t best_q = 0;
    const size_t max_n = std::min<size_t>(16, V - ring_start_);
    for (size_t n = max_n; n >= 3; --n) {
      uint64_t h = 0;
      for (size_t i = V - n; i < V; ++i) h = h * kHashBase + static_cast<uint32_t>(at(i, E, out));
      const uint64_t key = mix_key(h, static_cast<uint32_t>(n));
      const Entry& e = table_[static_cast<size_t>(key & table_mask_)];
      if (e.q0 == kInvalidPos || e.key != key) continue;
      for (int wi = 0; wi < 2; ++wi) {
        const uint32_t q = wi == 0 ? e.q0 : e.q1;
        if (q == kInvalidPos || static_cast<size_t>(q) >= V) continue;  // self-match
        if (static_cast<size_t>(q) < ring_start_ + n) continue;         // occurrence evicted
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
          if (at(V - n + i, E, out) != at(static_cast<size_t>(q) - n + i, E, out)) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        size_t m = n;
        while (m < static_cast<size_t>(kMaxMatch) && m + 1 <= V - ring_start_ &&
               m + 1 <= static_cast<size_t>(q) - ring_start_ &&
               at(V - m - 1, E, out) == at(static_cast<size_t>(q) - m - 1, E, out)) {
          ++m;
        }
        if (static_cast<int>(m) > best_m ||
            (static_cast<int>(m) == best_m && static_cast<size_t>(q) > best_q)) {
          best_m = static_cast<int>(m);
          best_q = q;
        }
      }
    }
    if (best_m < min_match_) break;
    best_m_seen = std::max(best_m_seen, best_m);
    const size_t avail = V - best_q;
    const size_t take = std::min(avail, static_cast<size_t>(budget - k));
    for (size_t j = 0; j < take; ++j) out[k + static_cast<int>(j)] = at(best_q + j, E, out);
    k += static_cast<int>(take);
    V += take;
  }
  score = best_m_seen;
  return k;
}

// Strategy 2: periodic cycle detector. Finds a period P in [2, 128] whose block repeats at
// least twice consecutively at the tail, then projects the cycle forward. Evidence counting
// saturates at kCycleEvidenceCap tokens so highly periodic contexts stay cheap.
int LookupDrafter::draft_cycle(int budget, int32_t* out, int& score) const {
  score = 0;
  const size_t E = fed_;
  const size_t avail = E - ring_start_;
  if (avail < 4 || budget <= 0) return 0;
  const size_t max_p = std::min<size_t>(kMaxPeriod, avail / 2);
  constexpr int kCycleEvidenceCap = 128;
  size_t best_p = 0;
  int best_score = 0;
  for (size_t p = 2; p <= max_p; ++p) {
    int reps = 1;
    while (reps < 64 && reps * static_cast<int>(p) < kCycleEvidenceCap &&
           static_cast<size_t>(reps + 1) * p <= avail) {
      const size_t a = E - static_cast<size_t>(reps + 1) * p;
      const size_t b = E - static_cast<size_t>(reps) * p;
      bool eq = true;
      for (size_t i = 0; i < p; ++i) {
        if (ring_[(a + i) & mask_] != ring_[(b + i) & mask_]) {
          eq = false;
          break;
        }
      }
      if (!eq) break;
      ++reps;
    }
    const int evidence = reps * static_cast<int>(p);
    if (reps >= 2 && evidence >= cycle_min_evidence_ && evidence > best_score) {
      best_score = evidence;
      best_p = p;
    }
  }
  if (best_p == 0) return 0;
  score = best_score;
  for (int j = 0; j < budget; ++j) {
    out[j] = ring_[(E - best_p + static_cast<size_t>(j) % best_p) & mask_];
  }
  return budget;
}

// Strategy 3: delimited-row column template + numeric/alpha step predictor. Decodes a bounded
// window of recent tokens, splits it into items by a consistent separator (newline, comma, pipe,
// semicolon, plus the following whitespace), and checks whether the last items share one column
// template in which one or more numeric fields step by a constant delta (decimal, hex, padded,
// signed) or a single letter steps through the alphabet. Projects the completion of the current
// row plus following rows and encodes them back to tokens. No codec -> no candidate.
int LookupDrafter::draft_table(int budget, int32_t* out, int& score) const {
  score = 0;
  if (!decode_ || !encode_ || budget <= 0 || count_ < 8) return 0;
  const size_t E = fed_;

  // Decode a bounded window of recent tokens into text_ (tok_off_[t] = byte offset of token t).
  const size_t max_toks = std::min<size_t>(count_, 192);
  text_.clear();
  tok_off_.clear();
  size_t actual_start = E - max_toks;
  for (size_t i = E - max_toks; i < E; ++i) {
    const std::string_view piece = decode_(ring_[i & mask_]);
    if (text_.size() + piece.size() > 4096) {
      actual_start = i;
      break;
    }
    tok_off_.push_back(text_.size());
    text_.append(piece.data(), piece.size());
  }
  if (tok_off_.size() < 4) return 0;
  tok_off_.push_back(text_.size());
  if (text_.find_first_of("\n,|;") == std::string::npos) return 0;

  int best_count = 0;
  int best_score = 0;

  for (const char sep : {'\n', ',', '|', ';'}) {
    if (text_.find(sep) == std::string::npos) continue;

    // Separator positions; keep only the most recent 63 when there are many.
    size_t sep_pos[64];
    int n_seps = 0;
    for (size_t p = 0; p < text_.size(); ++p) {
      if (text_[p] != sep) continue;
      if (n_seps == 64) {
        std::memmove(sep_pos, sep_pos + 1, 63 * sizeof(size_t));
        n_seps = 63;
      }
      sep_pos[n_seps++] = p;
    }
    if (n_seps < 1) continue;
    const int m = n_seps;  // items 0..m; item m is the current (possibly partial) item

    // Item byte ranges with leading whitespace split off.
    struct Item {
      size_t ws_begin;  // start of the whitespace run preceding the body
      size_t body_begin;
      size_t body_end;
    };
    Item items[66];
    for (int i = 0; i <= m; ++i) {
      const size_t begin = i == 0 ? 0 : sep_pos[i - 1] + 1;
      const size_t end = i < m ? sep_pos[i] : text_.size();
      size_t ws = begin;
      while (ws < end && is_ws(text_[ws])) ++ws;
      items[i].ws_begin = begin;
      items[i].body_begin = ws;
      items[i].body_end = end;
    }
    // The separator string before item i (i >= 1) is text_[sep_pos[i-1] .. items[i].body_begin).
    // All boundaries must use the identical separator string.
    const size_t sep_len = items[1].body_begin - sep_pos[0];
    bool sep_ok = sep_len >= 1;
    for (int i = 2; i <= m && sep_ok; ++i) {
      if (items[i].body_begin - sep_pos[i - 1] != sep_len ||
          text_.compare(sep_pos[i - 1], sep_len, text_, sep_pos[0], sep_len) != 0) {
        sep_ok = false;
      }
    }
    if (!sep_ok) continue;
    const std::string_view sep_str(text_.data() + sep_pos[0], sep_len);
    const std::string_view sep_ws = sep_str.substr(1);  // whitespace part after the separator char

    // Complete items: items 1..m-1 always; item 0 only when the window covers the sequence start.
    const bool covering = actual_start == ring_start_;
    const int first_complete = covering ? 0 : 1;
    const int n_complete = m - first_complete;  // items[first_complete .. m-1]
    if (n_complete < 1) continue;

    // Parse the last up-to-6 complete items plus the current item into fields.
    // Parsed index t = 0 is the MOST RECENT complete item (items[m-1]).
    constexpr int kMaxParsed = 7;
    Field fld[kMaxParsed][kMaxFields];
    int nfld[kMaxParsed];
    std::string_view bodies[kMaxParsed];
    const int parsed_complete = std::min(6, n_complete);
    for (int t = 0; t < parsed_complete; ++t) {
      const Item& it = items[m - 1 - t];
      bodies[t] = std::string_view(text_.data() + it.body_begin, it.body_end - it.body_begin);
      nfld[t] = static_cast<int>(parse_fields(bodies[t], fld[t], kMaxFields));
    }
    const Item& cur_item = items[m];
    const std::string_view cur_body(text_.data() + cur_item.body_begin,
                                    cur_item.body_end - cur_item.body_begin);
    const std::string_view cur_ws(text_.data() + cur_item.ws_begin,
                                  cur_item.body_begin - cur_item.ws_begin);
    const bool cur_empty = cur_body.empty();
    Field cur_fld[kMaxFields];
    int cur_nfld = 0;
    if (!cur_empty) cur_nfld = static_cast<int>(parse_fields(cur_body, cur_fld, kMaxFields));

    const int k_max = parsed_complete;
    bool sep_done = false;
    for (int K = k_max; K >= 1 && !sep_done; --K) {
      // Base points: the last K complete items, oldest first.
      std::string_view pt_body[kMaxParsed];
      const Field* pt_fld[kMaxParsed];
      int pt_nfld[kMaxParsed];
      for (int t = 0; t < K; ++t) {
        pt_body[t] = bodies[K - 1 - t];
        pt_fld[t] = fld[K - 1 - t];
        pt_nfld[t] = nfld[K - 1 - t];
      }

      // attempt 0: current item counts as a full point; attempt 1: it is a row prefix.
      const int attempts = cur_empty ? 1 : 2;
      for (int attempt = 0; attempt < attempts && !sep_done; ++attempt) {
        const bool cur_as_point = !cur_empty && attempt == 0;
        if (!cur_empty && attempt == 1 && K < 2) continue;  // prefix mode needs its own delta
        int n_points = K;
        if (cur_as_point) {
          pt_body[n_points] = cur_body;
          pt_fld[n_points] = cur_fld;
          pt_nfld[n_points] = cur_nfld;
          ++n_points;
        }
        if (n_points < 2) continue;

        // --- classification: numeric column template, else single stepping letter ---
        int mode = 0;  // 1 = numeric, 2 = alpha
        int64_t delta[kMaxFields] = {};
        int alpha_pos = -1;
        int64_t alpha_delta = 0;
        {
          const int nfields = pt_nfld[0];
          bool consistent = nfields > 0;
          for (int p = 1; p < n_points && consistent; ++p) {
            if (pt_nfld[p] != nfields) { consistent = false; break; }
            for (int f = 0; f < nfields; ++f) {
              if (pt_fld[p][f].numeric != pt_fld[0][f].numeric) { consistent = false; break; }
              if (!pt_fld[0][f].numeric &&
                  pt_body[p].substr(pt_fld[p][f].begin, pt_fld[p][f].end - pt_fld[p][f].begin) !=
                      pt_body[0].substr(pt_fld[0][f].begin, pt_fld[0][f].end - pt_fld[0][f].begin)) {
                consistent = false;
                break;
              }
            }
          }
          if (consistent) {
            int n_step = 0;
            bool bad = false;
            for (int f = 0; f < nfields; ++f) {
              if (!pt_fld[0][f].numeric) continue;
              const int64_t d = pt_fld[1][f].value - pt_fld[0][f].value;
              bool all_same = true;
              for (int p = 2; p < n_points; ++p) {
                if (pt_fld[p][f].value - pt_fld[p - 1][f].value != d) { all_same = false; break; }
              }
              if (!all_same) { bad = true; break; }
              delta[f] = d;
              if (d != 0) ++n_step;
            }
            if (!bad && n_step >= 1) mode = 1;
          }
        }
        if (mode == 0) {
          // Alpha steps only make sense for short items; scan with early exit past one diff.
          const size_t L = pt_body[0].size();
          bool lengths_ok = L > 0 && L <= 128;
          for (int p = 1; p < n_points && lengths_ok; ++p) lengths_ok = pt_body[p].size() == L;
          if (lengths_ok) {
            int diffs = 0;
            for (size_t i = 0; i < L && diffs <= 1; ++i) {
              bool same = true;
              for (int p = 1; p < n_points; ++p) {
                if (pt_body[p][i] != pt_body[0][i]) { same = false; break; }
              }
              if (!same) {
                ++diffs;
                alpha_pos = static_cast<int>(i);
              }
            }
            if (diffs == 1) {
              const char c0 = pt_body[0][alpha_pos];
              const bool lower = c0 >= 'a' && c0 <= 'z';
              const bool upper = c0 >= 'A' && c0 <= 'Z';
              if (lower || upper) {
                const int64_t d = static_cast<int64_t>(pt_body[1][alpha_pos]) - c0;
                bool step_ok = d != 0;
                for (int p = 2; p < n_points && step_ok; ++p) {
                  const char c = pt_body[p][alpha_pos];
                  const bool case_ok = lower ? (c >= 'a' && c <= 'z') : (c >= 'A' && c <= 'Z');
                  if (!case_ok ||
                      static_cast<int64_t>(c) - static_cast<int64_t>(pt_body[p - 1][alpha_pos]) != d) {
                    step_ok = false;
                  }
                }
                if (step_ok) {
                  mode = 2;
                  alpha_delta = d;
                } else {
                  alpha_pos = -1;
                }
              } else {
                alpha_pos = -1;
              }
            } else {
              alpha_pos = -1;
            }
          }
        }
        if (mode == 0) continue;
        if (mode == 2 && attempt == 1) continue;  // alpha supports full rows only, no prefix mode

        // Item-count gate (the current row counts once it is confirmed by either attempt).
        const int total = n_points + (cur_empty || cur_as_point ? 0 : 1);
        if (total < table_min_items_) continue;

        // Values of the last point (the current item when it is a point).
        const int last = n_points - 1;
        int64_t base_val[kMaxFields] = {};
        const int nfields = pt_nfld[0];
        for (int f = 0; f < nfields; ++f) {
          base_val[f] = pt_fld[last][f].numeric ? pt_fld[last][f].value : 0;
        }

        // Build the prediction prefix: what remains of the current row / separator.
        pred_text_.clear();
        if (cur_empty) {
          if (cur_ws.size() > sep_ws.size() || sep_ws.substr(0, cur_ws.size()) != cur_ws) break;
          pred_text_.append(sep_ws.substr(cur_ws.size()));
        } else if (cur_as_point) {
          if (cur_ws != sep_ws) break;  // leading whitespace diverged
          pred_text_.append(sep_str.data(), sep_str.size());
        } else {
          if (cur_ws != sep_ws) break;
          expected_.clear();
          for (int f = 0; f < nfld[0]; ++f) {
            if (fld[0][f].numeric) {
              format_number(fld[0][f].value + delta[f], fld[0][f], expected_);
            } else {
              expected_.append(bodies[0].substr(fld[0][f].begin, fld[0][f].end - fld[0][f].begin));
            }
          }
          if (expected_.size() < cur_body.size() ||
              expected_.compare(0, cur_body.size(), cur_body) != 0) {
            continue;  // diverged; maybe a smaller K fits
          }
          pred_text_.append(expected_, cur_body.size(), std::string::npos);
          pred_text_.append(sep_str.data(), sep_str.size());
          for (int f = 0; f < nfields; ++f) {
            if (pt_fld[0][f].numeric) base_val[f] = pt_fld[K - 1][f].value + delta[f];
          }
        }

        // Project following rows (values keep stepping; letters walk the alphabet).
        int64_t vals[kMaxFields];
        for (int f = 0; f < nfields; ++f) vals[f] = base_val[f] + delta[f];
        char alpha_next = 0;
        if (mode == 2) {
          const char c0 = pt_body[0][alpha_pos];
          const bool lower = c0 >= 'a' && c0 <= 'z';
          alpha_next = static_cast<char>(static_cast<int64_t>(pt_body[last][alpha_pos]) + alpha_delta);
          if (lower ? !(alpha_next >= 'a' && alpha_next <= 'z')
                    : !(alpha_next >= 'A' && alpha_next <= 'Z')) {
            continue;  // step leaves the alphabet
          }
        }
        bool projected = false;
        for (int it = 0; it < 8 && pred_text_.size() < 3072; ++it) {
          if (it > 0) pred_text_.append(sep_str.data(), sep_str.size());
          if (mode == 2) {
            const size_t row_start = pred_text_.size();
            pred_text_.append(pt_body[0].data(), pt_body[0].size());
            pred_text_[row_start + static_cast<size_t>(alpha_pos)] = alpha_next;
            const char c0 = pt_body[0][alpha_pos];
            const bool lower = c0 >= 'a' && c0 <= 'z';
            const int64_t nv = static_cast<int64_t>(alpha_next) + alpha_delta;
            projected = true;
            if (lower ? !(nv >= 'a' && nv <= 'z') : !(nv >= 'A' && nv <= 'Z')) break;
            alpha_next = static_cast<char>(nv);
          } else {
            for (int f = 0; f < nfld[0]; ++f) {
              if (fld[0][f].numeric) {
                format_number(vals[f], fld[0][f], pred_text_);
                vals[f] += delta[f];
              } else {
                pred_text_.append(bodies[0].substr(fld[0][f].begin, fld[0][f].end - fld[0][f].begin));
              }
            }
            projected = true;
          }
        }
        if (!projected || pred_text_.empty()) continue;

        enc_scratch_.clear();
        if (!encode_(pred_text_, enc_scratch_) || enc_scratch_.empty()) continue;
        const int c = std::min(static_cast<int>(enc_scratch_.size()), budget);

        // Evidence score: tokens from the oldest used complete item to the context end.
        const Item& oldest = items[m - K];
        size_t t = 0;
        while (t + 1 < tok_off_.size() && tok_off_[t + 1] <= oldest.body_begin) ++t;
        const int ev = static_cast<int>(E - (actual_start + t));
        if (c > best_count || (c == best_count && ev > best_score)) {
          best_count = c;
          best_score = ev;
          std::memcpy(table_best_, enc_scratch_.data(), sizeof(int32_t) * static_cast<size_t>(c));
        }
        sep_done = true;  // largest consistent K wins for this separator
      }
    }
  }

  if (best_count > 0) {
    std::memcpy(out, table_best_, sizeof(int32_t) * static_cast<size_t>(best_count));
    score = best_score;
  }
  return best_count;
}

}  // namespace extensa::models::mistral5
