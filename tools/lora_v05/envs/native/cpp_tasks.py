"""C++ multi-hunk-edit tasks: one requested change that touches several hunks in lib.hpp/lib.cpp (10 variants).

Each task ships a working library (`before`) and a change request. The hidden test only compiles and passes
against the changed API/behaviour (`after`, the reference).
"""

from __future__ import annotations

TASKS: list[dict] = [
    {
        "slug": "stats-int64",
        "change": "Sums overflow for large inputs. Change every function in lib.hpp/lib.cpp to take "
                  "`const std::vector<int64_t>&` and return `int64_t` (keep the names), and make `mean` return "
                  "`double` computed from the 64-bit sum. Update `main.cpp` accordingly.",
        "hpp_before": "#pragma once\n#include <vector>\nint sum(const std::vector<int>& v);\nint max_of(const std::vector<int>& v);\nint mean(const std::vector<int>& v);\n",
        "cpp_before": "#include \"lib.hpp\"\nint sum(const std::vector<int>& v) { int s = 0; for (int x : v) s += x; return s; }\n"
                      "int max_of(const std::vector<int>& v) { int m = v[0]; for (int x : v) if (x > m) m = x; return m; }\n"
                      "int mean(const std::vector<int>& v) { return sum(v) / static_cast<int>(v.size()); }\n",
        "hpp_after": "#pragma once\n#include <cstdint>\n#include <vector>\nint64_t sum(const std::vector<int64_t>& v);\nint64_t max_of(const std::vector<int64_t>& v);\ndouble mean(const std::vector<int64_t>& v);\n",
        "cpp_after": "#include \"lib.hpp\"\nint64_t sum(const std::vector<int64_t>& v) { int64_t s = 0; for (int64_t x : v) s += x; return s; }\n"
                     "int64_t max_of(const std::vector<int64_t>& v) { int64_t m = v[0]; for (int64_t x : v) if (x > m) m = x; return m; }\n"
                     "double mean(const std::vector<int64_t>& v) { return static_cast<double>(sum(v)) / static_cast<double>(v.size()); }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { std::vector<int> v{1, 2, 3}; std::printf(\"%d %d %d\\n\", sum(v), max_of(v), mean(v)); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\n#include <cstdint>\nint main() {\n"
                "  std::vector<int64_t> v{3000000000LL, 3000000000LL, 1};\n  assert(sum(v) == 6000000001LL);\n"
                "  assert(max_of(v) == 3000000000LL);\n  double m = mean(std::vector<int64_t>{1, 2});\n  assert(m == 1.5);\n}\n",
    },
    {
        "slug": "shape-scale",
        "change": "Add a `double scale` member (default 1.0) to the `Shape` base so every area is multiplied by it. "
                  "Add `void set_scale(double s)` to `Shape`, and apply the scale inside `Circle::area`, "
                  "`Rect::area` and `Tri::area`.",
        "hpp_before": "#pragma once\nstruct Shape { virtual ~Shape() = default; virtual double area() const = 0; };\n"
                      "struct Circle : Shape { double r; explicit Circle(double r) : r(r) {} double area() const override; };\n"
                      "struct Rect : Shape { double w, h; Rect(double w, double h) : w(w), h(h) {} double area() const override; };\n"
                      "struct Tri : Shape { double b, h; Tri(double b, double h) : b(b), h(h) {} double area() const override; };\n",
        "cpp_before": "#include \"lib.hpp\"\ndouble Circle::area() const { return 3.14159265358979 * r * r; }\n"
                      "double Rect::area() const { return w * h; }\ndouble Tri::area() const { return 0.5 * b * h; }\n",
        "hpp_after": "#pragma once\nstruct Shape { double scale = 1.0; virtual ~Shape() = default; virtual double area() const = 0; void set_scale(double s) { scale = s; } };\n"
                     "struct Circle : Shape { double r; explicit Circle(double r) : r(r) {} double area() const override; };\n"
                     "struct Rect : Shape { double w, h; Rect(double w, double h) : w(w), h(h) {} double area() const override; };\n"
                     "struct Tri : Shape { double b, h; Tri(double b, double h) : b(b), h(h) {} double area() const override; };\n",
        "cpp_after": "#include \"lib.hpp\"\ndouble Circle::area() const { return scale * 3.14159265358979 * r * r; }\n"
                     "double Rect::area() const { return scale * w * h; }\ndouble Tri::area() const { return scale * 0.5 * b * h; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { Rect r(2, 3); std::printf(\"%g\\n\", r.area()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\n#include <cmath>\nint main() {\n  Rect r(2, 3); assert(r.area() == 6);\n"
                "  r.set_scale(2); assert(r.area() == 12);\n  Tri t(4, 2); t.set_scale(0.5); assert(t.area() == 2);\n"
                "  Circle c(1); c.set_scale(3); assert(std::fabs(c.area() - 3 * 3.14159265358979) < 1e-9);\n}\n",
    },
    {
        "slug": "parse-error-code",
        "change": "The parsers return `-1` on failure, which is ambiguous for `parse_int`. Change `parse_int`, "
                  "`parse_hex` and `parse_bin` to `bool f(const std::string& s, long& out)` returning false on "
                  "invalid input (empty string, bad digit, or a sign on hex/bin). `parse_int` accepts one leading '-'.",
        "hpp_before": "#pragma once\n#include <string>\nlong parse_int(const std::string& s);\nlong parse_hex(const std::string& s);\nlong parse_bin(const std::string& s);\n",
        "cpp_before": "#include \"lib.hpp\"\nstatic long parse_base(const std::string& s, int base) {\n  if (s.empty()) return -1; long v = 0;\n"
                      "  for (char c : s) { int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : 99;\n"
                      "    if (d >= base) return -1; v = v * base + d; }\n  return v; }\n"
                      "long parse_int(const std::string& s) { if (!s.empty() && s[0] == '-') return -parse_base(s.substr(1), 10); return parse_base(s, 10); }\n"
                      "long parse_hex(const std::string& s) { return parse_base(s, 16); }\nlong parse_bin(const std::string& s) { return parse_base(s, 2); }\n",
        "hpp_after": "#pragma once\n#include <string>\nbool parse_int(const std::string& s, long& out);\nbool parse_hex(const std::string& s, long& out);\nbool parse_bin(const std::string& s, long& out);\n",
        "cpp_after": "#include \"lib.hpp\"\nstatic bool parse_base(const std::string& s, int base, long& out) {\n  if (s.empty()) return false; long v = 0;\n"
                     "  for (char c : s) { int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : 99;\n"
                     "    if (d >= base) return false; v = v * base + d; }\n  out = v; return true; }\n"
                     "bool parse_int(const std::string& s, long& out) { if (!s.empty() && s[0] == '-') { long v; if (!parse_base(s.substr(1), 10, v)) return false; out = -v; return true; } return parse_base(s, 10, out); }\n"
                     "bool parse_hex(const std::string& s, long& out) { return parse_base(s, 16, out); }\n"
                     "bool parse_bin(const std::string& s, long& out) { return parse_base(s, 2, out); }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { std::printf(\"%ld\\n\", parse_hex(\"ff\")); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  long v = 0;\n  assert(parse_int(\"-1\", v) && v == -1);\n"
                "  assert(!parse_int(\"\", v) && !parse_int(\"-\", v) && !parse_int(\"1x\", v));\n  assert(parse_hex(\"ff\", v) && v == 255);\n"
                "  assert(!parse_hex(\"-f\", v));\n  assert(parse_bin(\"101\", v) && v == 5);\n  assert(!parse_bin(\"102\", v));\n}\n",
    },
    {
        "slug": "matrix-const",
        "change": "`Matrix` accessors cannot be used on const matrices. Add const overloads of `at(r, c)` returning "
                  "`double` and mark `rows()`, `cols()` and `trace()` const. Then implement "
                  "`Matrix transpose(const Matrix& m)` as a free function declared in lib.hpp.",
        "hpp_before": "#pragma once\n#include <vector>\nclass Matrix {\n public:\n  Matrix(int r, int c) : r_(r), c_(c), d_(r * c, 0.0) {}\n"
                      "  double& at(int r, int c);\n  int rows();\n  int cols();\n  double trace();\n private:\n  int r_, c_;\n  std::vector<double> d_;\n};\n",
        "cpp_before": "#include \"lib.hpp\"\ndouble& Matrix::at(int r, int c) { return d_[r * c_ + c]; }\nint Matrix::rows() { return r_; }\nint Matrix::cols() { return c_; }\n"
                      "double Matrix::trace() { double t = 0; for (int i = 0; i < r_ && i < c_; ++i) t += at(i, i); return t; }\n",
        "hpp_after": "#pragma once\n#include <vector>\nclass Matrix {\n public:\n  Matrix(int r, int c) : r_(r), c_(c), d_(r * c, 0.0) {}\n"
                     "  double& at(int r, int c);\n  double at(int r, int c) const;\n  int rows() const;\n  int cols() const;\n  double trace() const;\n private:\n  int r_, c_;\n  std::vector<double> d_;\n};\n"
                     "Matrix transpose(const Matrix& m);\n",
        "cpp_after": "#include \"lib.hpp\"\ndouble& Matrix::at(int r, int c) { return d_[r * c_ + c]; }\ndouble Matrix::at(int r, int c) const { return d_[r * c_ + c]; }\n"
                     "int Matrix::rows() const { return r_; }\nint Matrix::cols() const { return c_; }\n"
                     "double Matrix::trace() const { double t = 0; for (int i = 0; i < r_ && i < c_; ++i) t += at(i, i); return t; }\n"
                     "Matrix transpose(const Matrix& m) { Matrix t(m.cols(), m.rows()); for (int i = 0; i < m.rows(); ++i) for (int j = 0; j < m.cols(); ++j) t.at(j, i) = m.at(i, j); return t; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { Matrix m(2, 2); m.at(0, 0) = 1; m.at(1, 1) = 2; std::printf(\"%g\\n\", m.trace()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  Matrix m(2, 3); m.at(0, 2) = 5; m.at(1, 0) = 7;\n  const Matrix& cm = m;\n"
                "  assert(cm.at(0, 2) == 5 && cm.rows() == 2 && cm.cols() == 3);\n  Matrix t = transpose(cm);\n"
                "  assert(t.rows() == 3 && t.cols() == 2 && t.at(2, 0) == 5 && t.at(0, 1) == 7);\n  assert(cm.trace() == 0);\n}\n",
    },
    {
        "slug": "logger-level",
        "change": "Add log levels. Introduce `enum class Level { Debug, Info, Warn, Error };` in lib.hpp. "
                  "`Logger` gets a constructor `explicit Logger(Level min)`; `log` becomes `void log(Level lvl, const std::string& msg)` "
                  "and only records messages with `lvl >= min`. Records are prefixed `D: `, `I: `, `W: ` or `E: `. "
                  "`count()` returns the number of recorded messages.",
        "hpp_before": "#pragma once\n#include <string>\n#include <vector>\nclass Logger {\n public:\n  void log(const std::string& msg);\n"
                      "  int count() const;\n  const std::vector<std::string>& lines() const { return lines_; }\n private:\n  std::vector<std::string> lines_;\n};\n",
        "cpp_before": "#include \"lib.hpp\"\nvoid Logger::log(const std::string& msg) { lines_.push_back(msg); }\nint Logger::count() const { return static_cast<int>(lines_.size()); }\n",
        "hpp_after": "#pragma once\n#include <string>\n#include <vector>\nenum class Level { Debug, Info, Warn, Error };\nclass Logger {\n public:\n"
                     "  explicit Logger(Level min) : min_(min) {}\n  void log(Level lvl, const std::string& msg);\n  int count() const;\n"
                     "  const std::vector<std::string>& lines() const { return lines_; }\n private:\n  Level min_;\n  std::vector<std::string> lines_;\n};\n",
        "cpp_after": "#include \"lib.hpp\"\nvoid Logger::log(Level lvl, const std::string& msg) {\n  if (lvl < min_) return;\n"
                     "  static const char* p[] = {\"D: \", \"I: \", \"W: \", \"E: \"};\n  lines_.push_back(p[static_cast<int>(lvl)] + msg);\n}\n"
                     "int Logger::count() const { return static_cast<int>(lines_.size()); }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { Logger l; l.log(\"hi\"); std::printf(\"%d\\n\", l.count()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  Logger l(Level::Warn);\n  l.log(Level::Info, \"skip\"); l.log(Level::Error, \"boom\"); l.log(Level::Warn, \"w\");\n"
                "  assert(l.count() == 2 && l.lines()[0] == \"E: boom\" && l.lines()[1] == \"W: w\");\n"
                "  Logger d(Level::Debug); d.log(Level::Debug, \"x\"); assert(d.lines()[0] == \"D: x\");\n}\n",
    },
    {
        "slug": "queue-capacity",
        "change": "Make `RingQueue` sized at runtime: replace the compile-time `kCap` with a constructor "
                  "`explicit RingQueue(size_t cap)`, store the buffer in a `std::vector<int>`, and add "
                  "`size_t capacity() const`. `push` must still return false when full and `pop` false when empty.",
        "hpp_before": "#pragma once\n#include <cstddef>\nclass RingQueue {\n public:\n  static constexpr size_t kCap = 4;\n  bool push(int v);\n  bool pop(int& v);\n"
                      "  size_t size() const { return n_; }\n private:\n  int buf_[kCap];\n  size_t head_ = 0, n_ = 0;\n};\n",
        "cpp_before": "#include \"lib.hpp\"\nbool RingQueue::push(int v) { if (n_ == kCap) return false; buf_[(head_ + n_) % kCap] = v; ++n_; return true; }\n"
                      "bool RingQueue::pop(int& v) { if (n_ == 0) return false; v = buf_[head_]; head_ = (head_ + 1) % kCap; --n_; return true; }\n",
        "hpp_after": "#pragma once\n#include <cstddef>\n#include <vector>\nclass RingQueue {\n public:\n  explicit RingQueue(size_t cap) : buf_(cap) {}\n  bool push(int v);\n  bool pop(int& v);\n"
                     "  size_t size() const { return n_; }\n  size_t capacity() const { return buf_.size(); }\n private:\n  std::vector<int> buf_;\n  size_t head_ = 0, n_ = 0;\n};\n",
        "cpp_after": "#include \"lib.hpp\"\nbool RingQueue::push(int v) { if (n_ == buf_.size()) return false; buf_[(head_ + n_) % buf_.size()] = v; ++n_; return true; }\n"
                     "bool RingQueue::pop(int& v) { if (n_ == 0) return false; v = buf_[head_]; head_ = (head_ + 1) % buf_.size(); --n_; return true; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { RingQueue q; q.push(1); std::printf(\"%zu\\n\", q.size()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  RingQueue q(3); assert(q.capacity() == 3);\n  assert(q.push(1) && q.push(2) && q.push(3) && !q.push(4));\n"
                "  int v; assert(q.pop(v) && v == 1); assert(q.push(4));\n  assert(q.pop(v) && v == 2 && q.pop(v) && v == 3 && q.pop(v) && v == 4 && !q.pop(v));\n"
                "  RingQueue big(100); for (int i = 0; i < 100; ++i) assert(big.push(i)); assert(!big.push(0));\n}\n",
    },
    {
        "slug": "string-utils-view",
        "change": "Avoid copies: change `trim`, `starts_with` and `split` to take `std::string_view` arguments. "
                  "`trim` returns `std::string_view`; `split` returns `std::vector<std::string_view>` and must keep "
                  "empty fields (`split(\"a,,b\", ',')` has 3 parts).",
        "hpp_before": "#pragma once\n#include <string>\n#include <vector>\nstd::string trim(const std::string& s);\nbool starts_with(const std::string& s, const std::string& p);\n"
                      "std::vector<std::string> split(const std::string& s, char sep);\n",
        "cpp_before": "#include \"lib.hpp\"\nstd::string trim(const std::string& s) { size_t b = s.find_first_not_of(' '); if (b == std::string::npos) return \"\"; size_t e = s.find_last_not_of(' '); return s.substr(b, e - b + 1); }\n"
                      "bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }\n"
                      "std::vector<std::string> split(const std::string& s, char sep) { std::vector<std::string> out; std::string cur; for (char c : s) { if (c == sep) { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur += c; } if (!cur.empty()) out.push_back(cur); return out; }\n",
        "hpp_after": "#pragma once\n#include <string_view>\n#include <vector>\nstd::string_view trim(std::string_view s);\nbool starts_with(std::string_view s, std::string_view p);\n"
                     "std::vector<std::string_view> split(std::string_view s, char sep);\n",
        "cpp_after": "#include \"lib.hpp\"\nstd::string_view trim(std::string_view s) { size_t b = s.find_first_not_of(' '); if (b == std::string_view::npos) return {}; size_t e = s.find_last_not_of(' '); return s.substr(b, e - b + 1); }\n"
                     "bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }\n"
                     "std::vector<std::string_view> split(std::string_view s, char sep) { std::vector<std::string_view> out; size_t start = 0; for (size_t i = 0; i <= s.size(); ++i) { if (i == s.size() || s[i] == sep) { out.push_back(s.substr(start, i - start)); start = i + 1; } } return out; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { std::printf(\"[%s]\\n\", trim(\"  x \").c_str()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\n#include <string_view>\nint main() {\n  std::string_view t = trim(\"  hi there  \"); assert(t == \"hi there\");\n"
                "  assert(trim(\"   \").empty());\n  assert(starts_with(std::string_view(\"prefix-x\"), \"prefix\") && !starts_with(\"ab\", \"abc\"));\n"
                "  auto p = split(\"a,,b\", ','); assert(p.size() == 3 && p[1].empty() && p[2] == \"b\");\n  assert(split(\"\", ',').size() == 1);\n}\n",
    },
    {
        "slug": "bank-overdraft",
        "change": "Accounts may now have an overdraft limit. Add a constructor parameter `long overdraft = 0` to "
                  "`Account`; `withdraw` succeeds while the balance stays `>= -overdraft`. `transfer(from, to, amt)` "
                  "must use the same rule and leave both balances unchanged on failure. Add `long overdraft() const`.",
        "hpp_before": "#pragma once\nclass Account {\n public:\n  explicit Account(long balance) : bal_(balance) {}\n  bool withdraw(long amt);\n  void deposit(long amt) { bal_ += amt; }\n"
                      "  long balance() const { return bal_; }\n private:\n  long bal_;\n};\nbool transfer(Account& from, Account& to, long amt);\n",
        "cpp_before": "#include \"lib.hpp\"\nbool Account::withdraw(long amt) { if (amt <= 0 || bal_ < amt) return false; bal_ -= amt; return true; }\n"
                      "bool transfer(Account& from, Account& to, long amt) { if (from.balance() < amt) return false; from.withdraw(amt); to.deposit(amt); return true; }\n",
        "hpp_after": "#pragma once\nclass Account {\n public:\n  explicit Account(long balance, long overdraft = 0) : bal_(balance), od_(overdraft) {}\n  bool withdraw(long amt);\n"
                     "  void deposit(long amt) { bal_ += amt; }\n  long balance() const { return bal_; }\n  long overdraft() const { return od_; }\n private:\n  long bal_;\n  long od_;\n};\n"
                     "bool transfer(Account& from, Account& to, long amt);\n",
        "cpp_after": "#include \"lib.hpp\"\nbool Account::withdraw(long amt) { if (amt <= 0 || bal_ - amt < -od_) return false; bal_ -= amt; return true; }\n"
                     "bool transfer(Account& from, Account& to, long amt) { if (!from.withdraw(amt)) return false; to.deposit(amt); return true; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { Account a(10); a.withdraw(3); std::printf(\"%ld\\n\", a.balance()); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  Account a(10, 5), b(0);\n  assert(a.withdraw(14) && a.balance() == -4);\n  assert(!a.withdraw(2) && a.balance() == -4);\n"
                "  assert(transfer(a, b, 1) && a.balance() == -5 && b.balance() == 1);\n  assert(!transfer(a, b, 1) && a.balance() == -5 && b.balance() == 1);\n"
                "  assert(!transfer(b, a, 2) && b.balance() == 1);\n  assert(!a.withdraw(0) && a.overdraft() == 5);\n}\n",
    },
    {
        "slug": "inventory-map",
        "change": "Item lookups are linear. Change `Inventory` to store items in a "
                  "`std::unordered_map<std::string, int>` keyed by name, make `add` accumulate quantities for an "
                  "existing name, make `remove` return false if the name is missing or the quantity is "
                  "insufficient (and erase the entry when it hits zero), and add `size_t distinct() const`.",
        "hpp_before": "#pragma once\n#include <string>\n#include <vector>\nstruct Item { std::string name; int qty; };\nclass Inventory {\n public:\n"
                      "  void add(const std::string& name, int qty);\n  bool remove(const std::string& name, int qty);\n  int qty(const std::string& name) const;\n private:\n  std::vector<Item> items_;\n};\n",
        "cpp_before": "#include \"lib.hpp\"\nvoid Inventory::add(const std::string& name, int qty) { items_.push_back({name, qty}); }\n"
                      "bool Inventory::remove(const std::string& name, int qty) { for (auto& it : items_) if (it.name == name) { it.qty -= qty; return true; } return false; }\n"
                      "int Inventory::qty(const std::string& name) const { for (const auto& it : items_) if (it.name == name) return it.qty; return 0; }\n",
        "hpp_after": "#pragma once\n#include <string>\n#include <unordered_map>\nclass Inventory {\n public:\n  void add(const std::string& name, int qty);\n"
                     "  bool remove(const std::string& name, int qty);\n  int qty(const std::string& name) const;\n  size_t distinct() const { return items_.size(); }\n private:\n"
                     "  std::unordered_map<std::string, int> items_;\n};\n",
        "cpp_after": "#include \"lib.hpp\"\nvoid Inventory::add(const std::string& name, int qty) { items_[name] += qty; }\n"
                     "bool Inventory::remove(const std::string& name, int qty) { auto it = items_.find(name); if (it == items_.end() || it->second < qty) return false; it->second -= qty; if (it->second == 0) items_.erase(it); return true; }\n"
                     "int Inventory::qty(const std::string& name) const { auto it = items_.find(name); return it == items_.end() ? 0 : it->second; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { Inventory i; i.add(\"bolt\", 3); std::printf(\"%d\\n\", i.qty(\"bolt\")); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\nint main() {\n  Inventory i; i.add(\"bolt\", 3); i.add(\"bolt\", 2); i.add(\"nut\", 1);\n"
                "  assert(i.qty(\"bolt\") == 5 && i.distinct() == 2);\n  assert(!i.remove(\"bolt\", 6) && i.qty(\"bolt\") == 5);\n"
                "  assert(i.remove(\"nut\", 1) && i.distinct() == 1 && i.qty(\"nut\") == 0);\n  assert(!i.remove(\"gear\", 1));\n}\n",
    },
    {
        "slug": "temperature-units",
        "change": "Readings were always Celsius. Add `enum class Unit { C, F, K };` and a `Unit unit` field to "
                  "`Reading`. `to_celsius(const Reading&)` converts any unit; `average_c` and `max_c` must convert "
                  "each reading with `to_celsius` before aggregating. Declare `to_celsius` in lib.hpp.",
        "hpp_before": "#pragma once\n#include <vector>\nstruct Reading { double value; };\ndouble average_c(const std::vector<Reading>& r);\ndouble max_c(const std::vector<Reading>& r);\n",
        "cpp_before": "#include \"lib.hpp\"\ndouble average_c(const std::vector<Reading>& r) { double s = 0; for (const auto& x : r) s += x.value; return s / r.size(); }\n"
                      "double max_c(const std::vector<Reading>& r) { double m = r[0].value; for (const auto& x : r) if (x.value > m) m = x.value; return m; }\n",
        "hpp_after": "#pragma once\n#include <vector>\nenum class Unit { C, F, K };\nstruct Reading { double value; Unit unit = Unit::C; };\ndouble to_celsius(const Reading& r);\n"
                     "double average_c(const std::vector<Reading>& r);\ndouble max_c(const std::vector<Reading>& r);\n",
        "cpp_after": "#include \"lib.hpp\"\ndouble to_celsius(const Reading& r) { switch (r.unit) { case Unit::F: return (r.value - 32.0) * 5.0 / 9.0; case Unit::K: return r.value - 273.15; default: return r.value; } }\n"
                     "double average_c(const std::vector<Reading>& r) { double s = 0; for (const auto& x : r) s += to_celsius(x); return s / r.size(); }\n"
                     "double max_c(const std::vector<Reading>& r) { double m = to_celsius(r[0]); for (const auto& x : r) if (to_celsius(x) > m) m = to_celsius(x); return m; }\n",
        "main_before": "#include \"lib.hpp\"\n#include <cstdio>\nint main() { std::vector<Reading> r{{1}, {3}}; std::printf(\"%g\\n\", average_c(r)); }\n",
        "test": "#include \"lib.hpp\"\n#include <cassert>\n#include <cmath>\nint main() {\n  std::vector<Reading> r{{212, Unit::F}, {273.15, Unit::K}, {50, Unit::C}};\n"
                "  assert(std::fabs(to_celsius(r[0]) - 100) < 1e-9 && std::fabs(to_celsius(r[1])) < 1e-9);\n"
                "  assert(std::fabs(average_c(r) - 50) < 1e-9 && std::fabs(max_c(r) - 100) < 1e-9);\n}\n",
    },
]


def build(task: dict) -> dict:
    spec = (f"# Change request\n\n{task['change']}\n\nFiles: `lib.hpp`, `lib.cpp`, `main.cpp`. Keep the code C++17 and "
            "standard-library only.\n\nSmoke check: `g++ -std=c++17 -Wall main.cpp lib.cpp -o app && ./app` must still build and run "
            "after your change (update `main.cpp` to the new API). Hidden tests compile against the new API.\n")
    main_after = "#include \"lib.hpp\"\nint main() { return 0; }\n"
    return {
        "workspace": {"SPEC.md": spec, "lib.hpp": task["hpp_before"], "lib.cpp": task["cpp_before"], "main.cpp": task["main_before"]},
        "hidden": {"test_hidden.cpp": task["test"]},
        "reference": {"lib.hpp": task["hpp_after"], "lib.cpp": task["cpp_after"], "main.cpp": main_after},
        "verify": "cd /workspace && T=$(mktemp -d) && g++ -std=c++17 -I. \"$VDIR/test_hidden.cpp\" lib.cpp -o \"$T/t\" "
                  "&& timeout 10 \"$T/t\" && g++ -std=c++17 main.cpp lib.cpp -o \"$T/app\"",
    }
