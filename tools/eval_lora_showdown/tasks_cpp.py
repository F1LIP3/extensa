"""C++ showdown tasks (10): header/source libraries graded with ASan + UBSan."""

from __future__ import annotations

from common import cpp_task, d

SMOKE = "g++ -Wall -Wextra -std=c++17 -I . -o smoke {srcs} && ./smoke"


def _t(family: str, category: str, spec: str, workspace: dict, reference: dict, sources: list[str],
       headers: list[str], hidden: str) -> dict:
    h, v = cpp_task(sources, headers, hidden)
    srcs = " ".join(["smoke.cpp", *[s for s in sources if s != "main.cpp"]])
    spec = d(spec).rstrip() + ("\n\nC++17 with only the standard library. Self-test: `" + SMOKE.format(srcs=srcs)
                               + "` (prints OK). Hidden tests compile your files with AddressSanitizer and "
                               "UndefinedBehaviorSanitizer, so memory errors and UB fail the task.\n")
    return {"family": family, "category": category, "spec": spec, "workspace": workspace, "reference": reference,
            "hidden": h, "verify": v}


TASKS: list[dict] = []

# --------------------------------------------------------------------------------------------- 0 small vector
_SV_BUG = d('''
    #pragma once
    #include <cstddef>
    #include <cstring>
    #include <new>
    #include <stdexcept>
    #include <utility>

    // Vector with N elements of inline storage; spills to the heap when it grows past N.
    template <class T, std::size_t N>
    class SmallVector {
    public:
        SmallVector() = default;
        SmallVector(const SmallVector& o) { for (const T& x : o) push_back(x); }
        SmallVector(SmallVector&& o) noexcept {
            for (T& x : o) push_back(std::move(x));
        }
        SmallVector& operator=(const SmallVector& o) {
            clear();
            for (const T& x : o) push_back(x);
            return *this;
        }
        ~SmallVector() {
            if (data_ != inline_ptr()) ::operator delete(data_);
        }

        std::size_t size() const { return size_; }
        std::size_t capacity() const { return cap_; }
        bool is_inline() const { return data_ == inline_ptr(); }
        T& operator[](std::size_t i) { return data_[i]; }
        const T& operator[](std::size_t i) const { return data_[i]; }
        T& at(std::size_t i) { if (i > size_) throw std::out_of_range("at"); return data_[i]; }
        T* begin() { return data_; }
        T* end() { return data_ + size_; }
        const T* begin() const { return data_; }
        const T* end() const { return data_ + size_; }

        void push_back(const T& v) { grow_if_full(); new (data_ + size_) T(v); ++size_; }
        void push_back(T&& v) { grow_if_full(); new (data_ + size_) T(std::move(v)); ++size_; }
        template <class... A> T& emplace_back(A&&... a) {
            grow_if_full();
            new (data_ + size_) T(std::forward<A>(a)...);
            return data_[size_++];
        }
        void pop_back() { --size_; }
        void clear() { size_ = 0; }

    private:
        T* inline_ptr() const { return reinterpret_cast<T*>(const_cast<unsigned char*>(buf_)); }
        void grow_if_full() {
            if (size_ < cap_) return;
            T* fresh = static_cast<T*>(::operator new(sizeof(T) * cap_ * 2));
            std::memcpy(static_cast<void*>(fresh), data_, sizeof(T) * size_);
            if (data_ != inline_ptr()) ::operator delete(data_);
            data_ = fresh;
            cap_ *= 2;
        }
        alignas(T) unsigned char buf_[sizeof(T) * N];
        T* data_ = inline_ptr();
        std::size_t size_ = 0;
        std::size_t cap_ = N;
    };
''')
_SV_FIX = d('''
    #pragma once
    #include <cstddef>
    #include <new>
    #include <stdexcept>
    #include <utility>

    // Vector with N elements of inline storage; spills to the heap when it grows past N.
    template <class T, std::size_t N>
    class SmallVector {
        static_assert(N > 0, "N must be positive");
    public:
        SmallVector() = default;
        SmallVector(const SmallVector& o) { reserve(o.size_); for (const T& x : o) push_back(x); }
        SmallVector(SmallVector&& o) noexcept { steal(std::move(o)); }
        SmallVector& operator=(const SmallVector& o) {
            if (this == &o) return *this;
            clear();
            reserve(o.size_);
            for (const T& x : o) push_back(x);
            return *this;
        }
        SmallVector& operator=(SmallVector&& o) noexcept {
            if (this == &o) return *this;
            clear();
            release_heap();
            steal(std::move(o));
            return *this;
        }
        ~SmallVector() { clear(); release_heap(); }

        std::size_t size() const { return size_; }
        bool empty() const { return size_ == 0; }
        std::size_t capacity() const { return cap_; }
        bool is_inline() const { return data_ == inline_ptr(); }
        T& operator[](std::size_t i) { return data_[i]; }
        const T& operator[](std::size_t i) const { return data_[i]; }
        T& at(std::size_t i) { if (i >= size_) throw std::out_of_range("at"); return data_[i]; }
        T* begin() { return data_; }
        T* end() { return data_ + size_; }
        const T* begin() const { return data_; }
        const T* end() const { return data_ + size_; }

        void push_back(const T& v) { emplace_back(v); }
        void push_back(T&& v) { emplace_back(std::move(v)); }
        template <class... A> T& emplace_back(A&&... a) {
            if (size_ == cap_) {
                // Construct first: the arguments may alias an element of this vector.
                T tmp(std::forward<A>(a)...);
                reserve(cap_ * 2);
                new (data_ + size_) T(std::move(tmp));
            } else {
                new (data_ + size_) T(std::forward<A>(a)...);
            }
            return data_[size_++];
        }
        void pop_back() {
            if (size_ == 0) throw std::out_of_range("pop_back on empty");
            data_[--size_].~T();
        }
        void clear() { while (size_) data_[--size_].~T(); }
        void reserve(std::size_t n) {
            if (n <= cap_) return;
            T* fresh = static_cast<T*>(::operator new(sizeof(T) * n));
            for (std::size_t i = 0; i < size_; ++i) {
                new (fresh + i) T(std::move(data_[i]));
                data_[i].~T();
            }
            release_heap();
            data_ = fresh;
            cap_ = n;
        }

    private:
        T* inline_ptr() const { return reinterpret_cast<T*>(const_cast<unsigned char*>(buf_)); }
        void release_heap() {
            if (data_ != inline_ptr()) ::operator delete(data_);
            data_ = inline_ptr();
            cap_ = N;
        }
        void steal(SmallVector&& o) {
            if (!o.is_inline()) {
                data_ = o.data_; cap_ = o.cap_; size_ = o.size_;
                o.data_ = o.inline_ptr(); o.cap_ = N; o.size_ = 0;
            } else {
                for (std::size_t i = 0; i < o.size_; ++i) new (data_ + i) T(std::move(o.data_[i]));
                size_ = o.size_;
                o.clear();
            }
        }
        alignas(T) unsigned char buf_[sizeof(T) * N];
        T* data_ = inline_ptr();
        std::size_t size_ = 0;
        std::size_t cap_ = N;
    };
''')
TASKS.append(_t("small-vector", "multi-bug", '''
    # SmallVector: make it safe for non-trivial types

    `small_vector.hpp` implements `SmallVector<T, N>`: up to N elements live in inline storage, beyond that it
    moves to a heap buffer (doubling the capacity). It was written for `int` and is broken for real types:
    growth `memcpy`s objects, elements are never destroyed, the move constructor copies instead of stealing, there
    is no move assignment, `at` has an off-by-one, and `pop_back` on an empty vector corrupts it.

    Required:
    - Elements are constructed/destroyed exactly once (no leaks, no double destruction); `clear`, `pop_back` and
      the destructor destroy elements. `pop_back`/`at` throw `std::out_of_range` when empty / out of range.
    - Growth move-constructs elements into the new buffer. Capacity starts at N and doubles when full.
      `reserve(n)` grows to exactly `n` if larger than the current capacity. Pushing a reference to one of the
      vector's own elements (`v.push_back(v[0])`) must work when it triggers growth.
    - Copy construction/assignment copy elements (self-assignment is safe). Move construction/assignment steal the
      heap buffer when the source is on the heap (no element is moved or copied), or move the elements one by one
      when the source is inline; either way the source is left empty and usable, with capacity N.
    - Keep the existing API (`size`, `capacity`, `is_inline`, `operator[]`, `begin/end`, `push_back`,
      `emplace_back`) and add `empty()`.
''', {"small_vector.hpp": _SV_BUG, "smoke.cpp": d('''
         #include "small_vector.hpp"
         #include <cstdio>
         int main() {
             SmallVector<int, 2> v;
             for (int i = 0; i < 5; ++i) v.push_back(i);
             if (v.size() != 5 || v[4] != 4 || v.is_inline()) return 1;
             std::puts("OK");
         }
     ''')}, {"small_vector.hpp": _SV_FIX}, [], ["small_vector.hpp"], '''
    #include "check.hpp"
    #include "small_vector.hpp"
    #include <memory>
    #include <string>
    struct Tr {
        static int live, copies, moves;
        std::string s;
        explicit Tr(std::string v) : s(std::move(v)) { ++live; }
        Tr(const Tr& o) : s(o.s) { ++live; ++copies; }
        Tr(Tr&& o) noexcept : s(std::move(o.s)) { ++live; ++moves; }
        Tr& operator=(const Tr&) = default;
        ~Tr() { --live; }
    };
    int Tr::live = 0, Tr::copies = 0, Tr::moves = 0;
    static std::string big(int i) { return std::string(40, 'a' + i % 26) + std::to_string(i); }
    int main() {
        {
            SmallVector<Tr, 2> v;
            CHECK(v.empty());
            for (int i = 0; i < 9; ++i) v.emplace_back(big(i));
            CHECK_EQ(v.size(), 9u); CHECK_EQ(v.capacity(), 16u); CHECK(!v.is_inline()); CHECK_EQ(Tr::live, 9);
            for (int i = 0; i < 9; ++i) CHECK(v[i].s == big(i));
            v.pop_back(); CHECK_EQ(Tr::live, 8);
            SmallVector<Tr, 2> c(v); CHECK_EQ(Tr::live, 16); CHECK(c[7].s == big(7));
            int m0 = Tr::moves, c0 = Tr::copies;
            SmallVector<Tr, 2> m(std::move(v));
            CHECK_EQ(Tr::moves, m0); CHECK_EQ(Tr::copies, c0); CHECK_EQ(v.size(), 0u); CHECK_EQ(v.capacity(), 2u);
            CHECK(v.is_inline()); CHECK_EQ(Tr::live, 16);
            v.emplace_back("reuse"); CHECK(v[0].s == "reuse");
            c = c; CHECK_EQ(c.size(), 8u); CHECK(c[0].s == big(0));
            c = m; CHECK_EQ(Tr::live, 17);
            m = std::move(v); CHECK_EQ(m.size(), 1u); CHECK(m[0].s == "reuse"); CHECK_EQ(Tr::live, 9);
            CHECK(v.empty()); CHECK(v.is_inline());
            c.clear(); CHECK_EQ(Tr::live, 1); CHECK(c.empty());
            CHECK_THROWS(c.pop_back()); CHECK_THROWS(c.at(0)); CHECK_THROWS(m.at(1)); CHECK(m.at(0).s == "reuse");
        }
        CHECK_EQ(Tr::live, 0);
        {
            SmallVector<Tr, 3> v;
            v.emplace_back("x"); v.emplace_back("y");
            SmallVector<Tr, 3> w(std::move(v));
            CHECK_EQ(w.size(), 2u); CHECK(w[1].s == "y"); CHECK(v.empty()); CHECK(w.is_inline());
            v.emplace_back("z"); v = std::move(w); CHECK_EQ(v.size(), 2u); CHECK(v[0].s == "x"); CHECK(w.empty());
            CHECK_EQ(Tr::live, 2);
            v.emplace_back(big(1)); v.push_back(v[0]); CHECK_EQ(v.size(), 4u); CHECK(v[3].s == "x"); CHECK(!v.is_inline());
            v.reserve(5); CHECK_EQ(v.capacity(), 6u); v.reserve(11); CHECK_EQ(v.capacity(), 11u);
            for (int i = 0; i < 20; ++i) v.push_back(v[i]);
            CHECK_EQ(v.size(), 24u); CHECK(v[23].s == v[19].s);
        }
        CHECK_EQ(Tr::live, 0);
        {
            SmallVector<std::unique_ptr<int>, 1> u;
            for (int i = 0; i < 6; ++i) u.push_back(std::make_unique<int>(i));
            int sum = 0;
            for (auto& p : u) sum += *p;
            CHECK_EQ(sum, 15);
            SmallVector<std::unique_ptr<int>, 1> u2(std::move(u)); CHECK_EQ(*u2[5], 5);
            const SmallVector<std::unique_ptr<int>, 1>& cr = u2; CHECK_EQ(*cr[0], 0);
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 1 arena
_AR_H = d('''
    #pragma once
    #include <cstddef>
    #include <vector>

    // Bump allocator over a list of blocks. Memory is released only by rewind() or destruction.
    class Arena {
    public:
        struct Mark { std::size_t block; std::size_t offset; };
        explicit Arena(std::size_t block_size);
        ~Arena();
        Arena(const Arena&) = delete;
        Arena& operator=(const Arena&) = delete;
        void* alloc(std::size_t n, std::size_t align = alignof(std::max_align_t));
        Mark mark() const;
        void rewind(Mark m);
        std::size_t block_count() const;
        std::size_t bytes_used() const;
    private:
        struct Block { unsigned char* mem; std::size_t size; std::size_t used; };
        std::size_t block_size_;
        std::vector<Block> blocks_;
    };
''')
_AR_BUG = d('''
    #include "arena.hpp"
    #include <new>
    #include <stdexcept>

    Arena::Arena(std::size_t block_size) : block_size_(block_size) {}
    Arena::~Arena() { for (auto& b : blocks_) delete[] b.mem; }

    void* Arena::alloc(std::size_t n, std::size_t align) {
        if (blocks_.empty() || blocks_.back().used + n > blocks_.back().size) {
            blocks_.push_back({new unsigned char[block_size_], block_size_, 0});
        }
        Block& b = blocks_.back();
        std::size_t off = (b.used + align - 1) / align * align;
        b.used = off + n;
        return b.mem + off;
    }

    Arena::Mark Arena::mark() const {
        return {blocks_.size(), blocks_.empty() ? 0 : blocks_.back().used};
    }

    void Arena::rewind(Mark m) {
        if (!blocks_.empty()) blocks_.back().used = m.offset;
    }

    std::size_t Arena::block_count() const { return blocks_.size(); }
    std::size_t Arena::bytes_used() const {
        std::size_t t = 0;
        for (auto& b : blocks_) t += b.used;
        return t;
    }
''')
_AR_FIX = d('''
    #include "arena.hpp"
    #include <cstdint>
    #include <new>
    #include <stdexcept>

    Arena::Arena(std::size_t block_size) : block_size_(block_size) {
        if (block_size == 0) throw std::invalid_argument("block_size must be positive");
    }
    Arena::~Arena() { for (auto& b : blocks_) ::operator delete(b.mem, std::align_val_t(64)); }

    static std::size_t pad_for(const unsigned char* base, std::size_t used, std::size_t align) {
        auto addr = reinterpret_cast<std::uintptr_t>(base) + used;
        return (align - addr % align) % align;
    }

    void* Arena::alloc(std::size_t n, std::size_t align) {
        if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("align must be a power of two");
        if (n == 0) n = 1;
        if (!blocks_.empty()) {
            Block& b = blocks_.back();
            std::size_t pad = pad_for(b.mem, b.used, align);
            if (pad <= b.size - b.used && n <= b.size - b.used - pad) {
                void* p = b.mem + b.used + pad;
                b.used += pad + n;
                return p;
            }
        }
        if (n > SIZE_MAX - align) throw std::bad_alloc();
        std::size_t size = n + align > block_size_ ? n + align : block_size_;
        auto* mem = static_cast<unsigned char*>(::operator new(size, std::align_val_t(64)));
        blocks_.push_back({mem, size, 0});
        Block& b = blocks_.back();
        std::size_t pad = pad_for(b.mem, 0, align);
        b.used = pad + n;
        return b.mem + pad;
    }

    Arena::Mark Arena::mark() const {
        return {blocks_.size(), blocks_.empty() ? 0 : blocks_.back().used};
    }

    void Arena::rewind(Mark m) {
        if (m.block > blocks_.size() || (m.block == blocks_.size() && m.block > 0 && m.offset > blocks_.back().used))
            throw std::invalid_argument("mark is newer than the arena state");
        while (blocks_.size() > m.block) {
            ::operator delete(blocks_.back().mem, std::align_val_t(64));
            blocks_.pop_back();
        }
        if (!blocks_.empty()) blocks_.back().used = m.offset;
    }

    std::size_t Arena::block_count() const { return blocks_.size(); }
    std::size_t Arena::bytes_used() const {
        std::size_t t = 0;
        for (auto& b : blocks_) t += b.used;
        return t;
    }
''')
TASKS.append(_t("bump-arena", "multi-bug", '''
    # Arena: fix alignment, oversize allocations and rewind

    `arena.hpp`/`arena.cpp` implement a bump allocator. Under AddressSanitizer it overflows its blocks. Fix it:

    - `alloc(n, align)`: `align` must be a non-zero power of two (else `std::invalid_argument`); the returned
      ADDRESS is a multiple of `align` (not just the offset inside the block). `n == 0` is treated as 1. Allocate
      from the current (last) block if the padded request fits; otherwise append a new block of
      `max(block_size, n + align)` bytes, so requests larger than `block_size` work. Blocks are never reused
      after a newer block has been appended.
    - `mark()` captures the state; `rewind(m)` frees every block appended after the mark and restores the
      current block's used size, so `block_count()` and `bytes_used()` return exactly what they were at the mark.
      Rewinding to a mark that is newer than the current state throws `std::invalid_argument`. Rewinding to the
      mark of an empty arena frees everything.
    - `bytes_used()` is the sum of used bytes (including alignment padding) over all blocks.
    - `Arena(0)` throws `std::invalid_argument`.
''', {"arena.hpp": _AR_H, "arena.cpp": _AR_BUG, "smoke.cpp": d('''
         #include "arena.hpp"
         #include <cstdio>
         int main() {
             Arena a(64);
             void* p = a.alloc(8, 8);
             if (!p || a.block_count() != 1) return 1;
             std::puts("OK");
         }
     ''')}, {"arena.cpp": _AR_FIX}, ["arena.cpp"], ["arena.hpp"], '''
    #include "check.hpp"
    #include "arena.hpp"
    #include <cstdint>
    #include <cstring>
    #include <stdexcept>
    static bool aligned(void* p, std::size_t a) { return reinterpret_cast<std::uintptr_t>(p) % a == 0; }
    int main() {
        CHECK_THROWS(Arena(0));
        Arena a(128);
        CHECK_EQ(a.block_count(), 0u); CHECK_EQ(a.bytes_used(), 0u);
        auto m0 = a.mark();
        void* p1 = a.alloc(3, 1); std::memset(p1, 1, 3);
        void* p2 = a.alloc(16, 32); CHECK(aligned(p2, 32)); std::memset(p2, 2, 16);
        void* p3 = a.alloc(0, 1); CHECK(p3 != nullptr);
        CHECK_EQ(a.block_count(), 1u);
        CHECK_THROWS(a.alloc(4, 3)); CHECK_THROWS(a.alloc(4, 0)); CHECK_THROWS(a.alloc(4, 24));
        auto m1 = a.mark(); std::size_t used1 = a.bytes_used();
        void* big = a.alloc(1000, 64); CHECK(aligned(big, 64)); std::memset(big, 3, 1000);
        CHECK_EQ(a.block_count(), 2u);
        void* p4 = a.alloc(8, 8); CHECK(aligned(p4, 8)); std::memset(p4, 4, 8);
        for (int i = 0; i < 200; ++i) { void* q = a.alloc(24, 8); CHECK(aligned(q, 8)); std::memset(q, i, 24); }
        CHECK(a.block_count() > 3);
        for (std::size_t al : {1u, 2u, 4u, 8u, 16u, 64u, 256u, 4096u}) {
            void* q = a.alloc(al * 3, al); CHECK(aligned(q, al)); std::memset(q, 7, al * 3);
        }
        a.rewind(m1);
        CHECK_EQ(a.block_count(), 1u); CHECK_EQ(a.bytes_used(), used1);
        unsigned char* c1 = static_cast<unsigned char*>(p1); CHECK_EQ(c1[2], 1);
        auto m2 = a.mark();
        a.rewind(m2); CHECK_EQ(a.bytes_used(), used1);
        void* x = a.alloc(8, 1); std::memset(x, 9, 8);
        CHECK_THROWS(a.rewind(Arena::Mark{5, 0}));
        auto m3 = a.mark();
        a.rewind(m1);
        CHECK_THROWS(a.rewind(m3));
        a.rewind(m0); CHECK_EQ(a.block_count(), 0u); CHECK_EQ(a.bytes_used(), 0u);
        {
            Arena t(16);
            for (int i = 0; i < 64; ++i) { void* q = t.alloc(16, 16); CHECK(aligned(q, 16)); std::memset(q, 1, 16); }
            void* huge = t.alloc(1 << 20, 4096); CHECK(aligned(huge, 4096)); std::memset(huge, 5, 1 << 20);
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 2 fixed point
_FX_H = d('''
    #pragma once
    #include <cstdint>
    #include <string>

    // Signed Q16.16 fixed-point number (raw value = real value * 65536).
    class Fixed {
    public:
        Fixed() = default;
        static Fixed from_raw(std::int32_t raw);
        static Fixed from_int(std::int32_t v);
        static Fixed from_double(double v);
        std::int32_t raw() const { return raw_; }
        double to_double() const;
        std::string to_string() const;
        Fixed operator+(Fixed o) const;
        Fixed operator-(Fixed o) const;
        Fixed operator*(Fixed o) const;
        Fixed operator/(Fixed o) const;
        bool operator==(Fixed o) const { return raw_ == o.raw_; }
        bool operator<(Fixed o) const { return raw_ < o.raw_; }
    private:
        std::int32_t raw_ = 0;
    };
''')
_FX_BUG = d('''
    #include "fixed.hpp"
    #include <cmath>
    #include <cstdio>
    #include <stdexcept>

    Fixed Fixed::from_raw(std::int32_t raw) { Fixed f; f.raw_ = raw; return f; }
    Fixed Fixed::from_int(std::int32_t v) { return from_raw(v << 16); }
    Fixed Fixed::from_double(double v) { return from_raw(static_cast<std::int32_t>(v * 65536.0)); }
    double Fixed::to_double() const { return raw_ / 65536.0; }

    std::string Fixed::to_string() const {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%d.%04d", raw_ >> 16, (raw_ & 0xFFFF) * 10000 / 65536);
        return buf;
    }

    Fixed Fixed::operator+(Fixed o) const { return from_raw(raw_ + o.raw_); }
    Fixed Fixed::operator-(Fixed o) const { return from_raw(raw_ - o.raw_); }
    Fixed Fixed::operator*(Fixed o) const { return from_raw((raw_ * o.raw_) >> 16); }
    Fixed Fixed::operator/(Fixed o) const { return from_raw((raw_ << 16) / o.raw_); }
''')
_FX_FIX = d('''
    #include "fixed.hpp"
    #include <cmath>
    #include <cstdio>
    #include <cstdlib>
    #include <limits>
    #include <stdexcept>

    static constexpr std::int64_t kMax = std::numeric_limits<std::int32_t>::max();
    static constexpr std::int64_t kMin = std::numeric_limits<std::int32_t>::min();
    static std::int32_t sat(std::int64_t v) { return static_cast<std::int32_t>(v > kMax ? kMax : v < kMin ? kMin : v); }
    // Round num/den to nearest, ties away from zero (den != 0).
    static std::int64_t div_round(std::int64_t num, std::int64_t den) {
        bool neg = (num < 0) != (den < 0);
        unsigned long long n = num < 0 ? 0ull - static_cast<unsigned long long>(num) : static_cast<unsigned long long>(num);
        unsigned long long d = den < 0 ? 0ull - static_cast<unsigned long long>(den) : static_cast<unsigned long long>(den);
        unsigned long long q = (n + d / 2) / d;
        if (q > static_cast<unsigned long long>(kMax) + 1) q = static_cast<unsigned long long>(kMax) + 1;
        return neg ? -static_cast<std::int64_t>(q) : static_cast<std::int64_t>(q);
    }

    Fixed Fixed::from_raw(std::int32_t raw) { Fixed f; f.raw_ = raw; return f; }
    Fixed Fixed::from_int(std::int32_t v) { return from_raw(sat(static_cast<std::int64_t>(v) * 65536)); }
    Fixed Fixed::from_double(double v) {
        if (std::isnan(v)) throw std::invalid_argument("NaN");
        double r = std::round(v * 65536.0);
        if (r >= 2147483647.0) return from_raw(static_cast<std::int32_t>(kMax));
        if (r <= -2147483648.0) return from_raw(static_cast<std::int32_t>(kMin));
        return from_raw(static_cast<std::int32_t>(r));
    }
    double Fixed::to_double() const { return raw_ / 65536.0; }

    std::string Fixed::to_string() const {
        std::int64_t r = raw_;
        bool neg = r < 0;
        unsigned long long a = neg ? static_cast<unsigned long long>(-r) : static_cast<unsigned long long>(r);
        unsigned long long scaled = (a * 10000ull + 32768ull) / 65536ull;  // 4 decimals, ties away from zero
        unsigned long long ip = scaled / 10000ull, fp = scaled % 10000ull;
        char buf[40];
        std::snprintf(buf, sizeof buf, "%s%llu.%04llu", (neg && scaled != 0) ? "-" : "", ip, fp);
        return buf;
    }

    Fixed Fixed::operator+(Fixed o) const { return from_raw(sat(static_cast<std::int64_t>(raw_) + o.raw_)); }
    Fixed Fixed::operator-(Fixed o) const { return from_raw(sat(static_cast<std::int64_t>(raw_) - o.raw_)); }
    Fixed Fixed::operator*(Fixed o) const {
        return from_raw(sat(div_round(static_cast<std::int64_t>(raw_) * o.raw_, 65536)));
    }
    Fixed Fixed::operator/(Fixed o) const {
        if (o.raw_ == 0) throw std::domain_error("division by zero");
        return from_raw(sat(div_round(static_cast<std::int64_t>(raw_) * 65536, o.raw_)));
    }
''')
TASKS.append(_t("q16-fixed", "multi-bug", '''
    # Fixed: make Q16.16 arithmetic exact and overflow-safe

    `fixed.hpp`/`fixed.cpp` implement a signed Q16.16 type (`raw = value * 65536` in an `int32_t`). Results are
    wrong for negatives and large values, and UBSan reports signed overflow. Required semantics:

    - Every operation saturates: a result above `INT32_MAX` raw becomes `INT32_MAX`, below `INT32_MIN` becomes
      `INT32_MIN`. No intermediate may overflow (compute in 64 bits).
    - `from_int(v)`: exact, saturating. `from_double(v)`: round `v * 65536` to the nearest integer, ties away
      from zero, saturating (`+inf`/`-inf` saturate); NaN throws `std::invalid_argument`.
    - `+`/`-`: exact sums, saturating. `*`: `raw_a * raw_b / 65536` rounded to nearest, ties away from zero.
      `/`: `raw_a * 65536 / raw_b` rounded the same way; division by zero throws `std::domain_error`.
    - `to_string()`: the value rounded to exactly 4 decimals (ties away from zero), e.g. `1.5000`, `-0.2500`,
      `-32768.0000`; a value that rounds to zero prints `0.0000` (never `-0.0000`).
''', {"fixed.hpp": _FX_H, "fixed.cpp": _FX_BUG, "smoke.cpp": d('''
         #include "fixed.hpp"
         #include <cstdio>
         int main() {
             Fixed a = Fixed::from_int(3), b = Fixed::from_int(2);
             if ((a + b).raw() != 5 * 65536 || (a * b).raw() != 6 * 65536) return 1;
             std::puts("OK");
         }
     ''')}, {"fixed.cpp": _FX_FIX}, ["fixed.cpp"], ["fixed.hpp"], '''
    #include "check.hpp"
    #include "fixed.hpp"
    #include <climits>
    #include <cmath>
    #include <cstdint>
    #include <limits>
    #include <random>
    #include <stdexcept>
    using F = Fixed;
    static long long rdiv(long long n, long long d) {  // nearest, ties away from zero (reference)
        long double q = static_cast<long double>(n) / d;
        long long t = n / d, r = n % d;
        long long a = r < 0 ? -r : r, ad = d < 0 ? -d : d;
        if (2 * a >= ad) t += ((n < 0) != (d < 0)) ? -1 : 1;
        (void)q;
        return t;
    }
    static int sat(long long v) { return v > INT_MAX ? INT_MAX : v < INT_MIN ? INT_MIN : static_cast<int>(v); }
    int main() {
        CHECK_EQ(F::from_int(-3).raw(), -3 * 65536); CHECK_EQ(F::from_int(40000).raw(), INT_MAX);
        CHECK_EQ(F::from_int(-40000).raw(), INT_MIN); CHECK_EQ(F::from_int(-32768).raw(), INT_MIN);
        CHECK_EQ(F::from_double(0.5).raw(), 32768); CHECK_EQ(F::from_double(-1.25).raw(), -81920);
        CHECK_EQ(F::from_double(1.0 / 131072).raw(), 1); CHECK_EQ(F::from_double(-1.0 / 131072).raw(), -1);
        CHECK_EQ(F::from_double(0.9 / 65536).raw(), 1); CHECK_EQ(F::from_double(1e12).raw(), INT_MAX);
        CHECK_EQ(F::from_double(-INFINITY).raw(), INT_MIN); CHECK_EQ(F::from_double(INFINITY).raw(), INT_MAX);
        CHECK_THROWS(F::from_double(NAN));
        CHECK_EQ((F::from_raw(INT_MAX) + F::from_raw(1)).raw(), INT_MAX);
        CHECK_EQ((F::from_raw(INT_MIN) - F::from_raw(1)).raw(), INT_MIN);
        CHECK_EQ((F::from_int(-3) * F::from_int(2)).raw(), -6 * 65536);
        CHECK_EQ((F::from_raw(1) * F::from_raw(32768)).raw(), 1);   // 0.5 rounds away from zero
        CHECK_EQ((F::from_raw(-1) * F::from_raw(32768)).raw(), -1);
        CHECK_EQ((F::from_raw(1) * F::from_raw(32767)).raw(), 0);
        CHECK_EQ((F::from_int(300) * F::from_int(300)).raw(), INT_MAX);
        CHECK_EQ((F::from_int(-300) * F::from_int(300)).raw(), INT_MIN);
        CHECK_EQ((F::from_int(1) / F::from_int(3)).raw(), 21845); CHECK_EQ((F::from_int(-2) / F::from_int(3)).raw(), -43691);
        CHECK_EQ((F::from_int(1) / F::from_raw(1)).raw(), INT_MAX); CHECK_EQ((F::from_raw(INT_MIN) / F::from_int(-1)).raw(), INT_MAX);
        CHECK_THROWS(F::from_int(1) / F::from_raw(0));
        CHECK(F::from_int(1).to_string() == "1.0000"); CHECK(F::from_double(1.5).to_string() == "1.5000");
        CHECK(F::from_double(-0.25).to_string() == "-0.2500"); CHECK(F::from_raw(INT_MIN).to_string() == "-32768.0000");
        CHECK(F::from_raw(INT_MAX).to_string() == "32768.0000"); CHECK(F::from_raw(-1).to_string() == "0.0000");
        CHECK(F::from_raw(3).to_string() == "0.0000"); CHECK(F::from_raw(4).to_string() == "0.0001");
        CHECK(F::from_raw(-4).to_string() == "-0.0001"); CHECK(F::from_raw(-65536 - 6554).to_string() == "-1.1000");
        CHECK(F::from_raw(0).to_string() == "0.0000"); CHECK(F::from_double(-2.99999).to_string() == "-3.0000");
        CHECK(F::from_int(2) < F::from_int(3)); CHECK(F::from_int(-3) < F::from_int(-2));
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> any(INT_MIN, INT_MAX), small(-200000, 200000);
        for (int i = 0; i < 20000; ++i) {
            int a = i % 2 ? any(rng) : small(rng), b = i % 3 ? any(rng) : small(rng);
            CHECK_EQ((F::from_raw(a) + F::from_raw(b)).raw(), sat(static_cast<long long>(a) + b));
            CHECK_EQ((F::from_raw(a) - F::from_raw(b)).raw(), sat(static_cast<long long>(a) - b));
            CHECK_EQ((F::from_raw(a) * F::from_raw(b)).raw(), sat(rdiv(static_cast<long long>(a) * b, 65536)));
            if (b != 0) CHECK_EQ((F::from_raw(a) / F::from_raw(b)).raw(), sat(rdiv(static_cast<long long>(a) * 65536, b)));
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 3 signal/slot
_SIG_BUG = d('''
    #pragma once
    #include <cstdint>
    #include <functional>
    #include <utility>
    #include <vector>

    // Signal with ordered slots. connect() returns an id that disconnect() accepts.
    template <class... Args>
    class Signal {
    public:
        using Slot = std::function<void(Args...)>;
        std::uint64_t connect(Slot s) {
            slots_.push_back({next_, std::move(s)});
            return next_++;
        }
        bool disconnect(std::uint64_t id) {
            for (auto it = slots_.begin(); it != slots_.end(); ++it) {
                if (it->first == id) { slots_.erase(it); return true; }
            }
            return false;
        }
        void emit(Args... args) {
            for (auto& s : slots_) s.second(args...);
        }
        std::size_t size() const { return slots_.size(); }
    private:
        std::uint64_t next_ = 1;
        std::vector<std::pair<std::uint64_t, Slot>> slots_;
    };
''')
_SIG_FIX = d('''
    #pragma once
    #include <cstdint>
    #include <functional>
    #include <memory>
    #include <utility>
    #include <vector>

    // Signal with ordered slots. connect() returns an id that disconnect() accepts.
    template <class... Args>
    class Signal {
        struct Entry { std::uint64_t id; std::shared_ptr<std::function<void(Args...)>> fn; bool alive; };
        struct State {
            std::uint64_t next = 1;
            std::vector<Entry> slots;
            int emitting = 0;
            bool dirty = false;
            bool dead = false;  // the owning Signal was destroyed (possibly by a slot during emit)
            bool disconnect(std::uint64_t id) {
                for (auto& e : slots) {
                    if (e.id == id && e.alive) {
                        e.alive = false;
                        dirty = true;
                        if (!emitting) compact();
                        return true;
                    }
                }
                return false;
            }
            void compact() {
                std::vector<Entry> keep;
                for (auto& e : slots) if (e.alive) keep.push_back(e);
                slots.swap(keep);
                dirty = false;
            }
        };
    public:
        using Slot = std::function<void(Args...)>;
        Signal() = default;
        Signal(const Signal&) = delete;
        Signal& operator=(const Signal&) = delete;
        ~Signal() { st_->dead = true; }

        class ScopedConnection {
        public:
            ScopedConnection() = default;
            ScopedConnection(std::weak_ptr<State> st, std::uint64_t id) : st_(std::move(st)), id_(id) {}
            ScopedConnection(ScopedConnection&& o) noexcept : st_(std::move(o.st_)), id_(o.id_) { o.id_ = 0; }
            ScopedConnection& operator=(ScopedConnection&& o) noexcept {
                if (this != &o) { reset(); st_ = std::move(o.st_); id_ = o.id_; o.id_ = 0; }
                return *this;
            }
            ScopedConnection(const ScopedConnection&) = delete;
            ScopedConnection& operator=(const ScopedConnection&) = delete;
            ~ScopedConnection() { reset(); }
            void reset() {
                if (id_ != 0) {
                    if (auto s = st_.lock()) s->disconnect(id_);
                }
                id_ = 0;
                st_.reset();
            }
            std::uint64_t id() const { return id_; }
        private:
            std::weak_ptr<State> st_;
            std::uint64_t id_ = 0;
        };

        std::uint64_t connect(Slot s) {
            std::uint64_t id = st_->next++;
            st_->slots.push_back({id, std::make_shared<Slot>(std::move(s)), true});
            return id;
        }
        ScopedConnection connect_scoped(Slot s) { return ScopedConnection(st_, connect(std::move(s))); }
        bool disconnect(std::uint64_t id) { return st_->disconnect(id); }
        void emit(Args... args) {
            std::shared_ptr<State> st = st_;  // keep the state alive even if the Signal is destroyed by a slot
            const std::size_t n = st->slots.size();
            ++st->emitting;
            struct Guard { State* s; ~Guard() { if (--s->emitting == 0 && s->dirty) s->compact(); } } g{st.get()};
            for (std::size_t i = 0; i < n && i < st->slots.size() && !st->dead; ++i) {
                if (!st->slots[i].alive) continue;
                auto fn = st->slots[i].fn;  // the slot may disconnect itself while running
                (*fn)(args...);
            }
        }
        std::size_t size() const {
            std::size_t c = 0;
            for (auto& e : st_->slots) c += e.alive;
            return c;
        }
    private:
        std::shared_ptr<State> st_ = std::make_shared<State>();
    };
''')
TASKS.append(_t("signal-slots", "multi-bug-extend", '''
    # Signal: make slot management re-entrant and add scoped connections

    `signal.hpp` implements `Signal<Args...>`. Real users connect and disconnect slots from inside slots, and
    ASan reports heap-use-after-free. Required behaviour:

    - `connect(slot)` returns a unique non-zero `std::uint64_t` id; `disconnect(id)` returns `true` if it removed
      a connected slot and `false` otherwise (unknown or already removed id). `size()` counts connected slots.
    - `emit(args...)` calls the slots in connection order. During an emit:
      - slots connected while emitting are NOT called by that emit (they are by later ones);
      - a slot disconnected while emitting is not called afterwards in that emit (even if it was not reached
        yet), and a slot may disconnect itself or others;
      - `emit` may be called recursively from a slot (each nested emit follows the same rules);
      - a slot may destroy the `Signal` object itself (for example by resetting a `unique_ptr` that owns it);
        the emit must then stop safely without touching freed memory.
    - Add `ScopedConnection connect_scoped(slot)`: a move-only RAII handle (nested type
      `Signal<Args...>::ScopedConnection`) that disconnects on destruction or `reset()`, exposes `id()` (0 when
      empty), and is safe if the Signal was destroyed first.
''', {"signal.hpp": _SIG_BUG, "smoke.cpp": d('''
         #include "signal.hpp"
         #include <cstdio>
         int main() {
             Signal<int> s;
             int total = 0;
             auto id = s.connect([&](int x) { total += x; });
             s.emit(2);
             if (total != 2 || !s.disconnect(id)) return 1;
             std::puts("OK");
         }
     ''')}, {"signal.hpp": _SIG_FIX}, [], ["signal.hpp"], '''
    #include "check.hpp"
    #include "signal.hpp"
    #include <memory>
    #include <string>
    #include <vector>
    int main() {
        {
            Signal<int, const std::string&> s;
            std::vector<std::string> log;
            auto a = s.connect([&](int x, const std::string& t) { log.push_back("a" + std::to_string(x) + t); });
            auto b = s.connect([&](int x, const std::string&) { log.push_back("b" + std::to_string(x)); });
            CHECK(a != 0 && b != 0 && a != b); CHECK_EQ(s.size(), 2u);
            s.emit(1, "!");
            CHECK(log == (std::vector<std::string>{"a1!", "b1"}));
            CHECK(s.disconnect(a)); CHECK(!s.disconnect(a)); CHECK(!s.disconnect(999)); CHECK(!s.disconnect(0));
            CHECK_EQ(s.size(), 1u);
        }
        {
            Signal<> s;
            std::vector<int> log;
            std::uint64_t ids[6] = {};
            ids[0] = s.connect([&] { log.push_back(0); for (int i = 0; i < 50; ++i) s.connect([&] { log.push_back(100); }); });
            ids[1] = s.connect([&] { log.push_back(1); s.disconnect(ids[1]); s.disconnect(ids[3]); });
            ids[2] = s.connect([&] { log.push_back(2); });
            ids[3] = s.connect([&] { log.push_back(3); });
            s.emit();
            CHECK(log == (std::vector<int>{0, 1, 2})); CHECK_EQ(s.size(), 52u);
            log.clear();
            CHECK(s.disconnect(ids[0]));
            s.emit();
            CHECK_EQ(log.size(), 51u); CHECK_EQ(log[0], 2); CHECK_EQ(log[50], 100);
        }
        {
            Signal<int> s;
            std::vector<int> log;
            s.connect([&](int d) { log.push_back(d); if (d < 3) s.emit(d + 1); });
            auto late = s.connect([&](int d) { log.push_back(10 + d); });
            s.emit(0);
            CHECK(log == (std::vector<int>{0, 1, 2, 3, 13, 12, 11, 10}));
            log.clear();
            std::uint64_t self = 0;
            self = s.connect([&](int d) { if (d == 0) { s.disconnect(late); s.emit(5); } log.push_back(100 + d); });
            s.emit(3);
            CHECK(log == (std::vector<int>{3, 13, 103}));
            log.clear();
            s.disconnect(1);
            s.emit(0);
            CHECK(log == (std::vector<int>{10, 105, 100}));
            (void)self;
        }
        {
            auto owner = std::make_unique<Signal<>>();
            int calls = 0;
            owner->connect([&] { ++calls; owner.reset(); });
            owner->connect([&] { ++calls; });
            owner->emit();
            CHECK_EQ(calls, 1); CHECK(owner == nullptr);
        }
        {
            Signal<int> s;
            int hits = 0;
            {
                auto c = s.connect_scoped([&](int) { ++hits; });
                CHECK(c.id() != 0); CHECK_EQ(s.size(), 1u);
                s.emit(1);
                auto moved = std::move(c);
                CHECK_EQ(c.id(), 0u); CHECK_EQ(s.size(), 1u);
                s.emit(1);
            }
            CHECK_EQ(s.size(), 0u); s.emit(1); CHECK_EQ(hits, 2);
            Signal<int>::ScopedConnection keep;
            CHECK_EQ(keep.id(), 0u);
            {
                Signal<int> tmp;
                keep = tmp.connect_scoped([&](int) { ++hits; });
                tmp.emit(0);
            }
            keep.reset(); CHECK_EQ(keep.id(), 0u); CHECK_EQ(hits, 3);
            auto k2 = s.connect_scoped([&](int) { hits += 10; });
            auto k3 = s.connect_scoped([&](int) { hits += 100; });
            k2 = std::move(k3);
            s.emit(0); CHECK_EQ(hits, 103); CHECK_EQ(s.size(), 1u);
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 4 base64
_B64_H = d('''
    #pragma once
    #include <cstdint>
    #include <stdexcept>
    #include <string>
    #include <vector>

    enum class B64 { Standard, Url };
    struct B64Error : std::runtime_error { using std::runtime_error::runtime_error; };

    std::string b64_encode(const std::vector<std::uint8_t>& data, B64 alphabet = B64::Standard);
    std::vector<std::uint8_t> b64_decode(const std::string& text, B64 alphabet = B64::Standard);
''')
_B64_STUB = d('''
    #include "b64.hpp"

    std::string b64_encode(const std::vector<std::uint8_t>&, B64) { throw B64Error("not implemented"); }
    std::vector<std::uint8_t> b64_decode(const std::string&, B64) { throw B64Error("not implemented"); }
''')
_B64_FIX = d('''
    #include "b64.hpp"

    static const char* table(B64 a) {
        return a == B64::Standard ? "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
                                  : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    }

    std::string b64_encode(const std::vector<std::uint8_t>& data, B64 a) {
        const char* t = table(a);
        std::string out;
        std::size_t i = 0;
        for (; i + 3 <= data.size(); i += 3) {
            std::uint32_t v = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
            out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63]; out += t[v & 63];
        }
        std::size_t rest = data.size() - i;
        if (rest == 1) {
            std::uint32_t v = data[i] << 16;
            out += t[v >> 18]; out += t[(v >> 12) & 63];
            if (a == B64::Standard) out += "==";
        } else if (rest == 2) {
            std::uint32_t v = (data[i] << 16) | (data[i + 1] << 8);
            out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63];
            if (a == B64::Standard) out += '=';
        }
        return out;
    }

    std::vector<std::uint8_t> b64_decode(const std::string& text, B64 a) {
        int rev[256];
        for (int& r : rev) r = -1;
        const char* t = table(a);
        for (int i = 0; i < 64; ++i) rev[static_cast<unsigned char>(t[i])] = i;
        std::string s = text;
        if (a == B64::Standard) {
            if (s.size() % 4 != 0) throw B64Error("length must be a multiple of 4");
            std::size_t pad = 0;
            while (pad < 2 && pad < s.size() && s[s.size() - 1 - pad] == '=') ++pad;
            s.resize(s.size() - pad);
        }
        if (s.size() % 4 == 1) throw B64Error("bad length");
        std::vector<std::uint8_t> out;
        std::uint32_t acc = 0;
        int bits = 0;
        for (char c : s) {
            int v = rev[static_cast<unsigned char>(c)];
            if (v < 0) throw B64Error("invalid character");
            acc = (acc << 6) | static_cast<std::uint32_t>(v);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFF));
            }
        }
        if (bits > 0 && (acc & ((1u << bits) - 1)) != 0) throw B64Error("non-zero trailing bits");
        return out;
    }
''')
TASKS.append(_t("b64-codec", "implement", '''
    # b64: implement strict Base64 (RFC 4648)

    Implement `b64_encode` and `b64_decode` in `b64.cpp` (declarations in `b64.hpp`).

    - `B64::Standard` uses `A-Z a-z 0-9 + /` and always pads with `=` to a multiple of 4 characters.
      `B64::Url` uses `- _` instead of `+ /` and never pads.
    - Decoding is strict and throws `B64Error` on: any character outside the alphabet (including whitespace, and
      `=` anywhere except as the final one or two characters of a Standard input), a Standard input whose length is
      not a multiple of 4, more than two `=`, a Url input containing `=`, an impossible length (one leftover
      character), or non-canonical input whose unused trailing bits are not zero (`"QR=="` is rejected because
      `"QQ=="` is the canonical encoding of the same byte).
    - Empty input encodes to `""` and `""` decodes to no bytes in both alphabets.
''', {"b64.hpp": _B64_H, "b64.cpp": _B64_STUB, "smoke.cpp": d('''
         #include "b64.hpp"
         #include <cstdio>
         int main() {
             std::vector<std::uint8_t> m = {'M', 'a', 'n'};
             if (b64_encode(m) != "TWFu" || b64_decode("TWFu") != m) return 1;
             std::puts("OK");
         }
     ''')}, {"b64.cpp": _B64_FIX}, ["b64.cpp"], ["b64.hpp"], '''
    #include "check.hpp"
    #include "b64.hpp"
    #include <random>
    using V = std::vector<std::uint8_t>;
    static V bytes(const std::string& s) { return V(s.begin(), s.end()); }
    int main() {
        CHECK(b64_encode({}) == ""); CHECK(b64_decode("").empty()); CHECK(b64_decode("", B64::Url).empty());
        CHECK(b64_encode(bytes("f")) == "Zg=="); CHECK(b64_encode(bytes("fo")) == "Zm8=");
        CHECK(b64_encode(bytes("foo")) == "Zm9v"); CHECK(b64_encode(bytes("foob")) == "Zm9vYg==");
        CHECK(b64_encode(bytes("fooba")) == "Zm9vYmE="); CHECK(b64_encode(bytes("foobar")) == "Zm9vYmFy");
        CHECK(b64_encode(bytes("f"), B64::Url) == "Zg"); CHECK(b64_encode(V{0xfb, 0xff}, B64::Url) == "-_8");
        CHECK(b64_encode(V{0xfb, 0xff}) == "+/8="); CHECK(b64_encode(V{0, 0, 0}) == "AAAA");
        CHECK(b64_decode("Zm9vYmE=") == bytes("fooba")); CHECK(b64_decode("-_8", B64::Url) == (V{0xfb, 0xff}));
        CHECK(b64_decode("Zg", B64::Url) == bytes("f"));
        for (const char* bad : {"Zg", "Zg=", "Zm9v=", "Z===", "====", "Zm 9v", "Zm9v\\n", "Zg=a", "Z=g=", "-_8=",
                                "QR==", "Zm9=", "Zh==", "AB==", "*AAA", "Zm8=Zm8="}) {
            CHECK_THROWS(b64_decode(bad));
        }
        for (const char* bad : {"Zg==", "+/8", "Z", "Zh", "Zm9vY", "Zm=8", "Zm9v Yg"}) CHECK_THROWS(b64_decode(bad, B64::Url));
        CHECK(b64_decode("QQ==") == bytes("A"));
        std::string hi("\\x80\\xff", 2); CHECK_THROWS(b64_decode(hi));
        std::mt19937 rng(1);
        for (int n = 0; n < 300; ++n) {
            V v(n % 37);
            for (auto& b : v) b = static_cast<std::uint8_t>(rng());
            for (B64 a : {B64::Standard, B64::Url}) {
                std::string e = b64_encode(v, a);
                CHECK(b64_decode(e, a) == v);
                if (a == B64::Standard) CHECK_EQ(e.size() % 4, 0u);
                if (a == B64::Url) CHECK(e.find('=') == std::string::npos);
            }
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 5 scheduler
_SCH_H_BUG = d('''
    #pragma once
    #include <cstdint>
    #include <optional>
    #include <queue>
    #include <string>
    #include <vector>

    // Job queue: highest priority first; ties by earliest deadline, then by insertion order.
    class Scheduler {
    public:
        void add(const std::string& id, int priority, std::int64_t deadline);
        bool cancel(const std::string& id);
        std::optional<std::string> pop();
        std::size_t size() const;
    private:
        struct Job { std::string id; int priority; std::int64_t deadline; std::uint64_t seq; };
        struct Cmp { bool operator()(const Job& a, const Job& b) const { return a.priority > b.priority; } };
        std::priority_queue<Job, std::vector<Job>, Cmp> heap_;
        std::vector<std::string> cancelled_;
        std::uint64_t seq_ = 0;
    };
''')
_SCH_BUG = d('''
    #include "scheduler.hpp"
    #include <algorithm>

    void Scheduler::add(const std::string& id, int priority, std::int64_t deadline) {
        heap_.push({id, priority, deadline, seq_++});
    }

    bool Scheduler::cancel(const std::string& id) {
        cancelled_.push_back(id);
        return true;
    }

    std::optional<std::string> Scheduler::pop() {
        while (!heap_.empty()) {
            Job j = heap_.top();
            heap_.pop();
            if (std::find(cancelled_.begin(), cancelled_.end(), j.id) == cancelled_.end()) return j.id;
        }
        return std::nullopt;
    }

    std::size_t Scheduler::size() const { return heap_.size(); }
''')
_SCH_FIX = d('''
    #include "scheduler.hpp"
    #include <stdexcept>

    void Scheduler::add(const std::string& id, int priority, std::int64_t deadline) {
        if (live_.count(id)) throw std::invalid_argument("duplicate id: " + id);
        std::uint64_t s = seq_++;
        live_[id] = {s, 0};
        deadline_[id] = deadline;
        heap_.push({id, priority, deadline, s, 0});
    }

    bool Scheduler::cancel(const std::string& id) {
        deadline_.erase(id);
        return live_.erase(id) > 0;
    }

    bool Scheduler::reprioritize(const std::string& id, int priority) {
        auto it = live_.find(id);
        if (it == live_.end()) return false;
        it->second.version += 1;
        heap_.push({id, priority, deadline_[id], it->second.seq, it->second.version});
        return true;
    }

    std::optional<std::string> Scheduler::pop() {
        while (!heap_.empty()) {
            Job j = heap_.top();
            heap_.pop();
            auto it = live_.find(j.id);
            if (it != live_.end() && it->second.seq == j.seq && it->second.version == j.version) {
                live_.erase(it);
                deadline_.erase(j.id);
                return j.id;
            }
        }
        return std::nullopt;
    }

    std::size_t Scheduler::size() const { return live_.size(); }
''')
_SCH_H_FIX = d('''
    #pragma once
    #include <cstdint>
    #include <optional>
    #include <queue>
    #include <string>
    #include <unordered_map>
    #include <vector>

    // Job queue: highest priority first; ties by earliest deadline, then by insertion order.
    class Scheduler {
    public:
        void add(const std::string& id, int priority, std::int64_t deadline);
        bool cancel(const std::string& id);
        bool reprioritize(const std::string& id, int priority);
        std::optional<std::string> pop();
        std::size_t size() const;
    private:
        struct Job { std::string id; int priority; std::int64_t deadline; std::uint64_t seq; std::uint64_t version; };
        struct Cmp {
            bool operator()(const Job& a, const Job& b) const {
                if (a.priority != b.priority) return a.priority < b.priority;
                if (a.deadline != b.deadline) return a.deadline > b.deadline;
                return a.seq > b.seq;
            }
        };
        struct Live { std::uint64_t seq; std::uint64_t version; };
        std::priority_queue<Job, std::vector<Job>, Cmp> heap_;
        std::unordered_map<std::string, Live> live_;
        std::unordered_map<std::string, std::int64_t> deadline_;
        std::uint64_t seq_ = 0;
    };
''')
TASKS.append(_t("job-scheduler", "multi-bug-extend", '''
    # Scheduler: fix ordering and cancellation, add reprioritize

    `scheduler.hpp`/`scheduler.cpp` implement a job queue used by a build farm. Required behaviour:

    - `pop()` returns the id of the job with the highest priority; ties go to the earliest deadline, then to the
      job added first. It returns `std::nullopt` when empty. A popped job is gone.
    - `add(id, priority, deadline)` throws `std::invalid_argument` if a job with that id is currently queued
      (an id may be reused after its job was popped or cancelled).
    - `cancel(id)` returns `true` only if it removed a queued job. Cancelling must not affect a job added later
      under the same id.
    - `size()` is the number of queued jobs (cancelled and popped jobs do not count).
    - New: `bool reprioritize(id, priority)` changes a queued job's priority, keeping its deadline and its original
      insertion order for tie-breaking; returns `false` if the job is not queued.
    - Tests push ~200k jobs and mix in cancels and reprioritizations: every operation must be O(log n) amortized.
''', {"scheduler.hpp": _SCH_H_BUG, "scheduler.cpp": _SCH_BUG, "smoke.cpp": d('''
         #include "scheduler.hpp"
         #include <cstdio>
         int main() {
             Scheduler s;
             s.add("low", 1, 10);
             s.add("high", 5, 10);
             if (s.pop() != std::optional<std::string>("high")) return 1;
             std::puts("OK");
         }
     ''')}, {"scheduler.hpp": _SCH_H_FIX, "scheduler.cpp": _SCH_FIX}, ["scheduler.cpp"], ["scheduler.hpp"], '''
    #include "check.hpp"
    #include "scheduler.hpp"
    #include <chrono>
    #include <map>
    #include <random>
    #include <set>
    #include <tuple>
    using O = std::optional<std::string>;
    int main() {
        Scheduler s;
        CHECK(s.pop() == std::nullopt); CHECK_EQ(s.size(), 0u);
        s.add("a", 1, 50); s.add("b", 3, 90); s.add("c", 3, 20); s.add("d", 3, 20); s.add("e", 1, 50);
        CHECK_THROWS(s.add("a", 9, 9)); CHECK_EQ(s.size(), 5u);
        CHECK(s.pop() == O("c")); CHECK(s.pop() == O("d")); CHECK(s.pop() == O("b"));
        CHECK(s.cancel("a")); CHECK(!s.cancel("a")); CHECK(!s.cancel("zzz")); CHECK_EQ(s.size(), 1u);
        s.add("a", 0, 1); CHECK_EQ(s.size(), 2u);
        CHECK(s.pop() == O("e")); CHECK(s.pop() == O("a")); CHECK(s.pop() == std::nullopt); CHECK_EQ(s.size(), 0u);
        s.add("x", 5, 5); s.add("y", 5, 5); s.add("z", 5, 5);
        CHECK(s.reprioritize("z", 9)); CHECK(!s.reprioritize("nope", 1));
        CHECK(s.reprioritize("x", 1)); CHECK(s.reprioritize("x", 5));
        CHECK(s.pop() == O("z")); CHECK(s.pop() == O("x")); CHECK(s.pop() == O("y"));
        s.add("p", 1, 1); CHECK(s.cancel("p")); s.add("p", 2, 2); CHECK(s.pop() == O("p")); CHECK(s.pop() == std::nullopt);
        s.add("q", 1, 1); s.pop(); s.add("q", 1, 1); CHECK_EQ(s.size(), 1u); CHECK(s.cancel("q")); CHECK_EQ(s.size(), 0u);
        CHECK(!s.reprioritize("q", 3));
        // randomized against a std::set model
        std::mt19937 rng(3);
        Scheduler r;
        std::set<std::tuple<int, long long, unsigned long long, std::string>> model;  // (-prio, deadline, seq, id)
        std::map<std::string, std::tuple<int, long long, unsigned long long>> info;
        unsigned long long seq = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200000; ++i) {
            int op = rng() % 10;
            std::string id = "j" + std::to_string(rng() % 50000);
            if (op < 5) {
                if (info.count(id)) { CHECK_THROWS(r.add(id, 0, 0)); continue; }
                int p = rng() % 20; long long dl = rng() % 1000;
                r.add(id, p, dl); info[id] = {p, dl, seq}; model.insert({-p, dl, seq, id}); ++seq;
            } else if (op < 7) {
                bool had = info.count(id) > 0;
                CHECK_EQ(r.cancel(id), had);
                if (had) { auto [p, dl, sq] = info[id]; model.erase({-p, dl, sq, id}); info.erase(id); }
            } else if (op < 8) {
                int np = rng() % 20; bool had = info.count(id) > 0;
                CHECK_EQ(r.reprioritize(id, np), had);
                if (had) { auto& [p, dl, sq] = info[id]; model.erase({-p, dl, sq, id}); p = np; model.insert({-p, dl, sq, id}); }
            } else {
                O got = r.pop();
                if (model.empty()) { CHECK(got == std::nullopt); continue; }
                auto top = *model.begin(); model.erase(model.begin()); info.erase(std::get<3>(top));
                CHECK(got == O(std::get<3>(top)));
            }
            if (i % 1000 == 0) CHECK_EQ(r.size(), model.size());
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(secs < 12.0);
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 6 bitmap allocator
_BM_H = d('''
    #pragma once
    #include <cstddef>
    #include <cstdint>
    #include <vector>

    // First-fit allocator of contiguous runs of slots, tracked one bit per slot.
    class BitmapAlloc {
    public:
        explicit BitmapAlloc(std::size_t slots);
        long long alloc(std::size_t count);          // start index of the run, or -1
        void free(std::size_t start, std::size_t count);
        std::size_t free_count() const;
        std::size_t largest_free_run() const;
        bool is_used(std::size_t slot) const;
    private:
        std::size_t n_;
        std::vector<std::uint64_t> words_;
    };
''')
_BM_BUG = d('''
    #include "bitmap_alloc.hpp"
    #include <stdexcept>

    BitmapAlloc::BitmapAlloc(std::size_t slots) : n_(slots), words_(slots / 64) {}

    bool BitmapAlloc::is_used(std::size_t i) const { return (words_[i / 64] >> (i % 64)) & 1; }

    long long BitmapAlloc::alloc(std::size_t count) {
        std::size_t run = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            run = is_used(i) ? 0 : run + 1;
            if (run == count) {
                std::size_t start = i - count;
                for (std::size_t j = start; j < start + count; ++j) words_[j / 64] |= 1u << (j % 64);
                return static_cast<long long>(start);
            }
        }
        return -1;
    }

    void BitmapAlloc::free(std::size_t start, std::size_t count) {
        for (std::size_t j = start; j < start + count; ++j) words_[j / 64] &= ~(1u << (j % 64));
    }

    std::size_t BitmapAlloc::free_count() const {
        std::size_t c = 0;
        for (std::size_t i = 0; i < n_; ++i) c += !is_used(i);
        return c;
    }

    std::size_t BitmapAlloc::largest_free_run() const {
        std::size_t best = 0, run = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            run = is_used(i) ? 0 : run + 1;
            if (run > best) best = run;
        }
        return best;
    }
''')
_BM_FIX = d('''
    #include "bitmap_alloc.hpp"
    #include <stdexcept>

    BitmapAlloc::BitmapAlloc(std::size_t slots) : n_(slots), words_((slots + 63) / 64) {}

    bool BitmapAlloc::is_used(std::size_t i) const {
        if (i >= n_) throw std::out_of_range("slot");
        return (words_[i / 64] >> (i % 64)) & 1;
    }

    long long BitmapAlloc::alloc(std::size_t count) {
        if (count == 0 || count > n_) return -1;
        std::size_t run = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            if (run == 0 && i % 64 == 0 && words_[i / 64] == ~0ull && i + 64 <= n_) { i += 63; continue; }
            run = ((words_[i / 64] >> (i % 64)) & 1) ? 0 : run + 1;
            if (run == count) {
                std::size_t start = i + 1 - count;
                for (std::size_t j = start; j <= i; ++j) words_[j / 64] |= 1ull << (j % 64);
                return static_cast<long long>(start);
            }
        }
        return -1;
    }

    void BitmapAlloc::free(std::size_t start, std::size_t count) {
        if (count == 0 || start >= n_ || count > n_ - start) throw std::out_of_range("free range");
        for (std::size_t j = start; j < start + count; ++j)
            if (!((words_[j / 64] >> (j % 64)) & 1)) throw std::logic_error("double free");
        for (std::size_t j = start; j < start + count; ++j) words_[j / 64] &= ~(1ull << (j % 64));
    }

    std::size_t BitmapAlloc::free_count() const {
        std::size_t used = 0;
        for (std::uint64_t w : words_) used += static_cast<std::size_t>(__builtin_popcountll(w));
        return n_ - used;
    }

    std::size_t BitmapAlloc::largest_free_run() const {
        std::size_t best = 0, run = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            run = ((words_[i / 64] >> (i % 64)) & 1) ? 0 : run + 1;
            if (run > best) best = run;
        }
        return best;
    }
''')
TASKS.append(_t("bitmap-alloc", "multi-bug", '''
    # BitmapAlloc: fix the slot allocator

    `bitmap_alloc.hpp`/`bitmap_alloc.cpp` hand out runs of contiguous slots (think disk blocks), one bit per slot.
    It corrupts memory and returns overlapping runs. Required behaviour:

    - `BitmapAlloc(n)` manages slots `0..n-1` (any `n`, not just multiples of 64; `n == 0` is valid).
    - `alloc(count)` marks and returns the start of the FIRST (lowest-index) run of `count` free slots, or `-1`
      if none exists or `count == 0`.
    - `free(start, count)` releases a run. It throws `std::out_of_range` if `count == 0` or the range leaves
      `0..n-1` (watch for overflow in `start + count`), and `std::logic_error` if any slot in the range is
      already free (double free); in both cases nothing changes.
    - `free_count()`, `largest_free_run()`, `is_used(slot)` (throws `std::out_of_range` past the end).
    - Tests use up to 2^20 slots with thousands of operations; `free_count()` must not scan slot by slot.
''', {"bitmap_alloc.hpp": _BM_H, "bitmap_alloc.cpp": _BM_BUG, "smoke.cpp": d('''
         #include "bitmap_alloc.hpp"
         #include <cstdio>
         int main() {
             BitmapAlloc a(128);
             if (a.alloc(10) != 0 || a.alloc(5) != 10 || a.free_count() != 113) return 1;
             std::puts("OK");
         }
     ''')}, {"bitmap_alloc.cpp": _BM_FIX}, ["bitmap_alloc.cpp"], ["bitmap_alloc.hpp"], '''
    #include "check.hpp"
    #include "bitmap_alloc.hpp"
    #include <cstdint>
    #include <random>
    #include <stdexcept>
    #include <vector>
    int main() {
        BitmapAlloc z(0); CHECK_EQ(z.alloc(1), -1); CHECK_EQ(z.free_count(), 0u); CHECK_THROWS(z.is_used(0));
        BitmapAlloc a(100);
        CHECK_EQ(a.alloc(0), -1); CHECK_EQ(a.alloc(101), -1);
        CHECK_EQ(a.alloc(60), 0); CHECK_EQ(a.alloc(10), 60); CHECK_EQ(a.alloc(30), 70); CHECK_EQ(a.alloc(1), -1);
        CHECK_EQ(a.free_count(), 0u); CHECK_EQ(a.largest_free_run(), 0u);
        a.free(60, 10); CHECK_EQ(a.free_count(), 10u); CHECK(!a.is_used(63)); CHECK(!a.is_used(64)); CHECK(a.is_used(70));
        CHECK_THROWS(a.free(60, 1)); CHECK_THROWS(a.free(59, 2)); CHECK_EQ(a.free_count(), 10u); CHECK(a.is_used(59));
        CHECK_THROWS(a.free(99, 2)); CHECK_THROWS(a.free(0, 0)); CHECK_THROWS(a.free(100, 1));
        CHECK_THROWS(a.free(1, SIZE_MAX)); CHECK_THROWS(a.is_used(100));
        CHECK_EQ(a.alloc(4), 60); CHECK_EQ(a.alloc(6), 64); CHECK_EQ(a.alloc(1), -1);
        a.free(0, 60); a.free(70, 30); CHECK_EQ(a.largest_free_run(), 60u); CHECK_EQ(a.alloc(61), -1);
        CHECK_EQ(a.alloc(30), 0);
        BitmapAlloc b(1 << 16);
        std::vector<char> model(1 << 16, 0);
        std::mt19937 rng(9);
        std::vector<std::pair<std::size_t, std::size_t>> held;
        for (int i = 0; i < 3000; ++i) {
            if (held.empty() || rng() % 3) {
                std::size_t c = 1 + rng() % 200;
                long long got = b.alloc(c);
                std::size_t run = 0; long long want = -1;
                for (std::size_t j = 0; j < model.size(); ++j) { run = model[j] ? 0 : run + 1; if (run == c) { want = (long long)(j + 1 - c); break; } }
                CHECK_EQ(got, want);
                if (got >= 0) { for (std::size_t j = 0; j < c; ++j) model[got + j] = 1; held.push_back({(std::size_t)got, c}); }
            } else {
                std::size_t k = rng() % held.size();
                b.free(held[k].first, held[k].second);
                for (std::size_t j = 0; j < held[k].second; ++j) model[held[k].first + j] = 0;
                held.erase(held.begin() + k);
            }
            if (i % 100 == 0) {
                std::size_t fc = 0; for (char m : model) fc += !m;
                CHECK_EQ(b.free_count(), fc);
            }
        }
        for (int i = 0; i < 20000; ++i) { CHECK(b.free_count() <= (1u << 16)); }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 7 paths
_PATH_H = d('''
    #pragma once
    #include <string>

    // Purely lexical POSIX path helpers (no filesystem access).
    std::string normalize(const std::string& path);
    std::string join(const std::string& base, const std::string& rel);
    std::string relative(const std::string& from, const std::string& to);
''')
_PATH_STUB = d('''
    #include "paths.hpp"
    #include <stdexcept>

    std::string normalize(const std::string& path) { return path; }
    std::string join(const std::string& base, const std::string& rel) { return base + "/" + rel; }
    std::string relative(const std::string&, const std::string&) { throw std::logic_error("not implemented"); }
''')
_PATH_FIX = d('''
    #include "paths.hpp"
    #include <stdexcept>
    #include <vector>

    static std::vector<std::string> split(const std::string& p) {
        std::vector<std::string> parts;
        std::size_t start = 0;
        while (start <= p.size()) {
            std::size_t slash = p.find('/', start);
            if (slash == std::string::npos) slash = p.size();
            if (slash > start) parts.emplace_back(p, start, slash - start);
            start = slash + 1;
        }
        return parts;
    }

    std::string normalize(const std::string& path) {
        if (path.empty()) return ".";
        bool abs = path[0] == '/';
        std::vector<std::string> st;
        for (auto& s : split(path)) {
            if (s == ".") continue;
            if (s == "..") {
                if (!st.empty() && st.back() != "..") st.pop_back();
                else if (!abs) st.push_back("..");
            } else {
                st.push_back(s);
            }
        }
        std::string out = abs ? "/" : "";
        for (std::size_t i = 0; i < st.size(); ++i) out += (i ? "/" : "") + st[i];
        if (out.empty()) out = ".";
        return out;
    }

    std::string join(const std::string& base, const std::string& rel) {
        if (!rel.empty() && rel[0] == '/') return normalize(rel);
        if (base.empty()) return normalize(rel);
        return normalize(base + "/" + rel);
    }

    std::string relative(const std::string& from, const std::string& to) {
        if (from.empty() || to.empty() || from[0] != '/' || to[0] != '/') throw std::invalid_argument("absolute paths required");
        auto a = split(normalize(from)), b = split(normalize(to));
        std::size_t i = 0;
        while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
        std::string out;
        for (std::size_t k = i; k < a.size(); ++k) out += out.empty() ? ".." : "/..";
        for (std::size_t k = i; k < b.size(); ++k) out += (out.empty() ? "" : "/") + b[k];
        return out.empty() ? "." : out;
    }
''')
TASKS.append(_t("lexical-paths", "implement", '''
    # paths: implement lexical POSIX path helpers

    Implement the three functions in `paths.cpp` (declared in `paths.hpp`). They are purely lexical: never touch
    the filesystem and never resolve symlinks.

    - `normalize(p)`: collapse repeated `/`, drop `.` segments and trailing `/`, and resolve `name/..` pairs.
      In an absolute path, `..` at the root stays at the root (`/../a` -> `/a`). In a relative path, leading
      `..` segments that cannot be resolved are kept (`a/../../b` -> `../b`). An empty result is `.` for a
      relative path and `/` for an absolute one; `normalize("")` is `.`.
    - `join(base, rel)`: if `rel` is absolute the result is `normalize(rel)`; otherwise `normalize(base + "/" + rel)`
      (an empty `base` means just `normalize(rel)`).
    - `relative(from, to)`: both must be absolute (else `std::invalid_argument`); returns the normalized relative
      path that leads from directory `from` to `to`, using `..` segments as needed, or `.` when they are the same
      directory. Segment comparison is exact and case-sensitive (`/ab` is not inside `/a`).
''', {"paths.hpp": _PATH_H, "paths.cpp": _PATH_STUB, "smoke.cpp": d('''
         #include "paths.hpp"
         #include <cstdio>
         int main() {
             if (normalize("/a/./b/../c/") != "/a/c") return 1;
             std::puts("OK");
         }
     ''')}, {"paths.cpp": _PATH_FIX}, ["paths.cpp"], ["paths.hpp"], '''
    #include "check.hpp"
    #include "paths.hpp"
    #include <stdexcept>
    #include <string>
    #define N(in, out) CHECK(normalize(in) == std::string(out))
    int main() {
        N("", "."); N(".", "."); N("./", "."); N("/", "/"); N("//", "/"); N("///a//b///", "/a/b"); N("/..", "/");
        N("/../..//a", "/a"); N("a/..", "."); N("a/../..", ".."); N("a/../../b/./c/..", "../b"); N("../../x", "../../x");
        N("./a/./b/.", "a/b"); N("/a/b/c/../../d", "/a/d"); N("a/b/../../../..", "../.."); N(".a/..b/...", ".a/..b/...");
        N("/a/./../b", "/b"); N("..", ".."); N("../a/..", ".."); N("a//b", "a/b");
        CHECK(join("/usr", "bin") == "/usr/bin"); CHECK(join("/usr/", "/etc/x/") == "/etc/x"); CHECK(join("", "a/./b") == "a/b");
        CHECK(join("a/b", "../../..") == ".."); CHECK(join("/a", "../../b") == "/b"); CHECK(join("x", "") == "x");
        CHECK(join("/", "") == "/"); CHECK(join("", "") == ".");
        CHECK(relative("/a/b", "/a/b") == "."); CHECK(relative("/a/b", "/a/b/c/d") == "c/d"); CHECK(relative("/a/b/c", "/a") == "../..");
        CHECK(relative("/a/b", "/a/c/d") == "../c/d"); CHECK(relative("/", "/x/y") == "x/y"); CHECK(relative("/x/y", "/") == "../..");
        CHECK(relative("/a", "/ab") == "../ab"); CHECK(relative("/A/b", "/a/b") == "../../a/b"); CHECK(relative("/a//b/./", "/a/b/../c") == "../c");
        CHECK(relative("/../a", "/a/b") == "b");
        CHECK_THROWS(relative("a", "/b")); CHECK_THROWS(relative("/a", "b")); CHECK_THROWS(relative("", "/"));
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 8 rational
_RAT_H = d('''
    #pragma once
    #include <cstdint>
    #include <string>

    // Exact rational number with 64-bit numerator/denominator, always in lowest terms with den > 0.
    class Rational {
    public:
        Rational(std::int64_t num = 0, std::int64_t den = 1);
        static Rational parse(const std::string& s);
        std::int64_t num() const { return num_; }
        std::int64_t den() const { return den_; }
        std::string to_string() const;
        std::int64_t floor() const;
        Rational operator+(const Rational& o) const;
        Rational operator-(const Rational& o) const;
        Rational operator*(const Rational& o) const;
        Rational operator/(const Rational& o) const;
        bool operator==(const Rational& o) const;
        bool operator<(const Rational& o) const;
    private:
        std::int64_t num_, den_;
    };
''')
_RAT_BUG = d('''
    #include "rational.hpp"
    #include <numeric>
    #include <stdexcept>

    Rational::Rational(std::int64_t num, std::int64_t den) : num_(num), den_(den) {
        std::int64_t g = std::gcd(num_, den_);
        num_ /= g;
        den_ /= g;
    }

    Rational Rational::parse(const std::string& s) {
        auto slash = s.find('/');
        if (slash == std::string::npos) return Rational(std::stoll(s));
        return Rational(std::stoll(s.substr(0, slash)), std::stoll(s.substr(slash + 1)));
    }

    std::string Rational::to_string() const { return std::to_string(num_) + "/" + std::to_string(den_); }
    std::int64_t Rational::floor() const { return num_ / den_; }

    Rational Rational::operator+(const Rational& o) const { return Rational(num_ * o.den_ + o.num_ * den_, den_ * o.den_); }
    Rational Rational::operator-(const Rational& o) const { return Rational(num_ * o.den_ - o.num_ * den_, den_ * o.den_); }
    Rational Rational::operator*(const Rational& o) const { return Rational(num_ * o.num_, den_ * o.den_); }
    Rational Rational::operator/(const Rational& o) const { return Rational(num_ * o.den_, den_ * o.num_); }
    bool Rational::operator==(const Rational& o) const { return num_ == o.num_ && den_ == o.den_; }
    bool Rational::operator<(const Rational& o) const { return num_ * o.den_ < o.num_ * den_; }
''')
_RAT_FIX = d('''
    #include "rational.hpp"
    #include <cctype>
    #include <limits>
    #include <stdexcept>

    using i128 = __int128;
    static constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    static constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();

    static i128 gcd128(i128 a, i128 b) {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b) { i128 t = a % b; a = b; b = t; }
        return a;
    }

    static Rational make(i128 n, i128 d) {
        if (d == 0) throw std::domain_error("zero denominator");
        if (d < 0) { n = -n; d = -d; }
        i128 g = gcd128(n, d);
        if (g > 1) { n /= g; d /= g; }
        if (n > kMax || n < kMin || d > kMax) throw std::overflow_error("rational overflow");
        return Rational(static_cast<std::int64_t>(n), static_cast<std::int64_t>(d));
    }

    Rational::Rational(std::int64_t num, std::int64_t den) {
        if (den == 0) throw std::domain_error("zero denominator");
        i128 n = num, d = den;
        if (d < 0) { n = -n; d = -d; }
        i128 g = gcd128(n, d);
        if (g > 1) { n /= g; d /= g; }
        if (n > kMax || d > kMax) throw std::overflow_error("rational overflow");
        num_ = static_cast<std::int64_t>(n);
        den_ = static_cast<std::int64_t>(d);
    }

    static std::int64_t parse_int(const std::string& s) {
        std::size_t i = 0;
        bool neg = false;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) { neg = s[i] == '-'; ++i; }
        if (i == s.size()) throw std::invalid_argument("bad rational");
        i128 v = 0;
        for (; i < s.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(s[i]))) throw std::invalid_argument("bad rational");
            v = v * 10 + (s[i] - '0');
            if (v > static_cast<i128>(kMax) + 1) throw std::overflow_error("integer too large");
        }
        if (neg) v = -v;
        if (v > kMax || v < kMin) throw std::overflow_error("integer too large");
        return static_cast<std::int64_t>(v);
    }

    Rational Rational::parse(const std::string& s) {
        auto slash = s.find('/');
        if (slash == std::string::npos) return Rational(parse_int(s));
        std::string d = s.substr(slash + 1);
        if (d.empty() || !std::isdigit(static_cast<unsigned char>(d[0]))) throw std::invalid_argument("bad rational");
        return make(parse_int(s.substr(0, slash)), parse_int(d));
    }

    std::string Rational::to_string() const {
        return den_ == 1 ? std::to_string(num_) : std::to_string(num_) + "/" + std::to_string(den_);
    }
    std::int64_t Rational::floor() const {
        std::int64_t q = num_ / den_;
        if (num_ % den_ != 0 && num_ < 0) --q;
        return q;
    }

    Rational Rational::operator+(const Rational& o) const { return make(i128(num_) * o.den_ + i128(o.num_) * den_, i128(den_) * o.den_); }
    Rational Rational::operator-(const Rational& o) const { return make(i128(num_) * o.den_ - i128(o.num_) * den_, i128(den_) * o.den_); }
    Rational Rational::operator*(const Rational& o) const { return make(i128(num_) * o.num_, i128(den_) * o.den_); }
    Rational Rational::operator/(const Rational& o) const {
        if (o.num_ == 0) throw std::domain_error("division by zero");
        return make(i128(num_) * o.den_, i128(den_) * o.num_);
    }
    bool Rational::operator==(const Rational& o) const { return num_ == o.num_ && den_ == o.den_; }
    bool Rational::operator<(const Rational& o) const { return i128(num_) * o.den_ < i128(o.num_) * den_; }
''')
TASKS.append(_t("exact-rational", "multi-bug", '''
    # Rational: make the exact rational type exact

    `rational.hpp`/`rational.cpp` implement `Rational` over `int64_t`. It returns wrong answers for negative
    denominators and big values, and UBSan reports overflows. Required behaviour:

    - Values are always in lowest terms with `den() > 0` (so `Rational(2, -4)` has `num() == -1`, `den() == 2`
      and `Rational(0, -5)` is `0/1`). A zero denominator throws `std::domain_error`.
    - `+ - * /` and `<` are exact: intermediate products must not overflow (use `__int128`). If the reduced result
      does not fit in `int64_t` (numerator or denominator), throw `std::overflow_error`. Division by zero throws
      `std::domain_error`. The constructor throws `std::overflow_error` when normalizing would overflow
      (`Rational(INT64_MIN, -1)`).
    - `floor()` rounds toward negative infinity. `to_string()` gives `"n"` when `den == 1`, else `"n/d"`.
    - `parse(s)` accepts `[+-]digits` or `[+-]digits/digits` with nothing else (no spaces, no sign on the
      denominator); invalid text throws `std::invalid_argument`, values outside `int64_t` throw
      `std::overflow_error`, and a zero denominator `std::domain_error`.
''', {"rational.hpp": _RAT_H, "rational.cpp": _RAT_BUG, "smoke.cpp": d('''
         #include "rational.hpp"
         #include <cstdio>
         int main() {
             Rational a(1, 2), b(1, 3);
             if ((a + b).to_string() != "5/6") return 1;
             std::puts("OK");
         }
     ''')}, {"rational.cpp": _RAT_FIX}, ["rational.cpp"], ["rational.hpp"], '''
    #include "check.hpp"
    #include "rational.hpp"
    #include <cstdint>
    #include <limits>
    #include <random>
    #include <stdexcept>
    using R = Rational;
    static const std::int64_t MX = std::numeric_limits<std::int64_t>::max(), MN = std::numeric_limits<std::int64_t>::min();
    int main() {
        CHECK(R(2, -4).num() == -1 && R(2, -4).den() == 2); CHECK(R(0, -5).num() == 0 && R(0, -5).den() == 1);
        CHECK(R(-6, -9).to_string() == "2/3"); CHECK(R(7).to_string() == "7"); CHECK(R(-8, 4).to_string() == "-2");
        CHECK_THROWS(R(1, 0)); CHECK_THROWS(R(MN, -1)); CHECK(R(MN, 2).to_string() == "-4611686018427387904");
        CHECK(R(MN, MN).to_string() == "1"); CHECK(R(MN).to_string() == "-9223372036854775808");
        CHECK((R(1, 2) - R(2, 3)).to_string() == "-1/6"); CHECK((R(-3, 4) * R(8, -9)).to_string() == "2/3");
        CHECK((R(1, 2) / R(-1, 4)).to_string() == "-2"); CHECK_THROWS(R(1) / R(0));
        CHECK((R(MX, 3) * R(3, MX)).to_string() == "1"); CHECK((R(1, MX) + R(1, MX)).to_string() == "2/9223372036854775807");
        CHECK_THROWS(R(MX) + R(1)); CHECK_THROWS(R(MN) - R(1)); CHECK_THROWS(R(1, MX) * R(1, 2)); CHECK_THROWS(R(MX) * R(2));
        CHECK_THROWS(R(MN) / R(-1));
        CHECK((R(MX - 1, MX) + R(1, MX)).to_string() == "1");
        CHECK(R(1, 3) < R(1, 2)); CHECK(R(-1, 2) < R(-1, 3)); CHECK(!(R(2, 4) < R(1, 2))); CHECK(R(2, 4) == R(1, 2));
        CHECK(R(MX - 1, MX) < R(MX, MX - 1)); CHECK(R(MN) < R(MN + 1, 1)); CHECK(R(-1, MX) < R(1, MX));
        CHECK_EQ(R(7, 2).floor(), 3); CHECK_EQ(R(-7, 2).floor(), -4); CHECK_EQ(R(-6, 2).floor(), -3); CHECK_EQ(R(0).floor(), 0);
        CHECK_EQ(R(MN).floor(), MN); CHECK_EQ(R(MN, 3).floor(), -3074457345618258603LL);
        CHECK(R::parse("3/4") == R(3, 4)); CHECK(R::parse("-6/8") == R(-3, 4)); CHECK(R::parse("+5") == R(5));
        CHECK(R::parse("-9223372036854775808") == R(MN)); CHECK(R::parse("-10/4").to_string() == "-5/2");
        for (const char* bad : {"", "/", "1/", "/2", "1/2/3", " 1", "1 ", "1.5", "a", "--1", "1/-2", "1/+2", "+", "-/3"})
            CHECK_THROWS(R::parse(bad));
        try { R::parse("1/0"); CHECK(false); } catch (const std::domain_error&) { CHECK(true); }
        try { R::parse("9223372036854775808"); CHECK(false); } catch (const std::overflow_error&) { CHECK(true); }
        try { R::parse("99999999999999999999999/2"); CHECK(false); } catch (const std::overflow_error&) { CHECK(true); }
        try { R::parse("x/2"); CHECK(false); } catch (const std::invalid_argument&) { CHECK(true); }
        std::mt19937_64 rng(5);
        for (int i = 0; i < 20000; ++i) {
            std::int64_t a = (std::int64_t)(rng() % 2000001) - 1000000, b = (std::int64_t)(rng() % 1000) + 1;
            std::int64_t c = (std::int64_t)(rng() % 2000001) - 1000000, e = (std::int64_t)(rng() % 1000) + 1;
            R x(a, b), y(c, e);
            R s = x + y; CHECK(s - y == x); CHECK(s.den() > 0);
            if (c != 0) CHECK((x * y) / y == x);
            CHECK_EQ(x < y, (__int128)a * e < (__int128)c * b);
            CHECK(R::parse(x.to_string()) == x);
        }
        HIDDEN_DONE();
    }
'''))

# --------------------------------------------------------------------------------------------- 9 router
_RT_H = d('''
    #pragma once
    #include <map>
    #include <optional>
    #include <string>
    #include <vector>

    struct RouteMatch {
        int handler;
        std::map<std::string, std::string> params;
    };

    // URL path router: static segments, `:name` parameters and a final `*name` catch-all.
    class Router {
    public:
        void add(const std::string& pattern, int handler);
        std::optional<RouteMatch> match(const std::string& path) const;
    private:
        struct Route { std::vector<std::string> segs; int handler; };
        std::vector<Route> routes_;
    };
''')
_RT_STUB = d('''
    #include "router.hpp"
    #include <stdexcept>

    void Router::add(const std::string& pattern, int handler) { routes_.push_back({{pattern}, handler}); }

    std::optional<RouteMatch> Router::match(const std::string& path) const {
        for (auto& r : routes_)
            if (r.segs.size() == 1 && r.segs[0] == path) return RouteMatch{r.handler, {}};
        return std::nullopt;
    }
''')
_RT_FIX = d('''
    #include "router.hpp"
    #include <algorithm>
    #include <set>
    #include <stdexcept>

    static std::vector<std::string> split(const std::string& p) {
        std::vector<std::string> parts;
        std::size_t start = 0;
        while (start <= p.size()) {
            std::size_t slash = p.find('/', start);
            if (slash == std::string::npos) slash = p.size();
            if (slash > start) parts.emplace_back(p, start, slash - start);
            start = slash + 1;
        }
        return parts;
    }

    static std::string shape(const std::vector<std::string>& segs) {
        std::string s;
        for (auto& g : segs) s += "/" + (g[0] == ':' ? std::string(":") : g[0] == '*' ? std::string("*") : g);
        return s;
    }

    void Router::add(const std::string& pattern, int handler) {
        if (pattern.empty() || pattern[0] != '/') throw std::invalid_argument("pattern must start with /");
        auto segs = split(pattern);
        std::set<std::string> names;
        for (std::size_t i = 0; i < segs.size(); ++i) {
            const std::string& g = segs[i];
            if (g[0] == ':' || g[0] == '*') {
                if (g.size() == 1) throw std::invalid_argument("empty parameter name");
                if (!names.insert(g.substr(1)).second) throw std::invalid_argument("duplicate parameter name");
                if (g[0] == '*' && i + 1 != segs.size()) throw std::invalid_argument("catch-all must be last");
            }
        }
        for (auto& r : routes_)
            if (shape(r.segs) == shape(segs)) throw std::invalid_argument("conflicting route");
        routes_.push_back({segs, handler});
    }

    std::optional<RouteMatch> Router::match(const std::string& path) const {
        if (path.empty() || path[0] != '/') return std::nullopt;
        auto segs = split(path);
        // Recursive search tracking the chosen route explicitly.
        struct S {
            const std::vector<Route>& routes;
            const std::vector<std::string>& path;
            std::optional<RouteMatch> best;
            bool go(std::size_t depth, const std::vector<std::size_t>& cand, std::map<std::string, std::string>& params) {
                for (int kind = 0; kind < 3; ++kind) {
                    std::vector<std::size_t> next;
                    for (std::size_t ri : cand) {
                        const auto& rs = routes[ri].segs;
                        if (depth == rs.size()) {
                            if (kind == 0 && depth == path.size()) { best = RouteMatch{routes[ri].handler, params}; return true; }
                            continue;
                        }
                        const std::string& g = rs[depth];
                        int k = g[0] == ':' ? 1 : g[0] == '*' ? 2 : 0;
                        if (k != kind || depth >= path.size()) continue;
                        if (kind == 2) {
                            std::string rest;
                            for (std::size_t i = depth; i < path.size(); ++i) rest += (i > depth ? "/" : "") + path[i];
                            auto p = params;
                            p[g.substr(1)] = rest;
                            best = RouteMatch{routes[ri].handler, p};
                            return true;
                        }
                        if (kind == 1 || g == path[depth]) next.push_back(ri);
                    }
                    if (kind == 1) {
                        // Parameters may have different names per route: recurse per route group sharing a name.
                        std::map<std::string, std::vector<std::size_t>> by_name;
                        for (std::size_t ri : next) by_name[routes[ri].segs[depth].substr(1)].push_back(ri);
                        // Explore in route-insertion order of each name's first route for determinism.
                        std::vector<std::pair<std::size_t, std::string>> order;
                        for (auto& [nm, v] : by_name) order.push_back({v.front(), nm});
                        std::sort(order.begin(), order.end());
                        for (auto& [first, nm] : order) {
                            params[nm] = path[depth];
                            if (go(depth + 1, by_name[nm], params)) return true;
                            params.erase(nm);
                        }
                    } else if (kind == 0 && !next.empty()) {
                        if (go(depth + 1, next, params)) return true;
                    }
                }
                return false;
            }
        };
        std::vector<std::size_t> all(routes_.size());
        for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
        S s{routes_, segs, std::nullopt};
        std::map<std::string, std::string> params;
        s.go(0, all, params);
        return s.best;
    }
''')
TASKS.append(_t("path-router", "implement", '''
    # Router: implement URL routing with parameters and backtracking

    Implement `Router::add` and `Router::match` in `router.cpp` (you may change the private members in
    `router.hpp`, but keep the public API and `RouteMatch`).

    Patterns and paths are split on `/` and empty segments are ignored (`/a//b/` is `a`, `b`); both must start
    with `/` (`add` throws `std::invalid_argument`, `match` returns `std::nullopt`). Pattern segments are:
    - static text, which must equal the path segment exactly;
    - `:name`, which matches any single segment and captures it as `params[name]`;
    - `*name`, only allowed as the last segment, which matches ONE OR MORE remaining segments and captures them
      joined with `/`.

    `add` also throws `std::invalid_argument` for an empty parameter name (`:` or `*`), a repeated parameter name
    within one pattern, a `*` segment that is not last, or a pattern that conflicts with an existing one (same
    sequence of segment kinds and the same static text, even if parameter names differ).

    `match(path)` picks the route by precedence, segment by segment from the left: a static segment beats a
    parameter, which beats a catch-all. If the preferred branch fails deeper in the path, it backtracks to the
    next alternative. When parameter branches with different names compete at the same depth, the branch whose
    earliest route was added first is tried first. It returns the handler and the captured parameters (only
    those of the matched route).
''', {"router.hpp": _RT_H, "router.cpp": _RT_STUB, "smoke.cpp": d('''
         #include "router.hpp"
         #include <cstdio>
         int main() {
             Router r;
             r.add("/users/:id", 1);
             auto m = r.match("/users/42");
             if (!m || m->handler != 1 || m->params.at("id") != "42") return 1;
             std::puts("OK");
         }
     ''')}, {"router.cpp": _RT_FIX}, ["router.cpp"], ["router.hpp"], '''
    #include "check.hpp"
    #include "router.hpp"
    #include <stdexcept>
    using P = std::map<std::string, std::string>;
    static bool is(const std::optional<RouteMatch>& m, int h, const P& p) { return m && m->handler == h && m->params == p; }
    int main() {
        Router r;
        r.add("/", 0);
        r.add("/users", 1);
        r.add("/users/:id", 2);
        r.add("/users/me", 3);
        r.add("/users/:id/posts/:post", 4);
        r.add("/users/me/posts/drafts", 5);
        r.add("/files/*path", 6);
        r.add("/files/readme", 7);
        r.add("/:lang/docs/*rest", 8);
        r.add("/:lang/blog", 9);
        r.add("/:region/blog/:slug", 10);
        CHECK(is(r.match("/"), 0, {})); CHECK(is(r.match("//"), 0, {})); CHECK(is(r.match("/users/"), 1, {}));
        CHECK(is(r.match("/users/7"), 2, {{"id", "7"}})); CHECK(is(r.match("/users/me"), 3, {}));
        CHECK(is(r.match("/users/me/posts/9"), 4, {{"id", "me"}, {"post", "9"}}));
        CHECK(is(r.match("/users/me/posts/drafts"), 5, {})); CHECK(is(r.match("/users/x/posts/drafts"), 4, {{"id", "x"}, {"post", "drafts"}}));
        CHECK(is(r.match("/files/a/b/c.txt"), 6, {{"path", "a/b/c.txt"}})); CHECK(is(r.match("/files/readme"), 7, {}));
        CHECK(is(r.match("/files/readme/x"), 6, {{"path", "readme/x"}})); CHECK(!r.match("/files")); CHECK(!r.match("/files/"));
        CHECK(is(r.match("/en/docs/a//b/"), 8, {{"lang", "en"}, {"rest", "a/b"}})); CHECK(is(r.match("/en/blog"), 9, {{"lang", "en"}}));
        CHECK(is(r.match("/eu/blog/hello"), 10, {{"region", "eu"}, {"slug", "hello"}}));
        CHECK(!r.match("/users/1/posts")); CHECK(!r.match("users")); CHECK(!r.match("")); CHECK(!r.match("/en/docs"));
        CHECK(is(r.match("/users/docs/x"), 8, {{"lang", "users"}, {"rest", "x"}}));
        CHECK(is(r.match("/users/blog"), 2, {{"id", "blog"}}));
        CHECK_THROWS(r.add("/users/:name", 11)); CHECK_THROWS(r.add("users", 11)); CHECK_THROWS(r.add("/a/:", 11));
        CHECK_THROWS(r.add("/a/*", 11)); CHECK_THROWS(r.add("/a/*x/b", 11)); CHECK_THROWS(r.add("/a/:x/:x", 11));
        CHECK_THROWS(r.add("/files/*other", 11)); CHECK_THROWS(r.add("//users//", 11));
        r.add("/users/:id/*rest", 12);
        CHECK(is(r.match("/users/5/posts"), 12, {{"id", "5"}, {"rest", "posts"}}));
        CHECK(is(r.match("/users/5/posts/6"), 4, {{"id", "5"}, {"post", "6"}}));
        Router b;
        b.add("/a/:x/c", 1); b.add("/a/:y/d", 2); b.add("/a/b/e", 3);
        CHECK(is(b.match("/a/b/d"), 2, {{"y", "b"}})); CHECK(is(b.match("/a/b/c"), 1, {{"x", "b"}})); CHECK(is(b.match("/a/b/e"), 3, {}));
        CHECK(!b.match("/a/b/f"));
        Router c;
        c.add("/k/:first/z", 1);
        CHECK_THROWS(c.add("/k/:second/z", 2)); CHECK(is(c.match("/k/v/z"), 1, {{"first", "v"}}));
        HIDDEN_DONE();
    }
'''))
