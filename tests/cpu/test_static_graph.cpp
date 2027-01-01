#include "extensa/graph/static_engine.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>

namespace {
using namespace extensa;
using namespace extensa::graph;

// Tiny ALICE decoder. Four 2D query heads share two KV heads. Identity Q/O,
// split K/V projections and diagonal FFN weights keep the fixture self-contained.
using Vec = std::array<float, 8>;
constexpr Vec embeddings[] = {{1, -2, 0, 3, 2, 1, -1, 0}, {-2, 1, 2, 0, 1, 3, 0, -1},
                              {0, 1, -3, 2, 1, -2, 1, 2}, {3, 0, 1, -1, 0, 2, -2, 1}};
struct PreNorm {
    static bool pre_sublayer(const StepContext&, auto& m, Sublayer) {
        const float sum = std::inner_product(m.x.begin(), m.x.end(), m.x.begin(), 0.f);
        for (int i = 0; i < 8; ++i) m.y[i] = m.x[i] / std::sqrt(sum / 8 + 1e-5f);
        return true;
    }
    static bool post_sublayer(const StepContext&, auto& m, Sublayer) {
        for (int i = 0; i < 8; ++i) m.x[i] += m.y[i];
        return true;
    }
};

template <StateKind Kind>
struct Gqa {
    using Pair = std::complex<float>;
    struct State {
        static constexpr StateKind kind = Kind;
        struct Row { Pair key[2], value[2]; };
        Row pages[2][2];
        uint32_t length;
        Row& row(uint32_t p) { return pages[p / 2][p % 2]; }
        static constexpr uint64_t slot_state_bytes(const auto&, uint32_t) { return sizeof(State); }
        static constexpr uint64_t checkpoint_bytes(const auto&, uint32_t) { return sizeof(length); }
        static bool rollback_slot(void* ptr, uint32_t pos, void*, std::string& err) {
            if (kind == StateKind::BlockCausalKv && pos % 2) {
                err = "incomplete block";
                return false;
            }
            auto& kv = *static_cast<State*>(ptr);
            if (pos > kv.length) return false;
            kv.length = pos;
            return true;
        }
    };
    static bool forward(const StepContext& ctx, auto& m, const UnifiedStatePool& pool) {
        auto& kv = *static_cast<State*>(pool.slot(*ctx.d_slot_ids));
        const uint32_t p = *ctx.d_positions;
        EXTENSA_ASSERT(p == kv.length && p < 4);
        ++kv.length;
        const auto rotation = std::polar(1.f, static_cast<float>(p));
        auto head = [&](int i) { return Pair(m.y[2 * i], m.y[2 * i + 1]); };
        kv.row(p) = {{head(0) * rotation, head(1) * rotation}, {head(2), head(3)}};
        for (int h = 0; h < 4; ++h) {
            const Pair q = head(h) * rotation;
            Pair value{};
            float sum = 0;
            for (uint32_t t = 0; t <= p; ++t) {
                const auto& r = kv.row(t);
                const float dot = (q * std::conj(r.key[h / 2])).real();
                const float w = std::exp(dot / std::sqrt(2.f));
                sum += w;
                value += w * r.value[h / 2];
            }
            m.y[2 * h] = value.real() / sum;
            m.y[2 * h + 1] = value.imag() / sum;
        }
        return true;
    }
};

struct SwiGlu {
    static bool forward(const StepContext&, auto& m) {
        for (float& x : std::span(m.y, 8)) x = 0.5f * x * x / (1 + std::exp(-x));
        return true;
    }
};

using Paged = Gqa<StateKind::PagedKv>;
using Attention = StaticBlock<PreNorm, Paged, SwiGlu>;
struct Alice {
    using Layers = StaticLayerStack<2, Attention>;
    Vec x;
    float* y;
    void bind_workspace(kit::WorkspaceBinder& arena) { arena.bind(y, 8); }
    float logit(const Vec& weight) const {
        return std::inner_product(x.begin(), x.end(), weight.begin(), 0.f);
    }
};

// Independent double-precision full-sequence oracle. Relative angles replace cached rotated keys.
void reference(double (&x)[4][8]) {
    auto normalize = [](const double* src, double* dst) {
        double sum = 0;
        for (int i = 0; i < 8; ++i) sum += src[i] * src[i];
        for (int i = 0; i < 8; ++i) dst[i] = src[i] / std::sqrt(sum / 8 + 1e-5);
    };
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 8; ++i) x[p][i] = embeddings[p][i];
    for (int layer = 0; layer < 2; ++layer) {
        double z[4][8];
        for (int p = 0; p < 4; ++p) {
            normalize(x[p], z[p]);
            for (int i = 0; i < 8; ++i) {
                const int q = i - i % 2, k = 2 * (i / 4);
                double sum = 0, value = 0;
                for (int t = 0; t <= p; ++t) {
                    const double dot = z[p][q] * z[t][k] + z[p][q + 1] * z[t][k + 1];
                    const double cross = z[p][q] * z[t][k + 1] - z[p][q + 1] * z[t][k];
                    const double w = std::exp((dot * std::cos(p - t) + cross * std::sin(p - t)) / std::sqrt(2.));
                    sum += w;
                    value += w * z[t][4 + k + i % 2];
                }
                x[p][i] += value / sum;
            }
            double y[8];
            normalize(x[p], y);
            for (int i = 0; i < 8; ++i) x[p][i] += y[i] * y[i] / (2 + 2 * std::exp(-y[i]));
        }
    }
}

struct Recurrent {
    struct State {
        static constexpr StateKind kind = StateKind::FixedRecurrent;
        float value, saved;
        uint32_t length;
        static constexpr uint64_t slot_state_bytes(const auto&, uint32_t) { return sizeof(State); }
        static constexpr uint64_t checkpoint_bytes(const auto&, uint32_t) { return sizeof(value); }
        static bool rollback_slot(void* ptr, uint32_t pos, void*, std::string&) {
            auto& s = *static_cast<State*>(ptr);
            if (pos + 1 != s.length) return false;
            s.value = s.saved;
            s.length = pos;
            return true;
        }
    };
    static bool forward(const StepContext& ctx, Alice& m, const UnifiedStatePool& pool) {
        auto& s = *static_cast<State*>(pool.slot(*ctx.d_slot_ids));
        EXTENSA_ASSERT(s.length == *ctx.d_positions && ctx.layer_idx % 4 != 3);
        ++s.length;
        s.saved = s.value;
        s.value += m.y[ctx.layer_idx];
        m.y[0] = s.value;
        return true;
    }
};
using Rec = StaticBlock<PreNorm, Recurrent, SwiGlu>;
struct Hybrid : Alice { using Layers = StaticLayerStack<8, Rec, Rec, Rec, Attention>; };

using BlockKv = Gqa<StateKind::BlockCausalKv>;
struct Fused {
    static bool forward_fused(const StepContext& ctx, Alice& m, const UnifiedStatePool& pool) {
        for (uint32_t i = 0; i < ctx.num_seqs; ++i) {
            auto& kv = *static_cast<BlockKv::State*>(pool.slot(ctx.d_slot_ids[i]));
            kv.length += ctx.d_seq_offsets[i + 1] - ctx.d_seq_offsets[i];
            m.x[i] = static_cast<float>(kv.length);
        }
        return true;
    }
};
using FusedBlock = StaticBlock<Fused, BlockKv, void>;
struct Masked : Alice { using Layers = StaticLayerStack<1, FusedBlock>; };

static_assert(std::is_trivial_v<StepContext> && std::is_standard_layout_v<StepContext>);
static_assert(HasFusedLayerForward<Fused, Masked> && !HasFusedLayerForward<PreNorm, Alice>);
static_assert(FusedBlock::State::kind == StateKind::BlockCausalKv);
static_assert(Attention::State::checkpoint_bytes(Alice{}, 2) == sizeof(uint32_t));
template <class... T>
constexpr bool no_vtables = (!std::is_polymorphic_v<T> && ...);
static_assert(no_vtables<StepContext, UnifiedStatePool, Stateless, PreNorm, Paged, SwiGlu, Recurrent,
                         BlockKv, Fused, Attention, Rec, FusedBlock, Attention::State, Rec::State,
                         FusedBlock::State, Alice, Hybrid, Masked, Alice::Layers, Hybrid::Layers, Masked::Layers,
                         StaticEngine<Alice>, StaticEngine<Hybrid>, StaticEngine<Masked>>);

template <class Model>
struct Fixture {
    StaticEngine<Model> engine;
    alignas(256) uint8_t bytes[256 * (1 + 2 * Model::Layers::depth)]{};
    Fixture() {
        kit::WorkspaceBinder size, arena(bytes);
        engine.bind(size, 2, 4);
        EXTENSA_ASSERT(!engine.model.y && size.bytes() == sizeof(bytes));
        engine.bind(arena, 2, 4);
        EXTENSA_ASSERT(engine.model.y && size.bytes() == arena.bytes());
    }
    Vec step(uint32_t pos, uint32_t slot = 0) {
        engine.model.x = embeddings[(pos + slot) % 4];
        EXTENSA_ASSERT(engine.forward_step({1, 1, 0, false, false, &pos, nullptr, &slot, nullptr, nullptr}));
        return engine.model.x;
    }
};
}  // namespace

void test_static_graph() {
    Fixture<Alice> alice;
    double expected[4][8];
    reference(expected);
    for (uint32_t p = 0; p < 4; ++p) {
        const auto actual = alice.step(p);
        for (int i = 0; i < 8; ++i) EXTENSA_ASSERT(std::abs(actual[i] - expected[p][i]) < 2e-6);
        for (const auto& weight : embeddings) {
            const double logit = std::inner_product(weight.begin(), weight.end(), expected[p], 0.);
            EXTENSA_ASSERT(std::abs(alice.engine.model.logit(weight) - logit) < 1e-5);
        }
    }

    std::string err;
    Fixture<Hybrid> hybrid;
    hybrid.step(0);
    hybrid.step(0, 1);
    const auto token = hybrid.step(1, 1);
    EXTENSA_ASSERT(hybrid.engine.rollback_slot(1, 1, nullptr, err));
    EXTENSA_ASSERT(hybrid.step(1, 1) == token);
    hybrid.step(1);

    Fixture<Masked> masked;
    const uint32_t ids[]{1, 0}, offsets[]{0, 3, 4};
    const StepContext ctx{4, 2, 0, true, false, nullptr, offsets, ids, nullptr, nullptr};
    EXTENSA_ASSERT(masked.engine.forward_step(ctx));
    EXTENSA_ASSERT(!masked.engine.rollback_slot(1, 1, nullptr, err) && err == "incomplete block");
    EXTENSA_ASSERT(masked.engine.rollback_slot(1, 2, nullptr, err));
    const uint32_t next[]{0, 1, 2};
    EXTENSA_ASSERT(masked.engine.forward_step({2, 2, 0, false, true, nullptr, next, ids, nullptr, nullptr}));
    EXTENSA_ASSERT(masked.engine.model.x[0] == 3 && masked.engine.model.x[1] == 2);
}
