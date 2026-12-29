#pragma once

#include "extensa/kit/spec_lookup.hpp"

namespace extensa::models::mistral5 {

using ::extensa::kit::LookupDrafter;
using ::extensa::kit::LookupDrafterAdapter;
using ::extensa::kit::LookupStrategy;
using ::extensa::kit::SuffixDrafter;
using ::extensa::kit::attach_tekken_vocab_codec;
using ::extensa::kit::kTableMaxPeriod;
using ::extensa::kit::kTableNumPeriods;
using ::extensa::kit::kTablePeriods;
using ::extensa::kit::kTekkenStopTokenId;
using ::extensa::kit::truncate_emission_at_stop;

}  // namespace extensa::models::mistral5

// Convenience alias so both extensa::mistral5:: and extensa::models::mistral5:: resolve.
#ifndef EXTENSA_MISTRAL5_NAMESPACE_ALIAS
#define EXTENSA_MISTRAL5_NAMESPACE_ALIAS
namespace extensa {
namespace mistral5 = models::mistral5;
}  // namespace extensa
#endif
