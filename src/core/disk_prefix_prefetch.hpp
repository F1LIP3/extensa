#pragma once

#include "extensa/core/disk_prefix_cache.hpp"

namespace extensa::disk_prefix_prefetch {

using disk_prefix_format::KvpgReadStatus;

struct ExternalPrefetchResult {
    bool ok{false};
    bool consumer_failed{false};
    KvpgReadStatus status{KvpgReadStatus::Ok};
    uint32_t failed_page{0};
    std::string why;
};

ExternalPrefetchResult stream_external_pages_prefetch(const std::string& pdir,
                                                      uint64_t page_bytes,
                                                      const std::vector<uint64_t>& ext_hashes,
                                                      uint32_t worker_count,
                                                      std::vector<uint8_t>& fallback_buf,
                                                      const DiskPrefixCache::PageConsumerFn& consumer_fn,
                                                      std::string& err);

}  // namespace extensa::disk_prefix_prefetch
