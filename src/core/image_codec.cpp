#include "extensa/core/image_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace extensa {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint64_t kMaxImagePixels = 16ull * 1024ull * 1024ull;     // 16M pixels cap
constexpr size_t kMaxPngRawBytes = 128ull * 1024ull * 1024ull;      // 128 MiB raw/IDAT cap
constexpr size_t kMaxImageFileBytes = 64ull * 1024ull * 1024ull;    // 64 MiB compressed file cap

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}
inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t read_le32s(const uint8_t* p) {
    return static_cast<int32_t>(read_le32(p));
}
inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}
inline uint8_t clamp_f_u8(float v) {
    const int iv = static_cast<int>(std::lround(v));
    return clamp_u8(iv);
}
bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > kMaxImageFileBytes) {
        err = "empty, unreadable, or oversized image file: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "failed reading file: " + path;
        return false;
    }
    return true;
}

// ============================================================================
// RFC 1951 DEFLATE + RFC 1950 zlib Inflate (zero external dependencies)
// ============================================================================
struct InflateBitReader {
    const uint8_t* data{nullptr};
    size_t size{0};
    size_t pos{0};
    uint32_t buf{0};
    int bits{0};

    bool ensure(int n) {
        while (bits < n) {
            if (pos >= size) return false;
            buf |= static_cast<uint32_t>(data[pos++]) << bits;
            bits += 8;
        }
        return true;
    }
    bool read_bits(int n, uint32_t& out) {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = buf & ((1u << n) - 1u);
        buf >>= n;
        bits -= n;
        return true;
    }
    void align_byte() {
        const int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }
    bool read_bytes_aligned(uint8_t* dst, size_t n) {
        align_byte();
        while (n > 0 && bits >= 8) {
            *dst++ = static_cast<uint8_t>(buf & 0xFFu);
            buf >>= 8;
            bits -= 8;
            --n;
        }
        if (pos + n > size) return false;
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }
};

struct DeflateHuff {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<uint16_t> symbols;

    bool build(const uint8_t* lengths, int num_syms) {
        if (num_syms < 0) return false;
        count.fill(0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) return false;
            if (lengths[i] > 0) count[lengths[i]]++;
        }
        int total = 0;
        int left = 1;
        for (int b = 1; b <= kMaxBits; ++b) {
            total += count[b];
            left = (left << 1) - count[b];
            if (left < 0) return false;  // Over-subscribed Kraft inequality
        }
        symbols.assign(static_cast<size_t>(total), 0);
        std::array<int, kMaxBits + 1> offs{};
        int off = 0;
        for (int b = 1; b <= kMaxBits; ++b) {
            offs[b] = off;
            off += count[b];
        }
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > 0) {
                symbols[static_cast<size_t>(offs[lengths[i]]++)] = static_cast<uint16_t>(i);
            }
        }
        return true;
    }

    bool decode(InflateBitReader& br, uint16_t& sym) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) return false;
            code = (code << 1) | static_cast<int>(bit);
            const int cnt = count[len];
            if (code - cnt < first) {
                const int idx = index + (code - first);
                if (idx < 0 || static_cast<size_t>(idx) >= symbols.size()) return false;
                sym = symbols[static_cast<size_t>(idx)];
                return true;
            }
            index += cnt;
            first = (first + cnt) << 1;
        }
        return false;
    }
};

bool zlib_inflate(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out, size_t max_out, std::string& err) {
    if (src_len < 6) {
        err = "PNG zlib stream truncated";
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u || ((static_cast<uint32_t>(cmf) * 256u + flg) % 31u) != 0u) {
        err = "PNG invalid zlib header";
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        err = "PNG preset zlib dictionary not supported";
        return false;
    }

    InflateBitReader br{src + 2, src_len - 2, 0, 0, 0};
    out.clear();

    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr uint8_t kClOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err = "PNG DEFLATE truncated block header";
            return false;
        }
        if (btype == 0u) {
            uint8_t hdr[4];
            if (!br.read_bytes_aligned(hdr, 4)) {
                err = "PNG DEFLATE truncated stored block";
                return false;
            }
            const uint16_t len = read_le16(hdr);
            const uint16_t nlen = read_le16(hdr + 2);
            if (static_cast<uint16_t>(len ^ nlen) != 0xFFFFu) {
                err = "PNG DEFLATE stored block length mismatch";
                return false;
            }
            if (out.size() + len > max_out) {
                err = "PNG decompressed output exceeds limit";
                return false;
            }
            const size_t old = out.size();
            out.resize(old + len);
            if (!br.read_bytes_aligned(out.data() + old, len)) {
                err = "PNG DEFLATE truncated stored payload";
                return false;
            }
        } else if (btype == 1u || btype == 2u) {
            DeflateHuff lit_huff, dist_huff;
            if (btype == 1u) {
                uint8_t ll[288];
                uint8_t dl[32];
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                if (!lit_huff.build(ll, 288) || !dist_huff.build(dl, 32)) {
                    err = "PNG DEFLATE fixed Huffman build failed";
                    return false;
                }
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) {
                    err = "PNG DEFLATE truncated dynamic header";
                    return false;
                }
                hlit += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u) {
                    err = "PNG DEFLATE invalid dynamic table counts";
                    return false;
                }
                uint8_t cl_lens[19]{};
                for (uint32_t i = 0; i < hclen; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        err = "PNG DEFLATE truncated code-length table";
                        return false;
                    }
                    cl_lens[kClOrder[i]] = static_cast<uint8_t>(v);
                }
                DeflateHuff cl_huff;
                if (!cl_huff.build(cl_lens, 19)) {
                    err = "PNG DEFLATE invalid code-length Huffman table";
                    return false;
                }
                std::vector<uint8_t> all_lens(hlit + hdist, 0);
                uint32_t idx = 0;
                while (idx < hlit + hdist) {
                    uint16_t sym = 0;
                    if (!cl_huff.decode(br, sym)) {
                        err = "PNG DEFLATE code-length decode failed";
                        return false;
                    }
                    if (sym < 16u) {
                        all_lens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16u) {
                        uint32_t rep = 0;
                        if (idx == 0 || !br.read_bits(2, rep)) {
                            err = "PNG DEFLATE invalid repeat code 16";
                            return false;
                        }
                        rep += 3u;
                        const uint8_t prev = all_lens[idx - 1u];
                        if (idx + rep > hlit + hdist) {
                            err = "PNG DEFLATE repeat overflow";
                            return false;
                        }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = prev;
                    } else if (sym == 17u) {
                        uint32_t rep = 0;
                        if (!br.read_bits(3, rep)) { err = "PNG DEFLATE truncated code 17"; return false; }
                        rep += 3u;
                        if (idx + rep > hlit + hdist) { err = "PNG DEFLATE code 17 overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else if (sym == 18u) {
                        uint32_t rep = 0;
                        if (!br.read_bits(7, rep)) { err = "PNG DEFLATE truncated code 18"; return false; }
                        rep += 11u;
                        if (idx + rep > hlit + hdist) { err = "PNG DEFLATE code 18 overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else {
                        err = "PNG DEFLATE invalid code-length symbol";
                        return false;
                    }
                }
                if (!lit_huff.build(all_lens.data(), static_cast<int>(hlit)) ||
                    !dist_huff.build(all_lens.data() + hlit, static_cast<int>(hdist))) {
                    err = "PNG DEFLATE dynamic Huffman build failed";
                    return false;
                }
            }

            while (true) {
                uint16_t sym = 0;
                if (!lit_huff.decode(br, sym)) {
                    err = "PNG DEFLATE symbol decode failed";
                    return false;
                }
                if (sym < 256u) {
                    if (out.size() >= max_out) {
                        err = "PNG decompressed output exceeds limit";
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256u) {
                    break;
                } else {
                    const uint32_t lcode = sym - 257u;
                    if (lcode >= 29u) {
                        err = "PNG DEFLATE invalid length symbol";
                        return false;
                    }
                    uint32_t lextra = 0;
                    if (!br.read_bits(kLenExtra[lcode], lextra)) {
                        err = "PNG DEFLATE truncated length extra bits";
                        return false;
                    }
                    const uint32_t length = kLenBase[lcode] + lextra;

                    uint16_t dsym = 0;
                    if (!dist_huff.decode(br, dsym) || dsym >= 30u) {
                        err = "PNG DEFLATE invalid distance symbol";
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!br.read_bits(kDistExtra[dsym], dextra)) {
                        err = "PNG DEFLATE truncated distance extra bits";
                        return false;
                    }
                    const uint32_t dist = kDistBase[dsym] + dextra;
                    if (dist == 0u || dist > out.size()) {
                        err = "PNG DEFLATE distance out of range";
                        return false;
                    }
                    if (out.size() + length > max_out) {
                        err = "PNG decompressed output exceeds limit";
                        return false;
                    }
                    for (uint32_t i = 0; i < length; ++i) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            err = "PNG DEFLATE invalid block type 3";
            return false;
        }
    } while (!bfinal);
    return true;
}

// ============================================================================
// Self-contained PNG Decoder
// ============================================================================
uint8_t paeth_predictor(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

bool decode_png(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (size < 33 || std::memcmp(data, kSig, 8) != 0) {
        err = "invalid PNG signature";
        return false;
    }

    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool have_ihdr = false;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    size_t pos = 8;
    while (pos + 12 <= size) {
        const uint32_t len = read_be32(data + pos);
        const uint8_t* type = data + pos + 4;
        pos += 8;
        if (static_cast<uint64_t>(len) + 4u > size - pos) {
            err = "PNG truncated chunk";
            return false;
        }
        const uint8_t* payload = data + pos;
        pos += static_cast<size_t>(len) + 4u;  // skip data + CRC

        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (len != 13) { err = "PNG invalid IHDR length"; return false; }
            width = read_be32(payload);
            height = read_be32(payload + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            const uint8_t comp = payload[10];
            const uint8_t filt = payload[11];
            interlace = payload[12];
            if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
                static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels) {
                err = "PNG dimensions exceed limit (max 16M pixels)";
                return false;
            }
            if (comp != 0 || filt != 0 || interlace > 1) {
                err = "PNG unsupported compression/filter/interlace";
                return false;
            }
            have_ihdr = true;
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            if (len > 768u || (len % 3u) != 0u) {
                err = "PNG invalid PLTE length";
                return false;
            }
            palette.assign(payload, payload + len);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            if (idat.size() + static_cast<size_t>(len) > kMaxPngRawBytes) {
                err = "PNG IDAT payload exceeds limit";
                return false;
            }
            idat.insert(idat.end(), payload, payload + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
    }
    if (!have_ihdr || idat.empty()) {
        err = "PNG missing IHDR or IDAT";
        return false;
    }

    uint32_t channels = 0;
    switch (color_type) {
        case 0: channels = 1; break;  // grayscale
        case 2: channels = 3; break;  // RGB
        case 3: channels = 1; break;  // indexed
        case 4: channels = 2; break;  // gray + alpha
        case 6: channels = 4; break;  // RGBA
        default:
            err = "PNG unsupported color type";
            return false;
    }
    if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 && bit_depth != 8 && bit_depth != 16) {
        err = "PNG unsupported bit depth";
        return false;
    }
    if (color_type == 3 && bit_depth == 16) {
        err = "PNG indexed color type does not allow 16-bit depth";
        return false;
    }
    if (bit_depth < 8 && color_type != 0 && color_type != 3) {
        err = "PNG bit depth < 8 only allowed for grayscale or indexed color types";
        return false;
    }
    if (color_type == 3 && palette.size() < 3) {
        err = "PNG indexed image missing PLTE";
        return false;
    }

    const uint32_t bpp_bits = channels * bit_depth;
    const uint32_t filter_bpp = std::max<uint32_t>(1u, (bpp_bits + 7u) / 8u);
    const uint64_t est_raw =
        static_cast<uint64_t>(height) * (static_cast<uint64_t>(width) * filter_bpp + 1u) * 2u + 4096u;
    const size_t max_raw = static_cast<size_t>(std::min<uint64_t>(est_raw, kMaxPngRawBytes));
    std::vector<uint8_t> raw;
    if (!zlib_inflate(idat.data(), idat.size(), raw, max_raw, err)) return false;

    out.width = width;
    out.height = height;
    out.pixels.assign(static_cast<size_t>(width) * height * 3u, 0);

    auto write_pixel = [&](uint32_t x, uint32_t y, const uint8_t* row, uint32_t col_idx) {
        uint8_t r = 0, g = 0, b = 0;
        if (bit_depth < 8) {
            const uint32_t ppb = 8u / bit_depth;
            const uint8_t byte = row[col_idx / ppb];
            const uint32_t shift = 8u - bit_depth * (1u + (col_idx % ppb));
            const uint32_t mask = (1u << bit_depth) - 1u;
            const uint32_t val = (byte >> shift) & mask;
            if (color_type == 3) {
                const size_t pi = static_cast<size_t>(val) * 3u;
                if (pi + 2 < palette.size()) {
                    r = palette[pi];
                    g = palette[pi + 1];
                    b = palette[pi + 2];
                }
            } else {
                const uint8_t gv = static_cast<uint8_t>((val * 255u) / mask);
                r = g = b = gv;
            }
        } else if (bit_depth == 8) {
            const uint8_t* p = row + static_cast<size_t>(col_idx) * channels;
            if (color_type == 0 || color_type == 4) {
                r = g = b = p[0];
            } else if (color_type == 2 || color_type == 6) {
                r = p[0]; g = p[1]; b = p[2];
            } else if (color_type == 3) {
                const size_t pi = static_cast<size_t>(p[0]) * 3u;
                if (pi + 2 < palette.size()) {
                    r = palette[pi]; g = palette[pi + 1]; b = palette[pi + 2];
                }
            }
        } else {
            // 16-bit big-endian: high byte gives 8-bit sample
            const uint8_t* p = row + static_cast<size_t>(col_idx) * channels * 2u;
            if (color_type == 0 || color_type == 4) {
                r = g = b = p[0];
            } else {
                r = p[0]; g = p[2]; b = p[4];
            }
        }
        uint8_t* dst = out.pixels.data() + (static_cast<size_t>(y) * width + x) * 3u;
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
    };

    auto decode_pass = [&](uint32_t x0, uint32_t y0, uint32_t dx, uint32_t dy, size_t& raw_pos) -> bool {
        if (x0 >= width || y0 >= height) return true;
        const uint32_t pw = (width - x0 + dx - 1u) / dx;
        const uint32_t ph = (height - y0 + dy - 1u) / dy;
        const size_t stride = (static_cast<size_t>(pw) * bpp_bits + 7u) / 8u;
        std::vector<uint8_t> prev(stride, 0);
        std::vector<uint8_t> cur(stride, 0);
        for (uint32_t py = 0; py < ph; ++py) {
            if (raw_pos + 1u + stride > raw.size()) {
                err = "PNG decompressed scanline data truncated";
                return false;
            }
            const uint8_t ftype = raw[raw_pos++];
            const uint8_t* src = raw.data() + raw_pos;
            raw_pos += stride;
            for (size_t i = 0; i < stride; ++i) {
                const int a = (i >= filter_bpp) ? cur[i - filter_bpp] : 0;
                const int b = prev[i];
                const int c = (i >= filter_bpp) ? prev[i - filter_bpp] : 0;
                int v = src[i];
                switch (ftype) {
                    case 0: break;
                    case 1: v = (v + a) & 0xFF; break;
                    case 2: v = (v + b) & 0xFF; break;
                    case 3: v = (v + ((a + b) >> 1)) & 0xFF; break;
                    case 4: v = (v + paeth_predictor(a, b, c)) & 0xFF; break;
                    default:
                        err = "PNG invalid scanline filter type";
                        return false;
                }
                cur[i] = static_cast<uint8_t>(v);
            }
            const uint32_t y = y0 + py * dy;
            for (uint32_t px = 0; px < pw; ++px) {
                write_pixel(x0 + px * dx, y, cur.data(), px);
            }
            prev.swap(cur);
        }
        return true;
    };

    size_t raw_pos = 0;
    if (interlace == 0) {
        if (!decode_pass(0, 0, 1, 1, raw_pos)) return false;
    } else {
        static constexpr uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
        for (int p = 0; p < 7; ++p) {
            if (!decode_pass(kX0[p], kY0[p], kDX[p], kDY[p], raw_pos)) return false;
        }
    }
    return true;
}

// ============================================================================
// Self-contained JPEG Decoder (SOF0 Baseline + SOF1 Extended + SOF2 Progressive)
// ============================================================================
struct JpegHuff {
    bool valid{false};
    std::array<int, 17> max_code{};
    std::array<int, 17> min_code{};
    std::array<int, 17> val_ptr{};
    std::vector<uint8_t> huff_val;

    bool build(const uint8_t bits[16], const uint8_t* vals, int total) {
        if (total < 0 || total > 256) return false;
        int left = 1;
        for (int i = 0; i < 16; ++i) {
            left = (left << 1) - static_cast<int>(bits[i]);
            if (left < 0) return false;  // Over-subscribed JPEG Huffman table
        }
        huff_val.assign(vals, vals + total);
        int code = 0;
        int k = 0;
        for (int i = 1; i <= 16; ++i) {
            if (bits[i - 1] == 0) {
                max_code[i] = -1;
                min_code[i] = 0;
                val_ptr[i] = 0;
            } else {
                val_ptr[i] = k;
                min_code[i] = code;
                code += bits[i - 1];
                max_code[i] = code - 1;
                k += bits[i - 1];
            }
            code <<= 1;
        }
        valid = true;
        return true;
    }
};

struct JpegBitStream {
    const uint8_t* data{nullptr};
    size_t size{0};
    size_t pos{0};
    uint32_t bit_buf{0};
    int bit_cnt{0};
    bool hit_marker{false};
    int pad_bytes{0};
    bool exhausted{false};

    void reset_bits() {
        bit_buf = 0;
        bit_cnt = 0;
        hit_marker = false;
        pad_bytes = 0;
        exhausted = false;
    }

    bool fill(int need) {
        while (bit_cnt < need) {
            if (hit_marker || pos >= size) {
                bit_buf <<= 8;
                bit_cnt += 8;
                if (++pad_bytes > 4) {
                    exhausted = true;
                    return false;
                }
                continue;
            }
            uint8_t b = data[pos++];
            if (b == 0xFFu) {
                while (pos < size && data[pos] == 0xFFu) ++pos;
                if (pos >= size) {
                    hit_marker = true;
                    bit_buf <<= 8;
                    bit_cnt += 8;
                    if (++pad_bytes > 4) {
                        exhausted = true;
                        return false;
                    }
                    continue;
                }
                const uint8_t nxt = data[pos];
                if (nxt == 0x00u) {
                    ++pos;  // byte-stuffed 0xFF
                } else {
                    // Unread marker (0xFF followed by marker code)
                    --pos;
                    hit_marker = true;
                    bit_buf <<= 8;
                    bit_cnt += 8;
                    if (++pad_bytes > 4) {
                        exhausted = true;
                        return false;
                    }
                    continue;
                }
            }
            bit_buf = (bit_buf << 8) | b;
            bit_cnt += 8;
        }
        return true;
    }

    int get_bits(int n) {
        if (n <= 0 || n > 24) return 0;
        if (!fill(n)) return 0;
        bit_cnt -= n;
        return static_cast<int>((bit_buf >> bit_cnt) & ((1u << n) - 1u));
    }

    int decode_huff(const JpegHuff& h) {
        if (exhausted) return -1;
        int code = 0;
        for (int len = 1; len <= 16; ++len) {
            code = (code << 1) | get_bits(1);
            if (exhausted) return -1;
            if (code <= h.max_code[len]) {
                const int idx = h.val_ptr[len] + (code - h.min_code[len]);
                if (idx < 0 || static_cast<size_t>(idx) >= h.huff_val.size()) return -1;
                return h.huff_val[static_cast<size_t>(idx)];
            }
        }
        return -1;
    }

    int receive_extend(int ssss) {
        if (ssss <= 0 || ssss > 15) return 0;
        int v = get_bits(ssss);
        if (v < static_cast<int>(1u << static_cast<unsigned>(ssss - 1))) {
            v += static_cast<int>(~0u << static_cast<unsigned>(ssss)) + 1;
        }
        return v;
    }
};

void jpeg_idct_8x8(const int16_t coeff[64], const uint16_t quant[64], uint8_t out[64]) {
    static constexpr uint8_t kUnzigzag[64] = {
        0,  1,  5,  6, 14, 15, 27, 28,
        2,  4,  7, 13, 16, 26, 29, 42,
        3,  8, 12, 17, 25, 30, 41, 43,
        9, 11, 18, 24, 31, 40, 44, 53,
       10, 19, 23, 32, 39, 45, 52, 54,
       20, 22, 33, 38, 46, 51, 55, 60,
       21, 34, 37, 47, 50, 56, 59, 61,
       35, 36, 48, 49, 57, 58, 62, 63
    };
    static const auto kCosTable = []() {
        std::array<std::array<float, 8>, 8> t{};
        for (int u = 0; u < 8; ++u) {
            const float cu = (u == 0) ? 0.3535533905932738f : 0.5f;  // (1/sqrt(2) or 1) * 0.5
            for (int x = 0; x < 8; ++x) {
                t[u][x] = cu * static_cast<float>(std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
            }
        }
        return t;
    }();

    float deq[64];
    for (int i = 0; i < 64; ++i) {
        const int zz = kUnzigzag[i];
        deq[i] = static_cast<float>(coeff[zz]) * static_cast<float>(quant[zz]);
    }
    float tmp[64];
    for (int r = 0; r < 8; ++r) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += deq[r * 8 + u] * kCosTable[u][x];
            }
            tmp[r * 8 + x] = sum;
        }
    }
    for (int c = 0; c < 8; ++c) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += tmp[v * 8 + c] * kCosTable[v][y];
            }
            out[y * 8 + c] = clamp_f_u8(sum + 128.0f);
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 4 || data[0] != 0xFFu || data[1] != 0xD8u) {
        err = "invalid JPEG SOI";
        return false;
    }

    uint16_t quant[4][64]{};
    bool quant_valid[4]{};
    JpegHuff huff_dc[4]{};
    JpegHuff huff_ac[4]{};
    uint16_t restart_interval = 0;

    struct Comp {
        uint8_t id{0};
        uint8_t h_samp{1};
        uint8_t v_samp{1};
        uint8_t q_id{0};
        uint8_t dc_id{0};
        uint8_t ac_id{0};
        int dc_pred{0};
        uint32_t blocks_w{0};
        uint32_t blocks_h{0};
        std::vector<int16_t> coeffs;  // [blocks_h * blocks_w * 64]
        std::vector<uint8_t> pixels;  // [blocks_h * 8 * blocks_w * 8]
    };

    uint32_t width = 0, height = 0;
    uint8_t ncomp = 0;
    bool progressive = false;
    bool have_sof = false;
    bool have_sos = false;
    uint16_t exif_orientation = 1;
    uint8_t max_h = 1, max_v = 1;
    uint32_t mcu_w = 0, mcu_h = 0;
    Comp comps[4]{};

    size_t pos = 2;
    while (pos < size) {
        if (data[pos] != 0xFFu) {
            ++pos;
            continue;
        }
        while (pos < size && data[pos] == 0xFFu) ++pos;
        if (pos >= size) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9u) break;  // EOI
        if (marker == 0x00u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) continue;

        if (pos + 2 > size) { err = "JPEG truncated marker length"; return false; }
        const uint16_t mlen = read_be16(data + pos);
        if (mlen < 2 || pos + mlen > size) { err = "JPEG invalid marker length"; return false; }
        const uint8_t* mp = data + pos + 2;
        const size_t payload_len = mlen - 2;
        pos += mlen;

        if (marker == 0xE1u) {
            // APP1: EXIF orientation tag (0x0112)
            const uint16_t ori = parse_exif_orientation_app1(mp, payload_len);
            if (ori >= 1u && ori <= 8u && exif_orientation == 1u) {
                exif_orientation = ori;
            }
        } else if (marker == 0xDBu) {
            // DQT
            size_t qpos = 0;
            while (qpos < payload_len) {
                const uint8_t pq_tq = mp[qpos++];
                const uint8_t pq = pq_tq >> 4;
                const uint8_t tq = pq_tq & 0x0Fu;
                if (tq >= 4u) { err = "JPEG invalid DQT id"; return false; }
                if (pq == 0u) {
                    if (qpos + 64 > payload_len) { err = "JPEG truncated 8-bit DQT"; return false; }
                    for (int i = 0; i < 64; ++i) quant[tq][i] = mp[qpos++];
                } else {
                    if (qpos + 128 > payload_len) { err = "JPEG truncated 16-bit DQT"; return false; }
                    for (int i = 0; i < 64; ++i) { quant[tq][i] = read_be16(mp + qpos); qpos += 2; }
                }
                quant_valid[tq] = true;
            }
        } else if (marker == 0xC4u) {
            // DHT
            size_t hpos = 0;
            while (hpos < payload_len) {
                if (hpos + 17 > payload_len) { err = "JPEG truncated DHT"; return false; }
                const uint8_t tc_th = mp[hpos++];
                const uint8_t tc = tc_th >> 4;
                const uint8_t th = tc_th & 0x0Fu;
                if (tc > 1u || th >= 4u) { err = "JPEG invalid DHT class/id"; return false; }
                const uint8_t* bits = mp + hpos;
                hpos += 16;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits[i];
                if (hpos + static_cast<size_t>(total) > payload_len) {
                    err = "JPEG truncated DHT values";
                    return false;
                }
                const bool ok_h = (tc == 0u) ? huff_dc[th].build(bits, mp + hpos, total)
                                             : huff_ac[th].build(bits, mp + hpos, total);
                if (!ok_h) {
                    err = "JPEG over-subscribed or invalid DHT";
                    return false;
                }
                hpos += static_cast<size_t>(total);
            }
        } else if (marker == 0xDDu) {
            if (payload_len < 2) { err = "JPEG invalid DRI"; return false; }
            restart_interval = read_be16(mp);
        } else if (marker == 0xC0u || marker == 0xC1u || marker == 0xC2u) {
            if (payload_len < 6) { err = "JPEG truncated SOF"; return false; }
            const uint8_t prec = mp[0];
            if (prec != 8u) { err = "JPEG only 8-bit precision supported"; return false; }
            height = read_be16(mp + 1);
            width = read_be16(mp + 3);
            ncomp = mp[5];
            progressive = (marker == 0xC2u);
            if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
                static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels ||
                (ncomp != 1 && ncomp != 3 && ncomp != 4)) {
                err = "JPEG unsupported dimensions (>16M px) or component count";
                return false;
            }
            if (payload_len < 6u + static_cast<size_t>(ncomp) * 3u) {
                err = "JPEG truncated SOF components";
                return false;
            }
            max_h = 1;
            max_v = 1;
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].id = mp[6 + c * 3];
                comps[c].h_samp = mp[6 + c * 3 + 1] >> 4;
                comps[c].v_samp = mp[6 + c * 3 + 1] & 0x0Fu;
                comps[c].q_id = mp[6 + c * 3 + 2];
                if (comps[c].h_samp == 0 || comps[c].v_samp == 0 ||
                    comps[c].h_samp > 4u || comps[c].v_samp > 4u || comps[c].q_id >= 4u) {
                    err = "JPEG invalid component sampling or quant id";
                    return false;
                }
                max_h = std::max(max_h, comps[c].h_samp);
                max_v = std::max(max_v, comps[c].v_samp);
            }
            mcu_w = (width + max_h * 8u - 1u) / (max_h * 8u);
            mcu_h = (height + max_v * 8u - 1u) / (max_v * 8u);
            uint64_t total_coeff_bytes = 0;
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].blocks_w = mcu_w * comps[c].h_samp;
                comps[c].blocks_h = mcu_h * comps[c].v_samp;
                const uint64_t cnt = static_cast<uint64_t>(comps[c].blocks_w) * comps[c].blocks_h * 64u;
                total_coeff_bytes += cnt * sizeof(int16_t);
            }
            if (total_coeff_bytes > kMaxPngRawBytes) {
                err = "JPEG decoded coefficient buffer exceeds limit";
                return false;
            }
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].coeffs.assign(static_cast<size_t>(comps[c].blocks_w) * comps[c].blocks_h * 64u, 0);
            }
            have_sof = true;
        } else if (marker == 0xDAu) {
            // SOS: decode entropy-coded scan
            if (!have_sof) { err = "JPEG SOS before SOF"; return false; }
            if (payload_len < 1) { err = "JPEG truncated SOS"; return false; }
            const uint8_t ns = mp[0];
            if (ns == 0 || ns > ncomp || payload_len < 1u + static_cast<size_t>(ns) * 2u + 3u) {
                err = "JPEG invalid SOS header";
                return false;
            }
            uint8_t scan_comp[4]{};
            for (uint8_t s = 0; s < ns; ++s) {
                const uint8_t cid = mp[1 + s * 2];
                const uint8_t td_ta = mp[1 + s * 2 + 1];
                uint8_t found = 255;
                for (uint8_t c = 0; c < ncomp; ++c) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found == 255) { err = "JPEG unknown SOS component id"; return false; }
                scan_comp[s] = found;
                comps[found].dc_id = td_ta >> 4;
                comps[found].ac_id = td_ta & 0x0Fu;
            }
            const uint8_t ss = mp[1 + ns * 2];
            const uint8_t se = mp[1 + ns * 2 + 1];
            const uint8_t ah = mp[1 + ns * 2 + 2] >> 4;
            const uint8_t al = mp[1 + ns * 2 + 2] & 0x0Fu;
            if (ss > 63 || se > 63 || ss > se || al > 13u || ah > 13u) {
                err = "JPEG invalid spectral selection or successive approximation";
                return false;
            }
            have_sos = true;

            JpegBitStream bs{data, size, pos, 0, 0, false, 0, false};
            for (uint8_t c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
            int eob_run = 0;
            uint32_t mcu_todo = restart_interval;

            auto handle_restart = [&]() {
                if (restart_interval == 0) return;
                if (--mcu_todo == 0) {
                    mcu_todo = restart_interval;
                    bs.reset_bits();
                    if (bs.pos + 1 < bs.size && bs.data[bs.pos] == 0xFFu &&
                        bs.data[bs.pos + 1] >= 0xD0u && bs.data[bs.pos + 1] <= 0xD7u) {
                        bs.pos += 2;
                    }
                    for (uint8_t c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
                    eob_run = 0;
                }
            };

            auto decode_baseline_block = [&](Comp& comp, int16_t* blk) -> bool {
                if (comp.dc_id >= 4 || !huff_dc[comp.dc_id].valid || comp.ac_id >= 4 || !huff_ac[comp.ac_id].valid) {
                    err = "JPEG missing Huffman table";
                    return false;
                }
                const int t = bs.decode_huff(huff_dc[comp.dc_id]);
                if (t < 0 || t > 11) { err = "JPEG invalid DC Huffman symbol"; return false; }
                comp.dc_pred += bs.receive_extend(t);
                blk[0] = static_cast<int16_t>(comp.dc_pred);
                int k = 1;
                while (k < 64) {
                    const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                    if (rs < 0) { err = "JPEG invalid AC Huffman symbol"; return false; }
                    const int r = rs >> 4;
                    const int s = rs & 0x0F;
                    if (s > 11) { err = "JPEG invalid AC magnitude category"; return false; }
                    if (s == 0) {
                        if (r == 15) { k += 16; continue; }
                        break;  // EOB
                    }
                    k += r;
                    if (k >= 64) break;
                    blk[k++] = static_cast<int16_t>(bs.receive_extend(s));
                    if (bs.exhausted) { err = "JPEG truncated entropy scan"; return false; }
                }
                if (bs.exhausted) { err = "JPEG truncated entropy scan"; return false; }
                return true;
            };

            auto decode_prog_block = [&](Comp& comp, int16_t* blk) -> bool {
                if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                if (ss == 0 && se == 0) {
                    if (ah == 0) {
                        if (comp.dc_id >= 4 || !huff_dc[comp.dc_id].valid) { err = "JPEG missing DC table"; return false; }
                        const int t = bs.decode_huff(huff_dc[comp.dc_id]);
                        if (t < 0 || t > 11) { err = "JPEG invalid prog DC symbol"; return false; }
                        comp.dc_pred += bs.receive_extend(t);
                        if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                        blk[0] = static_cast<int16_t>(static_cast<uint32_t>(comp.dc_pred) << al);
                    } else {
                        if (bs.get_bits(1)) {
                            blk[0] = static_cast<int16_t>(static_cast<uint16_t>(blk[0]) |
                                                          static_cast<uint16_t>(1u << al));
                        }
                        if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                    }
                    return true;
                }
                if (comp.ac_id >= 4 || !huff_ac[comp.ac_id].valid) { err = "JPEG missing AC table"; return false; }
                const int p1 = static_cast<int>(1u << al);
                const int m1 = -p1;
                if (ah == 0) {
                    if (eob_run > 0) {
                        --eob_run;
                        return true;
                    }
                    int k = ss;
                    while (k <= se) {
                        const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                        if (rs < 0) { err = "JPEG invalid prog AC symbol"; return false; }
                        const int r = rs >> 4;
                        const int s = rs & 0x0F;
                        if (s > 11) { err = "JPEG invalid prog AC magnitude"; return false; }
                        if (s == 0) {
                            if (r == 15) {
                                k += 16;
                            } else {
                                eob_run = static_cast<int>(1u << r) + bs.get_bits(r) - 1;
                                break;
                            }
                        } else {
                            k += r;
                            if (k > se) break;
                            blk[k++] = static_cast<int16_t>(static_cast<uint32_t>(bs.receive_extend(s)) << al);
                        }
                        if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                    }
                    return !bs.exhausted;
                } else {
                    int k = ss;
                    if (eob_run > 0) {
                        for (; k <= se; ++k) {
                            if (blk[k] != 0 && bs.get_bits(1)) {
                                blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                            }
                        }
                        if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                        --eob_run;
                        return true;
                    }
                    while (k <= se) {
                        const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                        if (rs < 0) { err = "JPEG invalid prog AC refine symbol"; return false; }
                        int r = rs >> 4;
                        const int s = rs & 0x0F;
                        int val = 0;
                        if (s != 0) {
                            val = bs.get_bits(1) ? p1 : m1;
                        } else if (r != 15) {
                            eob_run = static_cast<int>(1u << r) + bs.get_bits(r);
                            for (; k <= se; ++k) {
                                if (blk[k] != 0 && bs.get_bits(1)) {
                                    blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                                }
                            }
                            if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                            --eob_run;
                            break;
                        }
                        while (k <= se) {
                            if (blk[k] != 0) {
                                if (bs.get_bits(1)) {
                                    blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                                }
                            } else {
                                if (r == 0) {
                                    blk[k] = static_cast<int16_t>(val);
                                    ++k;
                                    break;
                                }
                                --r;
                            }
                            ++k;
                        }
                        if (bs.exhausted) { err = "JPEG truncated progressive scan"; return false; }
                    }
                    return !bs.exhausted;
                }
            };

            if (ns == 1 && (progressive || ncomp > 1)) {
                Comp& comp = comps[scan_comp[0]];
                const uint32_t active_bw = (width * comp.h_samp + max_h * 8u - 1u) / (max_h * 8u);
                const uint32_t active_bh = (height * comp.v_samp + max_v * 8u - 1u) / (max_v * 8u);
                for (uint32_t by = 0; by < active_bh; ++by) {
                    for (uint32_t bx = 0; bx < active_bw; ++bx) {
                        int16_t* blk = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                        const bool ok = progressive ? decode_prog_block(comp, blk) : decode_baseline_block(comp, blk);
                        if (!ok) return false;
                        handle_restart();
                    }
                }
            } else {
                for (uint32_t my = 0; my < mcu_h; ++my) {
                    for (uint32_t mx = 0; mx < mcu_w; ++mx) {
                        for (uint8_t s = 0; s < ns; ++s) {
                            Comp& comp = comps[scan_comp[s]];
                            for (uint8_t vy = 0; vy < comp.v_samp; ++vy) {
                                for (uint8_t hx = 0; hx < comp.h_samp; ++hx) {
                                    const uint32_t bx = mx * comp.h_samp + hx;
                                    const uint32_t by = my * comp.v_samp + vy;
                                    int16_t* blk = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                                    const bool ok = progressive ? decode_prog_block(comp, blk) : decode_baseline_block(comp, blk);
                                    if (!ok) return false;
                                }
                            }
                        }
                        handle_restart();
                    }
                }
            }
            pos = bs.pos;
        }
    }

    if (!have_sof || !have_sos) {
        err = "JPEG missing SOF or SOS marker";
        return false;
    }

    // Run IDCT on all component blocks
    for (uint8_t c = 0; c < ncomp; ++c) {
        Comp& comp = comps[c];
        if (!quant_valid[comp.q_id]) {
            err = "JPEG missing quantization table";
            return false;
        }
        const uint32_t pw = comp.blocks_w * 8u;
        const uint32_t ph = comp.blocks_h * 8u;
        comp.pixels.assign(static_cast<size_t>(pw) * ph, 0);
        uint8_t blk_out[64];
        for (uint32_t by = 0; by < comp.blocks_h; ++by) {
            for (uint32_t bx = 0; bx < comp.blocks_w; ++bx) {
                const int16_t* cf = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                jpeg_idct_8x8(cf, quant[comp.q_id], blk_out);
                for (uint32_t y = 0; y < 8u; ++y) {
                    std::memcpy(comp.pixels.data() + static_cast<size_t>(by * 8u + y) * pw + bx * 8u,
                                blk_out + y * 8u, 8u);
                }
            }
        }
    }

    out.width = width;
    out.height = height;
    out.pixels.resize(static_cast<size_t>(width) * height * 3u);

    auto sample_comp = [&](uint8_t c, uint32_t x, uint32_t y) -> uint8_t {
        const Comp& comp = comps[c];
        const uint32_t sx = (x * comp.h_samp) / max_h;
        const uint32_t sy = (y * comp.v_samp) / max_v;
        const uint32_t pw = comp.blocks_w * 8u;
        return comp.pixels[static_cast<size_t>(sy) * pw + sx];
    };

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* dst = out.pixels.data() + (static_cast<size_t>(y) * width + x) * 3u;
            if (ncomp == 1) {
                const uint8_t g = sample_comp(0, x, y);
                dst[0] = dst[1] = dst[2] = g;
            } else if (ncomp == 3) {
                const float Y = static_cast<float>(sample_comp(0, x, y));
                const float Cb = static_cast<float>(sample_comp(1, x, y)) - 128.0f;
                const float Cr = static_cast<float>(sample_comp(2, x, y)) - 128.0f;
                dst[0] = clamp_f_u8(Y + 1.402f * Cr);
                dst[1] = clamp_f_u8(Y - 0.344136f * Cb - 0.714136f * Cr);
                dst[2] = clamp_f_u8(Y + 1.772f * Cb);
            } else {
                // 4-component Adobe YCCK/CMYK fallback
                const float C = static_cast<float>(sample_comp(0, x, y));
                const float M = static_cast<float>(sample_comp(1, x, y));
                const float Y = static_cast<float>(sample_comp(2, x, y));
                const float K = static_cast<float>(sample_comp(3, x, y));
                dst[0] = clamp_f_u8((C * K) / 255.0f);
                dst[1] = clamp_f_u8((M * K) / 255.0f);
                dst[2] = clamp_f_u8((Y * K) / 255.0f);
            }
        }
    }
    if (exif_orientation >= 2u && exif_orientation <= 8u) {
        apply_exif_orientation(out, exif_orientation);
    }
    return true;
}

// Optional runtime libwebp loader (zero build-time dependency).
bool decode_webp(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    using FnWebPDecodeRGB = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
    using FnWebPFree = void (*)(void*);

    struct WebpApi {
        FnWebPDecodeRGB decode_rgb{nullptr};
        FnWebPFree webp_free{nullptr};
    };
    static std::once_flag s_once;
    static WebpApi s_api{};
    std::call_once(s_once, []() {
        void* handle = nullptr;
#ifdef _WIN32
        handle = static_cast<void*>(::LoadLibraryA("libwebp.dll"));
        if (!handle) handle = static_cast<void*>(::LoadLibraryA("webp.dll"));
        if (handle) {
            s_api.decode_rgb = reinterpret_cast<FnWebPDecodeRGB>(
                ::GetProcAddress(static_cast<HMODULE>(handle), "WebPDecodeRGB"));
            s_api.webp_free = reinterpret_cast<FnWebPFree>(
                ::GetProcAddress(static_cast<HMODULE>(handle), "WebPFree"));
        }
#else
        handle = ::dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = ::dlopen("libwebp.so.6", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = ::dlopen("libwebp.so", RTLD_LAZY | RTLD_LOCAL);
        if (handle) {
            s_api.decode_rgb = reinterpret_cast<FnWebPDecodeRGB>(::dlsym(handle, "WebPDecodeRGB"));
            s_api.webp_free = reinterpret_cast<FnWebPFree>(::dlsym(handle, "WebPFree"));
        }
#endif
    });

    if (!s_api.decode_rgb) {
        err = "WebP image requires libwebp (not available at runtime)";
        return false;
    }

    int w = 0, h = 0;
    uint8_t* rgb = s_api.decode_rgb(data, size, &w, &h);
    if (!rgb) {
        err = "libwebp failed to decode WebP image";
        return false;
    }
    auto free_rgb = [&](void* p) {
        if (s_api.webp_free) s_api.webp_free(p);
        else std::free(p);
    };
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels) {
        free_rgb(rgb);
        err = "WebP image dimensions exceed supported limit (>16M px)";
        return false;
    }
    out.width = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    out.pixels.assign(rgb, rgb + nbytes);
    free_rgb(rgb);
    return true;
}

// ============================================================================
// Self-contained PPM / PGM (P5 / P6) and BMP (24/32-bit) Decoders
// ============================================================================
bool decode_pnm(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 7 || data[0] != 'P' || (data[1] != '5' && data[1] != '6')) {
        err = "invalid PNM magic";
        return false;
    }
    const bool is_rgb = (data[1] == '6');
    size_t pos = 2;
    auto next_int = [&](uint32_t& val) -> bool {
        while (pos < size) {
            if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') ++pos;
            } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
                ++pos;
            } else {
                break;
            }
        }
        if (pos >= size || data[pos] < '0' || data[pos] > '9') return false;
        uint64_t v = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10u + static_cast<uint64_t>(data[pos++] - '0');
            if (v > 65535u) return false;
        }
        val = static_cast<uint32_t>(v);
        return true;
    };

    uint32_t w = 0, h = 0, maxv = 0;
    if (!next_int(w) || !next_int(h) || !next_int(maxv) || pos >= size) {
        err = "malformed PNM header";
        return false;
    }
    if (w == 0 || h == 0 || w > 16384 || h > 16384 ||
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels || maxv != 255u) {
        err = "unsupported PNM dimensions or maxval";
        return false;
    }
    ++pos;  // single whitespace byte separating header from binary raster
    const size_t need = static_cast<size_t>(w) * h * (is_rgb ? 3u : 1u);
    if (need > size - pos) {
        err = "PNM pixel payload truncated";
        return false;
    }
    out.width = w;
    out.height = h;
    out.pixels.resize(static_cast<size_t>(w) * h * 3u);
    if (is_rgb) {
        std::memcpy(out.pixels.data(), data + pos, need);
    } else {
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            const uint8_t g = data[pos + i];
            out.pixels[i * 3u + 0u] = g;
            out.pixels[i * 3u + 1u] = g;
            out.pixels[i * 3u + 2u] = g;
        }
    }
    return true;
}

bool decode_bmp(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 54 || data[0] != 'B' || data[1] != 'M') {
        err = "invalid BMP header";
        return false;
    }
    const uint32_t data_off = read_le32(data + 10);
    const int32_t w_s = read_le32s(data + 18);
    const int32_t h_s = read_le32s(data + 22);
    const uint16_t bpp = read_le16(data + 28);
    const uint32_t comp = read_le32(data + 30);
    const int64_t h_abs = std::llabs(static_cast<int64_t>(h_s));
    if (w_s <= 0 || h_abs == 0 || w_s > 16384 || h_abs > 16384 ||
        static_cast<uint64_t>(w_s) * static_cast<uint64_t>(h_abs) > kMaxImagePixels ||
        comp != 0 || (bpp != 24 && bpp != 32)) {
        err = "unsupported BMP format (need uncompressed 24/32-bit, <=16M px)";
        return false;
    }
    const uint32_t w = static_cast<uint32_t>(w_s);
    const uint32_t h = static_cast<uint32_t>(h_abs);
    const bool top_down = (h_s < 0);
    const uint32_t ch = bpp / 8u;
    const size_t row_stride = ((static_cast<size_t>(w) * ch + 3u) & ~3u);
    if (data_off > size || static_cast<uint64_t>(row_stride) * h > size - data_off) {
        err = "BMP pixel payload truncated";
        return false;
    }
    out.width = w;
    out.height = h;
    out.pixels.resize(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t* src_row = data + data_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst_row = out.pixels.data() + static_cast<size_t>(y) * w * 3u;
        for (uint32_t x = 0; x < w; ++x) {
            dst_row[x * 3u + 0u] = src_row[x * ch + 2u];
            dst_row[x * 3u + 1u] = src_row[x * ch + 1u];
            dst_row[x * 3u + 2u] = src_row[x * ch + 0u];
        }
    }
    return true;
}

// Keys cubic kernel (a = -0.5, matching Pillow Image.BICUBIC)
}  // namespace

bool decode_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err) {
    static const auto kTable = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;  // URL-safe variant
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();

    out.clear();
    out.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err = "invalid base64: non-padding character after '='";
            return false;
        }
        const int8_t val = kTable[ch];
        if (val < 0) {
            err = "invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool parse_data_uri_base64(std::string_view uri,
                           std::string& out_mime,
                           std::vector<uint8_t>& out_bytes,
                           std::string& err) {
    if (uri.size() < 5u || uri.substr(0, 5u) != "data:") {
        err = "image_url must be a base64 data: URI (e.g. data:image/png;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',', 5u);
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing comma separator";
        return false;
    }
    const std::string_view meta = uri.substr(5u, comma - 5u);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must be base64-encoded (;base64)";
        return false;
    }
    out_mime = std::string(meta.substr(0, b64_pos));
    return decode_base64(uri.substr(comma + 1u), out_bytes, err);
}

uint16_t parse_exif_orientation_app1(const uint8_t* payload, size_t len) noexcept {
    // Expect "Exif\0\0" + 8-byte TIFF header (II/MM + 0x002A + IFD0 offset).
    if (!payload || len < 14u) return 1u;
    if (std::memcmp(payload, "Exif\0\0", 6u) != 0) return 1u;
    const uint8_t* tiff = payload + 6u;
    const size_t tiff_len = len - 6u;
    if (tiff_len < 8u) return 1u;

    const bool little = (tiff[0] == 'I' && tiff[1] == 'I');
    const bool big = (tiff[0] == 'M' && tiff[1] == 'M');
    if (!little && !big) return 1u;

    auto r16 = [&](const uint8_t* p) -> uint16_t { return little ? read_le16(p) : read_be16(p); };
    auto r32 = [&](const uint8_t* p) -> uint32_t { return little ? read_le32(p) : read_be32(p); };

    if (r16(tiff + 2u) != 0x002Au) return 1u;
    const uint32_t ifd_off = r32(tiff + 4u);
    if (ifd_off < 8u || static_cast<size_t>(ifd_off) + 2u > tiff_len) return 1u;

    const uint16_t num_entries = r16(tiff + ifd_off);
    const size_t entries_off = static_cast<size_t>(ifd_off) + 2u;
    for (uint16_t i = 0; i < num_entries; ++i) {
        const size_t eoff = entries_off + static_cast<size_t>(i) * 12u;
        if (eoff + 12u > tiff_len) break;
        const uint16_t tag = r16(tiff + eoff);
        if (tag != 0x0112u) continue;
        const uint16_t type = r16(tiff + eoff + 2u);
        const uint32_t count = r32(tiff + eoff + 4u);
        if (type == 3u && count == 1u) {
            const uint16_t val = r16(tiff + eoff + 8u);
            if (val >= 1u && val <= 8u) return val;
        }
        break;
    }
    return 1u;
}

void apply_exif_orientation(RgbImage& img, uint16_t orientation) {
    if (orientation < 2u || orientation > 8u) return;
    if (img.width == 0u || img.height == 0u ||
        img.pixels.size() != static_cast<size_t>(img.width) * img.height * 3u) {
        return;
    }
    const uint32_t w = img.width;
    const uint32_t h = img.height;
    const bool swap_dims = (orientation >= 5u);
    const uint32_t dst_w = swap_dims ? h : w;
    const uint32_t dst_h = swap_dims ? w : h;
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * dst_h * 3u);

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t dx = x;
            uint32_t dy = y;
            switch (orientation) {
                case 2u: dx = w - 1u - x; dy = y; break;              // Flip horizontal
                case 3u: dx = w - 1u - x; dy = h - 1u - y; break;     // Rotate 180
                case 4u: dx = x; dy = h - 1u - y; break;              // Flip vertical
                case 5u: dx = y; dy = x; break;                       // Transpose
                case 6u: dx = h - 1u - y; dy = x; break;              // Rotate 90 CW
                case 7u: dx = h - 1u - y; dy = w - 1u - x; break;     // Transverse
                case 8u: dx = y; dy = w - 1u - x; break;              // Rotate 270 CW
                default: break;
            }
            const uint8_t* src_px = img.pixels.data() + (static_cast<size_t>(y) * w + x) * 3u;
            uint8_t* dst_px = dst.data() + (static_cast<size_t>(dy) * dst_w + dx) * 3u;
            dst_px[0] = src_px[0];
            dst_px[1] = src_px[1];
            dst_px[2] = src_px[2];
        }
    }
    img.width = dst_w;
    img.height = dst_h;
    img.pixels = std::move(dst);
}

bool decode_image_bytes(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (!data || size < 4u) {
        err = "image payload too small";
        return false;
    }
    if (size >= 8u && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return decode_png(data, size, out, err);
    }
    if (data[0] == 0xFFu && data[1] == 0xD8u) {
        return decode_jpeg(data, size, out, err);
    }
    if (size >= 12u && std::memcmp(data, "RIFF", 4u) == 0 && std::memcmp(data + 8u, "WEBP", 4u) == 0) {
        return decode_webp(data, size, out, err);
    }
    if (data[0] == 'P' && (data[1] == '5' || data[1] == '6')) {
        return decode_pnm(data, size, out, err);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, size, out, err);
    }
    err = "unsupported image format (supported: PNG, JPEG, WebP via libwebp, PPM/PGM, BMP)";
    return false;
}

bool decode_image_file(const std::string& path, RgbImage& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(path, raw, err)) return false;
    return decode_image_bytes(raw.data(), raw.size(), out, err);
}


}  // namespace extensa
