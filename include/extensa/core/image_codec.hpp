#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa {

struct RgbImage {
    uint32_t width{0};
    uint32_t height{0};
    std::vector<uint8_t> pixels;  // [height, width, 3] RGB row-major
};

// Base64 & data URI helpers (zero external dependencies).
bool decode_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err);
bool parse_data_uri_base64(std::string_view uri,
                           std::string& out_mime,
                           std::vector<uint8_t>& out_bytes,
                           std::string& err);

// Self-contained image decoders (PNG, JPEG baseline/progressive, PPM/PGM, BMP -> RGB8).
bool decode_image_bytes(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_image_file(const std::string& path, RgbImage& out, std::string& err);

}  // namespace extensa
