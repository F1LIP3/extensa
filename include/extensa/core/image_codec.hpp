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

// Apply EXIF 0x0112 orientation (1..8) in-place to an RGB8 image. Values outside 2..8 are a no-op.
void apply_exif_orientation(RgbImage& img, uint16_t orientation);

// Parse EXIF 0x0112 orientation tag from an APP1 EXIF payload (starting with "Exif\0\0").
// Returns 1..8 when present, or 1 if absent/malformed.
uint16_t parse_exif_orientation_app1(const uint8_t* payload, size_t len) noexcept;

// Self-contained image decoders (PNG, JPEG baseline/progressive + EXIF, optional runtime libwebp, PPM/PGM, BMP -> RGB8).
bool decode_image_bytes(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_image_file(const std::string& path, RgbImage& out, std::string& err);

}  // namespace extensa
