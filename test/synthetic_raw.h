// Minimal TIFF-based raw files, for tests of formats we have no sample of.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace synthetic_raw {

struct TiffTag {
    uint16_t id;
    uint16_t type;               // 1 BYTE, 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL
    std::vector<uint32_t> values;  // RATIONAL: numerator, denominator pairs
};

inline TiffTag ascii_tag(uint16_t id, const std::string& s)
{
    TiffTag t{id, 2, {}};
    for (char c : s) t.values.push_back(static_cast<unsigned char>(c));
    t.values.push_back(0);
    return t;
}

inline void put(std::vector<uint8_t>& out, uint32_t v, int bytes)
{
    for (int i = 0; i < bytes; ++i) out.push_back((v >> (8 * i)) & 0xff);
}

// Little-endian TIFF with one IFD and one strip.
inline std::vector<uint8_t> make_tiff(std::vector<TiffTag> tags,
                               const std::vector<uint8_t>& strip)
{
    tags.push_back({273, 4, {0}});  // StripOffsets, filled in below
    tags.push_back({279, 4, {static_cast<uint32_t>(strip.size())}});
    std::sort(tags.begin(), tags.end(),
              [](const TiffTag& a, const TiffTag& b) { return a.id < b.id; });

    auto value_size = [](uint16_t type) { return type <= 2 ? 1 : type == 3 ? 2 : 4; };
    const uint32_t extra_start = static_cast<uint32_t>(8 + 2 + tags.size() * 12 + 4);
    uint32_t extra_size = 0;
    for (const auto& t : tags) {
        uint32_t n = static_cast<uint32_t>(t.values.size()) * value_size(t.type);
        if (n > 4) extra_size += (n + 1) & ~1u;
    }
    for (auto& t : tags)
        if (t.id == 273) t.values[0] = extra_start + extra_size;

    std::vector<uint8_t> out = {'I', 'I', 42, 0, 8, 0, 0, 0};
    std::vector<uint8_t> extra;
    put(out, static_cast<uint32_t>(tags.size()), 2);
    for (const auto& t : tags) {
        std::vector<uint8_t> payload;
        for (uint32_t v : t.values) put(payload, v, value_size(t.type));
        put(out, t.id, 2);
        put(out, t.type, 2);
        put(out, static_cast<uint32_t>(t.type == 5 ? t.values.size() / 2
                                                   : t.values.size()), 4);
        if (payload.size() <= 4) {
            payload.resize(4);
            out.insert(out.end(), payload.begin(), payload.end());
        } else {
            put(out, extra_start + static_cast<uint32_t>(extra.size()), 4);
            if (payload.size() % 2) payload.push_back(0);
            extra.insert(extra.end(), payload.begin(), payload.end());
        }
    }
    put(out, 0, 4);  // no next IFD
    out.insert(out.end(), extra.begin(), extra.end());
    out.insert(out.end(), strip.begin(), strip.end());
    return out;
}

// Sony ARW2 file: 11-bit codes that go through the tone curve of tag 0x7010
// (the values are those of the ILCE-7M3 and ILCE-6000).  Every pixel of a row
// has the same code, increasing with the row: 0, 8, .. 2040.
constexpr int arw2_w = 64, arw2_h = 256;
inline int arw2_code(int row) { return row * 8; }

// The linear level LibRaw should decode for a row.
inline int arw2_level(int row)
{
    static const std::vector<int> curve = [] {
        std::vector<int> c(4096);
        const int knee[] = {0, 2000, 2600, 3225, 3525, 4095};
        for (int i = 0; i < 5; ++i)
            for (int j = knee[i] + 1; j <= knee[i + 1]; ++j)
                c[j] = c[j - 1] + (1 << i);
        return c;
    }();
    return curve[arw2_code(row) * 2];
}

inline std::vector<uint8_t> make_arw2()
{
    std::vector<uint8_t> strip;
    for (int row = 0; row < arw2_h; ++row) {
        // 16-pixel block: max, min, index of max, index of min, 14 deltas of 0.
        uint32_t v = static_cast<uint32_t>(arw2_code(row));
        for (int block = 0; block < arw2_w / 16; ++block) {
            put(strip, v | v << 11 | 0u << 22 | 1u << 26, 4);
            strip.insert(strip.end(), 12, 0);
        }
    }
    return make_tiff({
        {256, 4, {arw2_w}}, {257, 4, {arw2_h}},
        {258, 3, {12}}, {259, 3, {32767}}, {262, 3, {32803}},
        ascii_tag(271, "SONY"), ascii_tag(272, "ILCE-7M3"),
        {277, 3, {1}}, {278, 4, {arw2_h}},
        {33421, 3, {2, 2}}, {33422, 1, {0, 1, 1, 2}},
        {0x7010, 3, {8000, 10400, 12900, 14100}},
    }, strip);
}

// Writes the bytes to a temporary file, removed on destruction.
struct TempFile {
    std::string path = "/tmp/chiaroscuro_synthetic_XXXXXX";

    explicit TempFile(const std::vector<uint8_t>& bytes)
    {
        int fd = mkstemp(&path[0]);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        bool ok = write(fd, bytes.data(), bytes.size())
                  == static_cast<ssize_t>(bytes.size());
        close(fd);
        if (!ok) {
            unlink(path.c_str());
            throw std::runtime_error("write failed");
        }
    }
    ~TempFile() { unlink(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

} // namespace synthetic_raw
