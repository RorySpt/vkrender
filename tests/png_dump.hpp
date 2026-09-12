#pragma once

// Loading the engine's dump files, for the tests that compare them.
//
// A dump is an ordinary 8-bit RGBA PNG whose four bytes per texel are the raw bytes of one
// texel of the image it came from: a 32-bit depth in the depth dump, two 16-bit halves of
// motion in the velocity dump. Comparing pixels therefore compares the engine's own values,
// bit for bit, with no decoding step in between -- which is the point of the encoding.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <stb_image.h>

namespace vkengine::test
{

struct Image
{
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels; // RGBA, as the dump was written
    std::string error;

    bool ok() const { return error.empty(); }
    size_t texels() const { return static_cast<size_t>(width) * static_cast<size_t>(height); }
};

inline Image load_image(const std::filesystem::path& path)
{
    Image image;
    int channels = 0;
    unsigned char* data = stbi_load(path.string().c_str(), &image.width, &image.height, &channels, 4);
    if (data == nullptr)
    {
        image.error = stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown";
        return image;
    }
    image.pixels.assign(data, data + static_cast<size_t>(image.width) * image.height * 4u);
    stbi_image_free(data);
    return image;
}

// How many bytes differ, for the dumps whose contents are opaque 32-bit values that are
// either equal or not (the depth and shadow maps).
inline long long differing_bytes(const Image& a, const Image& b)
{
    if (a.pixels.size() != b.pixels.size())
    {
        return -1;
    }
    long long differing = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i)
    {
        differing += a.pixels[i] != b.pixels[i] ? 1 : 0;
    }
    return differing;
}

// The two halves of one texel, as the engine wrote them.
inline uint16_t half_at(const Image& image, size_t texel, int component)
{
    const size_t at = texel * 4u + static_cast<size_t>(component) * 2u;
    return static_cast<uint16_t>(image.pixels[at] | (image.pixels[at + 1] << 8));
}

// A half decoded to float, by the same rules the hardware uses.
inline float half_to_float(uint16_t bits)
{
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 0x1Fu;
    const uint32_t mantissa = bits & 0x3FFu;
    uint32_t out = 0;
    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            out = sign; // +/- zero
        }
        else
        {
            // Subnormal: renormalize into a float32. The engine's motion vectors are UV
            // offsets, and the ones the sky produces in a still frame land here -- they are
            // rounding noise at 1e-7, not motion.
            uint32_t m = mantissa;
            int shift = 0;
            while ((m & 0x400u) == 0)
            {
                m <<= 1;
                ++shift;
            }
            m &= 0x3FFu;
            const uint32_t e = static_cast<uint32_t>(127 - 15 - shift);
            out = sign | (e << 23) | (m << 13);
        }
    }
    else if (exponent == 31)
    {
        out = sign | 0x7F800000u | (mantissa << 13); // inf or nan
    }
    else
    {
        out = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

// The largest absolute difference between two dumps' halves, and how many halves differ by
// more than `tolerance`. Motion is a continuous quantity, so equality is not the question --
// both numbers are reported so a tolerance cannot hide a real difference.
struct MotionDifference
{
    float max_abs = 0.0f;
    long long beyond_tolerance = 0;
    long long halves = 0;
};

inline MotionDifference motion_difference(const Image& a, const Image& b, float tolerance)
{
    MotionDifference result;
    if (a.pixels.size() != b.pixels.size())
    {
        return result;
    }
    for (size_t texel = 0; texel < a.texels(); ++texel)
    {
        for (int component = 0; component < 2; ++component)
        {
            const float va = half_to_float(half_at(a, texel, component));
            const float vb = half_to_float(half_at(b, texel, component));
            const float delta = std::abs(va - vb);
            if (delta > result.max_abs)
            {
                result.max_abs = delta;
            }
            result.beyond_tolerance += delta > tolerance ? 1 : 0;
            ++result.halves;
        }
    }
    return result;
}

// The largest magnitude in one dump, and how many halves exceed `threshold`. The count is
// what separates "a still frame" from "a frame whose objects report motion": rounding noise
// and a real velocity differ by orders of magnitude, not by a constant.
inline float max_abs_half(const Image& image, float threshold, long long& beyond)
{
    float max_abs = 0.0f;
    beyond = 0;
    for (size_t texel = 0; texel < image.texels(); ++texel)
    {
        for (int component = 0; component < 2; ++component)
        {
            const float value = std::abs(half_to_float(half_at(image, texel, component)));
            if (value > max_abs)
            {
                max_abs = value;
            }
            beyond += value > threshold ? 1 : 0;
        }
    }
    return max_abs;
}

} // namespace vkengine::test
