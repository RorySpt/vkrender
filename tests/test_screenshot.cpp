// Verifies the PNG writer by decoding its output with an independent decoder (the
// vendored stb_image, which the engine already uses for reading textures). Encoding and
// then decoding with code that shares no logic is what makes this a check of the format
// rather than of one implementation's self-consistency.

#include "core/screenshot.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace
{

int failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// A deterministic pattern with a distinct value in every channel, so a channel swap or a
// row-order mistake cannot pass.
std::vector<uint8_t> make_pattern(uint32_t width, uint32_t height)
{
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4u);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const size_t i = (static_cast<size_t>(y) * width + x) * 4u;
            pixels[i + 0] = static_cast<uint8_t>((x * 7u + y * 13u) & 0xFFu);
            pixels[i + 1] = static_cast<uint8_t>((x * 3u + 29u) & 0xFFu);
            pixels[i + 2] = static_cast<uint8_t>((y * 5u + 101u) & 0xFFu);
            pixels[i + 3] = 255;
        }
    }
    return pixels;
}

void round_trip(const std::string& path, uint32_t width, uint32_t height, const std::string& label)
{
    const std::vector<uint8_t> pixels = make_pattern(width, height);
    std::string error;
    check(vkengine::write_png_rgba8(path, width, height, pixels.data(), static_cast<size_t>(width) * 4u, error),
          label + ": write failed: " + error);

    int decoded_width = 0;
    int decoded_height = 0;
    int channels = 0;
    // stbi_load forces 4 channels, so the comparison is on RGBA regardless of how the
    // decoder classified the file.
    unsigned char* decoded = stbi_load(path.c_str(), &decoded_width, &decoded_height, &channels, 4);
    check(decoded != nullptr, label + ": stb_image could not decode the file");
    if (decoded == nullptr)
    {
        return;
    }
    check(decoded_width == static_cast<int>(width) && decoded_height == static_cast<int>(height),
          label + ": decoded size does not match");
    const size_t bytes = static_cast<size_t>(width) * height * 4u;
    if (decoded_width == static_cast<int>(width) && decoded_height == static_cast<int>(height))
    {
        check(std::memcmp(decoded, pixels.data(), bytes) == 0, label + ": pixel data does not match");
    }
    stbi_image_free(decoded);
}

} // namespace

int main()
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "vkengine_screenshot_test";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    // Small, odd-sized, and larger than one stored deflate block (65535 bytes): a
    // 200x200 RGBA image needs 160400 bytes of pixel data, so the multi-block path in the
    // zlib stream is exercised rather than assumed.
    round_trip((dir / "small.png").string(), 8, 4, "8x4");
    round_trip((dir / "odd.png").string(), 17, 33, "17x33");
    round_trip((dir / "multi_block.png").string(), 200, 200, "200x200");

    // A padded stride must be honoured: the writer is told the row pitch rather than
    // assuming the buffer is packed.
    {
        const uint32_t width = 5;
        const uint32_t height = 3;
        const size_t stride = 64; // deliberately larger than 5 * 4
        std::vector<uint8_t> padded(stride * height, 0xAB);
        const std::vector<uint8_t> pixels = make_pattern(width, height);
        for (uint32_t y = 0; y < height; ++y)
        {
            std::memcpy(padded.data() + y * stride, pixels.data() + static_cast<size_t>(y) * width * 4u, width * 4u);
        }
        std::string error;
        const std::string path = (dir / "padded.png").string();
        check(vkengine::write_png_rgba8(path, width, height, padded.data(), stride, error),
              "padded: write failed: " + error);
        int w = 0;
        int h = 0;
        int c = 0;
        unsigned char* decoded = stbi_load(path.c_str(), &w, &h, &c, 4);
        check(decoded != nullptr, "padded: stb_image could not decode the file");
        if (decoded != nullptr)
        {
            check(std::memcmp(decoded, pixels.data(), pixels.size()) == 0, "padded: pixel data does not match");
            stbi_image_free(decoded);
        }
    }

    // Rejections must be reported rather than producing a file.
    {
        std::string error;
        check(!vkengine::write_png_rgba8((dir / "bad.png").string(), 0, 4, nullptr, 0, error),
              "zero width must be rejected");
        check(!error.empty(), "a rejection must carry a message");
    }

    std::filesystem::remove_all(dir, ec);
    if (failures == 0)
    {
        std::printf("screenshot: all checks passed\n");
        return 0;
    }
    std::printf("screenshot: %d check(s) failed\n", failures);
    return 1;
}
