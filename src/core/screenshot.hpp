#pragma once

#include <cstdint>
#include <string>

namespace vkengine
{

// Writes 8-bit RGBA pixels as a PNG.
//
// Hand-written rather than pulled in as a dependency: the engine vendors only stb_image
// (the reader), and a second whole header for one diagnostic path is more surface than the
// format needs here -- PNG's stored-deflate mode makes a valid file a thirty-line encoder.
// What it buys is the ability to compare two runs' output pixel by pixel, which is the
// check that an optimization changed the work and not the picture.
//
// `stride` is the byte distance between rows, so a caller can pass a tightly packed buffer
// (stride == width * 4) or a padded one. Returns false and fills `error` when the file
// cannot be written.
bool write_png_rgba8(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba, size_t stride,
                     std::string& error);

} // namespace vkengine
