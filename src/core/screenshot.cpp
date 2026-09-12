#include "core/screenshot.hpp"

#include "core/log.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace vkengine
{

namespace
{

    // PNG's CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320): the checksum every chunk
    // carries over its type and data.
    uint32_t crc32_bytes(const uint8_t* data, size_t size)
    {
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < size; ++i)
        {
            crc ^= data[i];
            for (int bit = 0; bit < 8; ++bit)
            {
                crc = (crc >> 1) ^ (0xEDB88320u & (~(crc & 1u) + 1u));
            }
        }
        return crc ^ 0xFFFFFFFFu;
    }

    // zlib's Adler-32, the checksum of the decompressed stream.
    uint32_t adler32_bytes(const uint8_t* data, size_t size)
    {
        constexpr uint32_t kModulus = 65521u;
        uint32_t a = 1;
        uint32_t b = 0;
        for (size_t i = 0; i < size; ++i)
        {
            a = (a + data[i]) % kModulus;
            b = (b + a) % kModulus;
        }
        return (b << 16) | a;
    }

    void append_u32_be(std::vector<uint8_t>& out, uint32_t value)
    {
        out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
        out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>(value & 0xFFu));
    }

    // One chunk: length, type, data, CRC over (type, data).
    void append_chunk(std::vector<uint8_t>& out, const char type[5], const uint8_t* data, size_t size)
    {
        append_u32_be(out, static_cast<uint32_t>(size));
        const size_t crc_start = out.size();
        out.insert(out.end(), type, type + 4);
        if (size > 0)
        {
            out.insert(out.end(), data, data + size);
        }
        append_u32_be(out, crc32_bytes(out.data() + crc_start, out.size() - crc_start));
    }

    // A zlib stream whose deflate blocks are all "stored" (uncompressed). Stored blocks are
    // limited to 65535 bytes, so a frame becomes a sequence of them; the last one sets the
    // final-block bit. No compression means no entropy coder to get wrong, and a screenshot
    // is a diagnostic artifact rather than something shipped.
    void append_zlib_stored(std::vector<uint8_t>& out, const uint8_t* data, size_t size)
    {
        constexpr size_t kMaxBlock = 65535;
        // CMF/FLG: deflate, 32K window, no preset dictionary, fastest compression level.
        out.push_back(0x78);
        out.push_back(0x01);
        size_t offset = 0;
        do
        {
            const size_t block = (size - offset) < kMaxBlock ? (size - offset) : kMaxBlock;
            const bool last = (offset + block) >= size;
            out.push_back(last ? 0x01 : 0x00);
            const uint16_t length = static_cast<uint16_t>(block);
            const uint16_t inverse = static_cast<uint16_t>(~length);
            out.push_back(static_cast<uint8_t>(length & 0xFFu));
            out.push_back(static_cast<uint8_t>((length >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(inverse & 0xFFu));
            out.push_back(static_cast<uint8_t>((inverse >> 8) & 0xFFu));
            if (block > 0)
            {
                out.insert(out.end(), data + offset, data + offset + block);
            }
            offset += block;
        } while (offset < size);
        append_u32_be(out, adler32_bytes(data, size));
    }

} // namespace

bool write_png_rgba8(const std::string& path, uint32_t width, uint32_t height, const uint8_t* rgba, size_t stride,
                     std::string& error)
{
    if (width == 0 || height == 0 || rgba == nullptr)
    {
        error = "image dimensions must be non-zero";
        return false;
    }
    if (stride < static_cast<size_t>(width) * 4u)
    {
        error = "row stride is smaller than one row of RGBA8 pixels";
        return false;
    }

    // Scanlines, each prefixed with filter type 0 (None). Filtering exists to help the
    // compressor; with stored blocks there is nothing to help.
    const size_t row_bytes = static_cast<size_t>(width) * 4u;
    std::vector<uint8_t> raw;
    raw.reserve((row_bytes + 1) * height);
    for (uint32_t y = 0; y < height; ++y)
    {
        raw.push_back(0);
        raw.insert(raw.end(), rgba + static_cast<size_t>(y) * stride,
                   rgba + static_cast<size_t>(y) * stride + row_bytes);
    }

    std::vector<uint8_t> png;
    png.reserve(raw.size() + 128);
    static constexpr uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    png.insert(png.end(), kSignature, kSignature + 8);

    uint8_t ihdr[13];
    ihdr[0] = static_cast<uint8_t>((width >> 24) & 0xFFu);
    ihdr[1] = static_cast<uint8_t>((width >> 16) & 0xFFu);
    ihdr[2] = static_cast<uint8_t>((width >> 8) & 0xFFu);
    ihdr[3] = static_cast<uint8_t>(width & 0xFFu);
    ihdr[4] = static_cast<uint8_t>((height >> 24) & 0xFFu);
    ihdr[5] = static_cast<uint8_t>((height >> 16) & 0xFFu);
    ihdr[6] = static_cast<uint8_t>((height >> 8) & 0xFFu);
    ihdr[7] = static_cast<uint8_t>(height & 0xFFu);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // colour type: truecolour with alpha
    ihdr[10] = 0; // compression method: deflate
    ihdr[11] = 0; // filter method: adaptive
    ihdr[12] = 0; // interlace: none
    append_chunk(png, "IHDR", ihdr, sizeof(ihdr));

    std::vector<uint8_t> compressed;
    append_zlib_stored(compressed, raw.data(), raw.size());
    append_chunk(png, "IDAT", compressed.data(), compressed.size());
    append_chunk(png, "IEND", nullptr, 0);

    std::ofstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open '" + path + "' for writing";
        return false;
    }
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!file)
    {
        error = "write to '" + path + "' failed";
        return false;
    }
    return true;
}

} // namespace vkengine
