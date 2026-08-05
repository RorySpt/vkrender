#pragma once

#include "core/vk_types.hpp"

#include <string>

namespace vkengine
{

class Context;

// A 2D texture with an optional mip chain and a linear sampling view.
class Texture
{
public:
    Texture() = default;
    ~Texture() = default;

    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    Texture(Texture&& other) noexcept { *this = std::move(other); }
    Texture& operator=(Texture&& other) noexcept
    {
        if (this != &other)
        {
            m_image = other.m_image;
            m_allocation = other.m_allocation;
            m_view = other.m_view;
            m_sampler = other.m_sampler;
            m_extent = other.m_extent;
            m_mips = other.m_mips;
            other.m_image = VK_NULL_HANDLE;
            other.m_allocation = VK_NULL_HANDLE;
            other.m_view = VK_NULL_HANDLE;
            other.m_sampler = VK_NULL_HANDLE;
            other.m_mips = 1;
        }
        return *this;
    }

    // Uploads RGBA8 pixels and (optionally) generates a full mip chain via blits.
    bool createFromPixels(Context& ctx, const uint8_t* pixels, VkExtent2D dims,
                          VkFormat format = VK_FORMAT_R8G8B8A8_UNORM, bool generateMips = true);
    // Loads an image file (PNG/JPG/...) via stb_image and generates mips.
    bool loadFromFile(Context& ctx, const std::string& path);
    void destroy(Context& ctx);

    VkImageView view() const { return m_view; }
    VkSampler sampler() const { return m_sampler; }
    uint32_t mips() const { return m_mips; }
    VkExtent2D extent() const { return m_extent; }

private:
    VkImage m_image = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkImageView m_view = VK_NULL_HANDLE;
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkExtent2D m_extent{};
    uint32_t m_mips = 1;
};

} // namespace vkengine
