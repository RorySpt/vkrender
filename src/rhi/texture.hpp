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
            image_ = other.image_;
            allocation_ = other.allocation_;
            view_ = other.view_;
            sampler_ = other.sampler_;
            extent_ = other.extent_;
            mips_ = other.mips_;
            other.image_ = VK_NULL_HANDLE;
            other.allocation_ = VK_NULL_HANDLE;
            other.view_ = VK_NULL_HANDLE;
            other.sampler_ = VK_NULL_HANDLE;
            other.mips_ = 1;
        }
        return *this;
    }

    // Uploads RGBA8 pixels and (optionally) generates a full mip chain via blits.
    bool create_from_pixels(Context& ctx, const uint8_t* pixels, VkExtent2D dims,
                            VkFormat format = VK_FORMAT_R8G8B8A8_UNORM, bool generateMips = true);
    // Loads an image file (PNG/JPG/...) via stb_image and generates mips.
    bool load_from_file(Context& ctx, const std::string& path);
    void destroy(Context& ctx);

    VkImageView view() const { return view_; }
    VkSampler sampler() const { return sampler_; }
    uint32_t mips() const { return mips_; }
    VkExtent2D extent() const { return extent_; }

private:
    VkImage image_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = VK_NULL_HANDLE;
    VkImageView view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkExtent2D extent_{};
    uint32_t mips_ = 1;
};

} // namespace vkengine
