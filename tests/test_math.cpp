// Unit tests for the pure-math helpers (no GPU/Vulkan required). Run via CTest.
#include "backend/vec_math.hpp"

#include <glm/glm.hpp>

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace vkengine;

static int failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                \
        }                                                                                                              \
    } while (0)

static void test_octahedral_roundtrip()
{
    const glm::vec3 dirs[] = {
        glm::vec3(0, 0, 1),          glm::vec3(1, 0, 0),     glm::vec3(0, 1, 0), glm::vec3(0, 0, -1),
        glm::normalize(glm::vec3(1, 1, 1)),                   glm::normalize(glm::vec3(-1, 2, -3)),
        glm::normalize(glm::vec3(0.2f, -0.7f, 0.6f)),
    };
    for (const glm::vec3& n : dirs)
    {
        glm::vec3 dec = decode_octahedral(encode_octahedral(n));
        CHECK(glm::length(n - dec) < 1e-3f);
    }
}

static void test_half_float_roundtrip()
{
    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, 123.0f, -42.5f, 3.14159f};
    for (float v : vals)
    {
        float back = unpack_half(pack_half(v));
        CHECK(std::abs(back - v) <= 0.001f * std::abs(v) + 0.0005f);
    }
}

static void test_octahedral_uv_range()
{
    // The octahedral encode should stay within [-1,1].
    for (int i = 0; i < 100; ++i)
    {
        glm::vec3 n = glm::normalize(glm::vec3(1.0f - 2.0f * (i % 5) / 4.0f, 0.5f - (i % 7) / 7.0f, 1.0f - (i % 3)));
        glm::vec2 o = encode_octahedral(n);
        CHECK(std::abs(o.x) <= 1.0f + 1e-4f && std::abs(o.y) <= 1.0f + 1e-4f);
    }
}

int main()
{
    test_octahedral_roundtrip();
    test_half_float_roundtrip();
    test_octahedral_uv_range();

    if (failures == 0)
    {
        std::printf("All math tests passed\n");
        return 0;
    }
    std::printf("%d test check(s) failed\n", failures);
    return 1;
}
