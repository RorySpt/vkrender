#include "graph/subresource.hpp"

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

int main()
{
    ImageSubresourceRange normalized;
    CHECK(normalize_subresource_range({}, 5, 6, normalized));
    CHECK(normalized.base_mip == 0 && normalized.mip_count == 5);
    CHECK(normalized.base_layer == 0 && normalized.layer_count == 6);

    CHECK(normalize_subresource_range({2, kRemainingSubresources, 3, kRemainingSubresources}, 5, 6, normalized));
    CHECK(normalized.base_mip == 2 && normalized.mip_count == 3);
    CHECK(normalized.base_layer == 3 && normalized.layer_count == 3);

    CHECK(!normalize_subresource_range({5, 1, 0, 1}, 5, 6, normalized));
    CHECK(!normalize_subresource_range({0, 0, 0, 1}, 5, 6, normalized));
    CHECK(!normalize_subresource_range({4, 2, 0, 1}, 5, 6, normalized));
    CHECK(!normalize_subresource_range({0, 1, 6, 1}, 5, 6, normalized));

    if (failures == 0)
    {
        std::printf("All subresource tests passed\n");
        return 0;
    }
    std::printf("%d test check(s) failed\n", failures);
    return 1;
}
