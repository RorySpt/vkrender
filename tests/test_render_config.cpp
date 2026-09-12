// CPU tests for the decisions that do not need a device: which render path a request resolves
// to, when a request is rejected, and how a material's alpha mode is decided.
//
// These are the cases a GPU test cannot reach cheaply. "Auto falls back when the device cannot
// build a G-Buffer" is a branch that only runs on hardware that cannot, and "a deferred request
// with MSAA is refused" is a message rather than an image -- so the rules live in a header that
// links neither Vulkan nor a window, and are tested here.

#include "core/renderer_config.hpp"
#include "scene/scene_data.hpp"

#include <cstdio>
#include <string>

using namespace vkengine;

namespace
{

int failures = 0;

void expect(bool condition, const char* what)
{
    if (!condition)
    {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

void expect_path(RenderPathChoice choice, RenderPath path, uint32_t samples, const char* what)
{
    if (choice.path != path || choice.samples != samples)
    {
        std::printf("FAIL: %s (got %s at %ux, wanted %s at %ux)\n", what, render_path_name(choice.path), choice.samples,
                    render_path_name(path), samples);
        ++failures;
    }
}

void test_auto_chooses_by_sample_count()
{
    // No sample count asked for -> the deferred path, which is what "modern default" means
    // here: one shading evaluation per pixel and edges left to the temporal pass.
    expect_path(choose_render_path(RenderPath::Auto, 0, 8), RenderPath::Deferred, 1, "auto with no sample count");
    expect_path(choose_render_path(RenderPath::Auto, 1, 8), RenderPath::Deferred, 1, "auto with 1x");
    // An explicit multisample request is a forward request: a G-Buffer is recorded once per
    // pixel by construction.
    expect_path(choose_render_path(RenderPath::Auto, 4, 8), RenderPath::Forward, 4, "auto with 4x");
}

void test_forward_clamps_to_the_device()
{
    expect_path(choose_render_path(RenderPath::Forward, 0, 8), RenderPath::Forward, 4,
                "forward default on an 8x device");
    expect_path(choose_render_path(RenderPath::Forward, 0, 2), RenderPath::Forward, 2,
                "forward default on a 2x device");
    expect_path(choose_render_path(RenderPath::Forward, 0, 1), RenderPath::Forward, 1, "forward default with no MSAA");
    // The report is what makes the reduction visible instead of silent.
    expect(!choose_render_path(RenderPath::Forward, 8, 4).note.empty(), "a clamped request is reported");
    expect(choose_render_path(RenderPath::Forward, 4, 8).note.empty(), "a granted request is not reported");
}

void test_deferred_ignores_the_sample_count_but_says_so()
{
    const RenderPathChoice choice = choose_render_path(RenderPath::Deferred, 4, 8);
    expect_path(choice, RenderPath::Deferred, 1, "explicit deferred with 4x");
    expect(!choice.note.empty(), "deferred reports the ignored sample count");
}

void test_validation_rejects_contradictions()
{
    RendererConfig config;
    expect(config.validate() == nullptr, "the default configuration is valid");

    // A multisampled deferred request is two different images in one sentence.
    config.render_path = RenderPath::Deferred;
    config.samples = 4;
    expect(config.validate() != nullptr, "deferred with MSAA is rejected");
    config.samples = 1;
    expect(config.validate() == nullptr, "deferred with one sample is valid");

    RendererConfig bad;
    bad.samples = 3;
    expect(bad.validate() != nullptr, "a non-power-of-two sample count is rejected");
    RendererConfig zero;
    zero.samples = 0;
    expect(zero.validate() == nullptr, "zero means the path chooses, and is accepted");
}

void test_alpha_mode_resolution()
{
    MaterialDesc opaque;
    expect(effective_alpha_mode(opaque) == AlphaMode::Opaque, "a default material is opaque");

    // The legacy flag still means what it always meant.
    MaterialDesc legacy;
    legacy.has_alpha = true;
    expect(effective_alpha_mode(legacy) == AlphaMode::Blend, "has_alpha means blend");

    // A translucent colour with no flag at all blended before alpha_mode existed, because
    // the draw-list split was on base_color.a. Treating it as opaque now would change the
    // image of every scene already written that way.
    MaterialDesc translucent;
    translucent.base_color.a = 0.5f;
    expect(effective_alpha_mode(translucent) == AlphaMode::Blend, "a translucent colour means blend");

    // A named mode wins.
    MaterialDesc masked;
    masked.alpha_mode = AlphaMode::Mask;
    masked.alpha_cutoff = 0.25f;
    expect(effective_alpha_mode(masked) == AlphaMode::Mask, "a named mask mode wins");
    expect(masked.has_alpha == false, "mask is not blend");

    MaterialDesc named_blend;
    named_blend.alpha_mode = AlphaMode::Blend;
    named_blend.base_color.a = 1.0f;
    expect(effective_alpha_mode(named_blend) == AlphaMode::Blend, "an opaque colour can still blend");

    // And the parse helpers agree with the names.
    AlphaMode parsed = AlphaMode::Opaque;
    expect(parse_alpha_mode("mask", parsed) && parsed == AlphaMode::Mask, "parse mask");
    expect(!parse_alpha_mode("translucent", parsed), "an unknown mode is refused");
}

void test_debug_view_names_round_trip()
{
    for (uint32_t i = 0; i < static_cast<uint32_t>(DebugView::Count); ++i)
    {
        const DebugView view = static_cast<DebugView>(i);
        DebugView parsed = DebugView::Count;
        expect(parse_debug_view(debug_view_name(view), parsed), "a debug view name parses");
        expect(parsed == view, "a debug view name round trips");
    }
    expect(debug_view_needs_gbuffer(DebugView::Normal), "the normal view reads the G-Buffer");
    expect(!debug_view_needs_gbuffer(DebugView::Depth), "the depth view does not");
    expect(!debug_view_needs_gbuffer(DebugView::Final), "the shaded image does not");
}

void test_render_path_names()
{
    RenderPath parsed = RenderPath::Deferred;
    expect(parse_render_path("auto", parsed) && parsed == RenderPath::Auto, "parse auto");
    expect(parse_render_path("forward", parsed) && parsed == RenderPath::Forward, "parse forward");
    expect(parse_render_path("deferred", parsed) && parsed == RenderPath::Deferred, "parse deferred");
    expect(!parse_render_path("hybrid", parsed), "an unknown path is refused");
    expect(std::string(render_path_name(RenderPath::Deferred)) == "deferred", "the name round trips");
}

} // namespace

int main()
{
    test_auto_chooses_by_sample_count();
    test_forward_clamps_to_the_device();
    test_deferred_ignores_the_sample_count_but_says_so();
    test_validation_rejects_contradictions();
    test_alpha_mode_resolution();
    test_debug_view_names_round_trip();
    test_render_path_names();

    if (failures != 0)
    {
        std::printf("%d render-configuration check(s) failed\n", failures);
        return 1;
    }
    std::printf("render configuration checks passed\n");
    return 0;
}
