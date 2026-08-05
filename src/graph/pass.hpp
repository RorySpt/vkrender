#pragma once

#include "core/frame_state.hpp"
#include "graph/render_graph.hpp"

namespace vkengine
{

class Context;

// A render pass: owns its pipeline(s) and per-pass resources/descriptors, and
// registers into the frame graph. create/destroy are called at init (and on
// shader hot-reload); declare/record run per frame inside the graph.
class Pass
{
public:
    virtual ~Pass() = default;

    virtual void create(Context& ctx, RenderState& state) = 0;
    virtual void destroy(Context& ctx) = 0;
    virtual void declare(ResourceBuilder& b, RenderState& state) = 0;
    virtual void record(RecordContext& ctx, RenderState& state) = 0;
    virtual const char* name() const = 0;
};

} // namespace vkengine
