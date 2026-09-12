#pragma once

// Reading a glTF's shape without a device.
//
// A scene has to know what a model file contains *before* anything loads it: a builder emits one
// mesh record per primitive, and a texture reference has to know how many textures the model it
// names supplies. Loading needs a device and a renderer; parsing the header does not, which is why
// the two are separate functions.
//
// The counts here are the ones the loader will produce, and they have to stay that way: a scene
// built against a count of three primitives and loaded into a model with two puts the third
// instance on whatever record happens to follow. tests/test_model_probe.cpp checks the two against
// each other on the shipped asset.

#include "scene/scene_builder.hpp"

#include <filesystem>
#include <string>

namespace vkengine
{

// Fills one SceneContentInfo::Model from a glTF file. Returns false and sets \`error\` when
// the file cannot be parsed or contains no triangles.
//
// \`path\` is what goes into the result's path field: the asset-directory-relative name the
// scene will use, not necessarily the absolute path being read.
bool probe_model(const std::filesystem::path& file, const std::string& path,
                 SceneContentInfo::Model& out, std::string& error);

} // namespace vkengine
