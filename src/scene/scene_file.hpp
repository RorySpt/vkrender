#pragma once

// The scene file format: a JSON encoding of SceneData.
//
// Two properties matter more than the encoding itself:
//
//  * Every diagnostic names the field it is about, by its path in the document
//    ("instances[3].mesh"). A format whose errors say "parse failed" makes the
//    author bisect their own file by hand.
//  * Loading and saving are exact inverses. `--dump-scene` exists so that the
//    curated gallery can be edited instead of recompiled, which only works if
//    dumping and loading preserve every field -- the test checks field by field
//    rather than trusting it.
//
// The reader is strict about values (an out-of-range index, a non-normalized
// quaternion, an unknown enum name are all errors) and lenient about *extra* keys
// (a warning), because a scene file that has grown a key the engine does not know
// is more likely to be ahead of the engine than mistyped.

#include "scene/scene_data.hpp"

#include <string>
#include <vector>

namespace vkengine
{

struct SceneDiagnostic
{
    // Where in the document, as a JSON path: "instances[12].material".
    std::string path;
    std::string message;

    std::string format() const { return path.empty() ? message : path + ": " + message; }
};

struct SceneLoadResult
{
    SceneData scene;
    // Errors: the scene is not usable as returned. Warnings: it is usable, but
    // something was ignored or defaulted.
    std::vector<SceneDiagnostic> errors;
    std::vector<SceneDiagnostic> warnings;

    bool ok() const { return errors.empty(); }
};

// Loads a scene file. Never throws on malformed input: a JSON syntax error becomes a
// single diagnostic that names the byte offset the parser stopped at.
SceneLoadResult load_scene_file(const std::string& path);

// Writes the scene as JSON. Returns false and fills `error` when the file cannot be
// written.
bool save_scene_file(const std::string& path, const SceneData& scene, std::string& error);

// The same encoding, in memory. Used by the round-trip test and by anything that
// wants to show a scene without touching the filesystem.
std::string scene_to_json(const SceneData& scene);
SceneLoadResult scene_from_json(const std::string& text);

} // namespace vkengine
