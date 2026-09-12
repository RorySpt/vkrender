// The one translation unit that instantiates cgltf.
//
// cgltf is a header-only library behind CGLTF_IMPLEMENTATION, and two places need it now: the
// loader, which has a device, and the prober, which deliberately does not -- a scene has to be
// built before anything is loaded, and the tests that check the two agree link the prober without
// the renderer. Keeping the definition in its own file is what makes that possible; leaving it in
// model.cpp put the symbols behind Vulkan and the device-free test could not link.
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
