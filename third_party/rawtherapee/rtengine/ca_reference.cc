// SPDX-License-Identifier: GPL-3.0-or-later
// Test-only wrapper (NOT RawTherapee code): compiles the unmodified upstream
// CA_correct_RT.cc and the gaussian blur it calls on their scalar path,
// which is what src/ca_correct.cpp ports, plus the few symbols they need.
#undef __SSE2__
#undef __SSE3__
#undef __SSSE3__
#undef __SSE4_1__
#undef __SSE4_2__
#undef __AVX__
#undef __AVX2__
#undef __FMA__

#include <cstring>
#include <iostream>

#include "CA_correct_RT.cc"
#include "gauss.cc"

#include <cstdlib>

namespace rtengine {
static const Settings kSettings{};
const Settings* settings = &kSettings;

// gaussianBlur's box-blur variant is never reached (useBoxBlur is false).
void boxblur(float**, float**, int, int, int, bool) { std::abort(); }
} // namespace rtengine
