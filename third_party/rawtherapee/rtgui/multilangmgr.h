// SPDX-License-Identifier: GPL-3.0-or-later
// Test-only shim (NOT RawTherapee code): identity translation lookup.
#pragma once
#include "../rtengine/rawimagesource.h"
inline Glib::ustring M(const char* key) { return Glib::ustring(key); }
