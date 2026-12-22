// SPDX-License-Identifier: GPL-3.0-or-later
//
// Test-only shim (NOT RawTherapee code).  Provides the minimal subset of
// RawTherapee's RawImageSource, array2D, Glib::ustring, settings and
// progress listener that the unmodified upstream rcd_demosaic.cc,
// border_interpolate.cc and CA_correct_RT.cc need to compile, so
// test/test_rcd_demosaic.cpp and test/test_ca_correct.cpp can run them
// side by side with Chiaroscuro's ports.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "rt_math.h"

#ifndef ALIGNED16
#define ALIGNED16
#endif

namespace Glib {
struct ustring {
    std::string s;
    ustring(const char* c = "") : s(c) {}
    template <typename... A>
    static ustring compose(const ustring& fmt, const A&...) { return fmt; }
};
} // namespace Glib

namespace rtengine {

template <typename T>
class array2D {
public:
    array2D() = default;
    array2D(int w, int h, unsigned = 0)
        : w_(w), h_(h), d_(static_cast<size_t>(w) * h), rows_(h)
    {
        for (int i = 0; i < h; ++i) rows_[i] = d_.data() + static_cast<size_t>(i) * w;
    }
    array2D(const array2D&) = delete;
    array2D& operator=(const array2D&) = delete;
    operator T**() { return rows_.data(); }
    T* operator[](int row) { return d_.data() + static_cast<size_t>(row) * w_; }
    const T* operator[](int row) const { return d_.data() + static_cast<size_t>(row) * w_; }
    T* data() { return d_.data(); }
    const T* data() const { return d_.data(); }
private:
    int w_ = 0, h_ = 0;
    std::vector<T> d_;
    std::vector<T*> rows_;
};

struct Settings {
    bool verbose = false;
};
extern const Settings* settings;

class ProgressListener {
public:
    virtual ~ProgressListener() = default;
    virtual void setProgressStr(const Glib::ustring&) = 0;
    virtual void setProgress(double) = 0;
};

class RawImageSource {
public:
    RawImageSource(int w, int h, const unsigned cfa[2][2])
        : W(w), H(h), rawData(w, h), red(w, h), green(w, h), blue(w, h)
    {
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c)
                cfa_[r][c] = cfa[r][c];
    }

    unsigned FC(int row, int col) const { return cfa_[row & 1][col & 1]; }

    // Upstream API under test.
    void rcd_demosaic(size_t chunkSize = 1, bool measure = false);
    void border_interpolate(int winw, int winh, int lborders,
                            const array2D<float>& rawData,
                            array2D<float>& red, array2D<float>& green,
                            array2D<float>& blue);

    float* CA_correct_RT(bool autoCA, size_t autoIterations, double cared,
                         double cablue, bool avoidColourshift, int border_crop,
                         array2D<float>& rawData, double* fitParamsTransfer,
                         bool fitParamsIn, bool fitParamsOut, float* buffer,
                         bool freeBuffer, size_t chunkSize = 2,
                         bool measure = false);

    // Only reached for 4-colour CFAs, which the test never uses.
    void igv_interpolate(int, int) { std::abort(); }

    int W, H;
    array2D<float> rawData, red, green, blue;
    ProgressListener* plistener = nullptr;

private:
    unsigned cfa_[2][2];
};

} // namespace rtengine
