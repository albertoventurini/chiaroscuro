#pragma once

#include <algorithm>
#include <atomic>
#include <exception>

namespace raw_mono {

// Thrown by Progress::check() and update() after a cancel request.
struct OperationCancelled : std::exception {
    const char* what() const noexcept override { return "cancelled"; }
};

// Shared between a running operation and the thread that watches it.
struct ProgressState {
    std::atomic<float> fraction{0.0f};   // 0..1
    std::atomic<bool>  cancel{false};
};

// Handle that a slow function reports through; the default one does nothing.
// part() maps a sub-task's 0..1 onto a slice of the whole.
class Progress {
public:
    Progress() = default;
    explicit Progress(ProgressState* s) : s_(s) {}

    Progress part(float from, float to) const
    {
        Progress p(s_);
        p.lo_ = lo_ + from * (hi_ - lo_);
        p.hi_ = lo_ + to * (hi_ - lo_);
        return p;
    }

    // set() and cancelled() may be called from any thread.  The fraction
    // never goes back, so threads may report out of order.
    void set(float f) const
    {
        if (!s_) return;
        const float v = lo_ + std::clamp(f, 0.0f, 1.0f) * (hi_ - lo_);
        float old = s_->fraction.load(std::memory_order_relaxed);
        while (old < v && !s_->fraction.compare_exchange_weak(
                   old, v, std::memory_order_relaxed)) {}
    }
    bool cancelled() const
    {
        return s_ && s_->cancel.load(std::memory_order_relaxed);
    }

    // These throw, so never call them inside an OpenMP region.
    void check() const { if (cancelled()) throw OperationCancelled{}; }
    void update(float f) const { set(f); check(); }

private:
    ProgressState* s_ = nullptr;
    float lo_ = 0.0f, hi_ = 1.0f;
};

// Reports the rows of an OpenMP loop as they finish, in any order.  After a
// cancel request skip the rest of the rows, and call check() after the loop.
class RowProgress {
public:
    RowProgress(const Progress& p, int rows) : p_(p), rows_(rows) {}
    bool cancelled() const { return p_.cancelled(); }
    void row_done() { p_.set(static_cast<float>(++done_) / rows_); }

private:
    Progress p_;
    int rows_;
    std::atomic<int> done_{0};
};

} // namespace raw_mono
