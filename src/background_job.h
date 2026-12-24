#pragma once

// Slow work that must not block the window: the slow edit steps and export.
//
// If the window's thread is busy for a few seconds it cannot answer the
// desktop, which then offers to kill the app.  So the work runs on a thread
// of its own, on data the window does not touch meanwhile, and the window
// polls finished().  The caller runs one job at a time: the GPU denoisers
// keep one shared state each, and two denoises at once would only compete.

#include "mask.h"
#include "pipeline_runner.h"
#include "raw_mono/progress.h"
#include "upstream.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <string>

class BackgroundJob {
public:
    BackgroundJob() = default;
    BackgroundJob(const BackgroundJob&) = delete;
    BackgroundJob& operator=(const BackgroundJob&) = delete;
    ~BackgroundJob() { cancel(); wait(); }

    // Run work(hooks) on a new thread.  hooks.step and hooks.progress are
    // replaced by this job's own.
    void start(WorkStep first, UpstreamHooks hooks,
               std::function<void(const UpstreamHooks&)> work);

    void cancel() { progress_.cancel = true; }
    void wait() { if (done_.valid()) done_.wait(); }
    bool finished() const
    {
        return done_.valid()
            && done_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }

    WorkStep step() const { return step_; }
    float fraction() const { return progress_.fraction; }   // of the step; < 0: not known
    std::chrono::duration<double> age() const
    {
        return std::chrono::steady_clock::now() - started_;
    }

    // Valid once finished
    bool succeeded() const { return !cancelled_ && error_.empty(); }
    const std::string& error() const { return error_; }

private:
    raw_mono::ProgressState progress_;
    std::atomic<WorkStep> step_{WorkStep::adaptive_denoise};
    std::chrono::steady_clock::time_point started_;
    bool cancelled_ = false;
    std::string error_;
    std::future<void> done_;
};

// Name of a step, for the progress bar.
const char* work_step_label(WorkStep s);

// The slow steps of an edit.  start_edit_job() moves the upstream state and
// the RGB buffers into the job; the caller keeps the scene (and the hue
// field, if keep_hue_field), so it can go on drawing and changing tones.
// finish_edit_job() moves everything back.
struct EditJob {
    raw_mono::UserParams user;    // the settings it runs with
    bool interacting = false;     // as for update_upstream()
    bool redo_lens = false;       // rebuild the source for user.lens_correction
    bool measure_noise = false;   // fill `noise` from the new scene

    UpstreamResult result;
    bool lens_done = false;
    raw_mono::DetailNoise noise;

    ProcessedImage image;
    UpstreamState upstream;
    BackgroundJob job;            // last, so that it stops before the data goes
};
struct EditJobOptions {
    bool interacting = false;
    bool redo_lens = false;
    bool measure_noise = false;
    bool keep_hue_field = false;
};
std::unique_ptr<EditJob> start_edit_job(ProcessedImage& pi, UpstreamState& st,
                                        const raw_mono::UserParams& u,
                                        const EditJobOptions& o,
                                        const UpstreamHooks& hooks);
// Waits for the job.  st.scene is the new scene only if this returns true.
bool finish_edit_job(EditJob& j, ProcessedImage& pi, UpstreamState& st);

// A JPEG export with the settings of the moment it was asked for.
struct ExportRequest {
    raw_mono::DisplayParams display_params;
    raw_mono::MaskList masks;
    std::string out_path, src_path;
    int quality = 92;
    float scale = 1.0f;
};
struct ExportJob {
    ExportRequest request;
    ProcessedImage image;         // a copy: editing goes on meanwhile
    BackgroundJob job;
};
// source_lens_correction: whether pi's source has lens correction applied.
std::unique_ptr<ExportJob> start_export_job(ProcessedImage& pi,
                                            ExportRequest request,
                                            bool source_lens_correction);
