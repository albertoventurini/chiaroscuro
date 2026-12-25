#include "background_job.h"

#include "raw_mono/lens_correction.h"
#include "raw_mono/pixel_sharpen.h"

#include <algorithm>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void swap_rgb_buffers(ProcessedImage& a, ProcessedImage& b)
{
    std::swap(a.rgb, b.rgb);
    std::swap(a.base_rgb, b.base_rgb);
    std::swap(a.pre_dehaze_rgb, b.pre_dehaze_rgb);
    std::swap(a.raw_demosaic_rgb, b.raw_demosaic_rgb);
    std::swap(a.filter_neutral, b.filter_neutral);
}

// Everything but the pixels, which are hundreds of megabytes.
ProcessedImage copy_without_pixels(ProcessedImage& pi)
{
    ProcessedImage pixels;
    swap_rgb_buffers(pi, pixels);
    std::swap(pi.mono, pixels.mono);
    ProcessedImage c = pi;
    swap_rgb_buffers(pi, pixels);
    std::swap(pi.mono, pixels.mono);
    if (!c.preset_name_storage.empty())
        c.opts.preset_name = c.preset_name_storage.c_str();
    return c;
}

raw_mono::DemosaicRgbImage lens_source(const ProcessedImage& pi, bool correct,
                                       const raw_mono::Progress& progress)
{
    raw_mono::DemosaicRgbImage rgb = pi.raw_demosaic_rgb;
    if (correct)   // does nothing without a profile
        raw_mono::apply_lens_correction(
            rgb, pi.metadata.make, pi.metadata.model,
            pi.metadata.lens_make, pi.metadata.lens_model,
            pi.metadata.focal_length, pi.metadata.aperture,
            /*tca_only=*/false, progress);
    return rgb;
}

} // namespace

void BackgroundJob::start(WorkStep first, UpstreamHooks hooks,
                          std::function<void(const UpstreamHooks&)> work)
{
    step_ = first;
    started_ = std::chrono::steady_clock::now();
    hooks.progress = raw_mono::Progress(&progress_);
    hooks.step = [this](WorkStep s) {
        progress_.fraction = 0.0f;
        step_ = s;
    };
    done_ = std::async(std::launch::async,
                       [this, hooks = std::move(hooks), work = std::move(work)] {
#ifdef _OPENMP
        // Leave one core to the window.
        omp_set_num_threads(std::max(1, omp_get_max_threads() - 1));
#endif
        try {
            work(hooks);
        } catch (const raw_mono::OperationCancelled&) {
            cancelled_ = true;
        } catch (const std::exception& e) {
            error_ = e.what();
            if (error_.empty()) error_ = "unknown error";
        }
    });
}

const char* work_step_label(WorkStep s)
{
    switch (s) {
    case WorkStep::lens_correction:  return "Lens correction";
    case WorkStep::adaptive_denoise: return "Adaptive denoise";
    case WorkStep::denoise:          return "Denoise";
    case WorkStep::shake:            return "Shake removal";
    case WorkStep::dehaze:           return "Dehaze";
    case WorkStep::colour_filter:    return "Color filter";
    case WorkStep::hue_mixer:        return "Hue mixer";
    case WorkStep::capture_sharpen:  return "Capture sharpen";
    case WorkStep::pixel_sharpen:    return "Pixel sharpen";
    case WorkStep::measure_noise:    return "Measuring noise";
    case WorkStep::geometry:         return "Geometry";
    case WorkStep::effects:          return "Tones and effects";
    case WorkStep::write_file:       return "Writing file";
    }
    return "Processing";
}

std::unique_ptr<EditJob> start_edit_job(ProcessedImage& pi, UpstreamState& st,
                                        const raw_mono::UserParams& u,
                                        const EditJobOptions& o,
                                        const UpstreamHooks& hooks)
{
    auto j = std::make_unique<EditJob>();
    j->user = u;
    j->interacting = o.interacting;
    j->redo_lens = o.redo_lens;
    j->measure_noise = o.measure_noise;
    j->image = copy_without_pixels(pi);
    swap_rgb_buffers(pi, j->image);

    raw_mono::MonoImage scene = std::move(st.scene);
    j->upstream = std::move(st);
    st = UpstreamState{};
    st.scene = std::move(scene);
    if (o.keep_hue_field) {
        st.hue_field = j->upstream.hue_field;
        st.field_gen = j->upstream.field_gen;
    }

    EditJob* p = j.get();
    j->job.start(o.redo_lens ? WorkStep::lens_correction : WorkStep::adaptive_denoise,
                 hooks, [p](const UpstreamHooks& h) {
        if (p->redo_lens) {
            p->image.pre_dehaze_rgb = lens_source(p->image, p->user.lens_correction,
                                                  h.progress);
            p->upstream.invalidate();
            p->image.shake_measured = false;
            p->lens_done = true;
        }
        p->result = update_upstream(p->upstream, p->image, p->user,
                                    p->interacting, h);
        // The scene is finished: this must not throw a cancellation, or the
        // window would go on showing the old one.
        if (p->measure_noise && p->result.scene_changed) {
            h.step(WorkStep::measure_noise);
            p->noise = raw_mono::estimate_detail_noise(p->upstream.scene, h.progress);
        }
    });
    return j;
}

bool finish_edit_job(EditJob& j, ProcessedImage& pi, UpstreamState& st)
{
    j.job.wait();
    swap_rgb_buffers(pi, j.image);
    pi.shake_path = j.image.shake_path;
    pi.shake_measured = j.image.shake_measured;
    raw_mono::MonoImage shown = std::move(st.scene);
    st = std::move(j.upstream);
    const bool new_scene = j.job.succeeded() && j.result.scene_changed;
    if (!new_scene)
        st.scene = std::move(shown);
    return new_scene;
}

std::unique_ptr<ExportJob> start_export_job(ProcessedImage& pi,
                                            ExportRequest request,
                                            bool source_lens_correction)
{
    auto j = std::make_unique<ExportJob>();
    j->request = std::move(request);
    j->image = copy_without_pixels(pi);
    j->image.display_params = j->request.display_params;
    // The masks were last drawn at preview size.
    for (auto& m : j->request.masks.masks)
        m.alpha_dirty = true;

    // The setting may have changed since pi's source was built.
    const bool redo_lens = pi.has_rgb && !pi.raw_demosaic_rgb.data.empty()
        && j->request.display_params.user.lens_correction != source_lens_correction;
    if (redo_lens)
        j->image.raw_demosaic_rgb = pi.raw_demosaic_rgb;
    else if (pi.has_rgb && !pi.pre_dehaze_rgb.data.empty())
        j->image.pre_dehaze_rgb = pi.pre_dehaze_rgb;
    else
        j->image.filter_neutral = pi.filter_neutral;

    ExportJob* p = j.get();
    j->job.start(redo_lens ? WorkStep::lens_correction : WorkStep::adaptive_denoise,
                 {}, [p, redo_lens](const UpstreamHooks& h) {
        ProcessedImage& im = p->image;
        const ExportRequest& r = p->request;
        if (redo_lens) {
            im.pre_dehaze_rgb = lens_source(im, r.display_params.user.lens_correction,
                                            h.progress);
            im.raw_demosaic_rgb = {};
            im.shake_measured = false;
        }
        export_image(im, p->request.masks, r.out_path.c_str(), r.src_path.c_str(),
                     /*jpeg=*/true, r.quality, r.scale,
                     im.opts.clip, im.opts.output_bits, &h);
    });
    return j;
}
