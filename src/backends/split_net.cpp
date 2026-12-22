#include "backends/split_net.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <atomic>
#include <cstring>
#include <future>
#include <mutex>

#include "backends/cdsp_hmx_backbone.h"

#ifdef FHT_WITH_NCNN
#include <ncnn/net.h>
#endif

namespace fht {

bool Backbone::precision_of(const std::string& mode, Precision& p) {
    if (mode == "ncnn_int8") p = Precision::Int8;
    else if (mode == "ncnn_fp16") p = Precision::Fp16;
    else if (mode == "ncnn_fp32") p = Precision::Fp32;
    else if (mode == "cdsp_hmx") p = Precision::CdspHmx;
    else return false;
    return true;
}

struct Backbone::Impl {
    std::unique_ptr<CdspHmxBackbone> cdsp;
    std::string files;     // what load() got, to reload in ncnn if the NPU keeps failing
    int threads_req = 1;
    int cdsp_fails = 0;    // consecutive failed NPU runs
#ifdef FHT_WITH_NCNN
    ncnn::Net net;
    int threads = 1;
    int in = 0, out = 0;  // blob indices
    std::mutex black_m;
    ncnn::Mat black;      // features of an all-black crop of black_h x black_w, once worked out
    int black_h = 0, black_w = 0;
#endif
};

Backbone::Backbone() : impl_(std::make_unique<Impl>()) {}
Backbone::~Backbone() = default;

bool Backbone::load(const std::string& files, Precision precision, int threads, std::string& error) {
    if (precision == Precision::CdspHmx) {
        auto c = std::make_unique<CdspHmxBackbone>();
        std::string ce;
        if (c->load(files, ce)) {
            impl_->cdsp = std::move(c);
            impl_->files = files;
            impl_->threads_req = threads;
            impl_->cdsp_fails = 0;
            return true;
        }
#ifdef FHT_WITH_NCNN
        // NPU not usable (stock firmware after an update, no setup, DSP busy): carry on in ncnn, not in plain ONNX.
        std::fprintf(stderr, "fht-trackerd: cdsp_hmx unavailable (%s); using ncnn_fp16\n", ce.c_str());
        return load(files, Precision::Fp16, threads, error);
#else
        error = ce;
        return false;
#endif
    }
#ifdef FHT_WITH_NCNN
    impl_->cdsp.reset();
    ncnn::Option& o = impl_->net.opt;
    o.num_threads = 1;  // each crop on one thread; crops run side by side (run())
    o.lightmode = true;
    o.use_vulkan_compute = false;
    bool half = precision != Precision::Fp32;  // int8 too: what isn't int8 runs in fp16 (ncnn's default)
    o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = half;
    o.use_bf16_storage = false;
    o.use_int8_inference = precision == Precision::Int8;
    if (impl_->net.load_param((files + ".ncnn.param").c_str()) != 0 ||
        impl_->net.load_model((files + ".ncnn.bin").c_str()) != 0) {
        error = files + ".ncnn.param/.bin didn't load";
        return false;
    }
    const std::vector<int>& ins = impl_->net.input_indexes();
    const std::vector<int>& outs = impl_->net.output_indexes();
    if (ins.size() != 1 || outs.size() != 1) {
        error = files + ".ncnn.param: expected one input and one output";
        return false;
    }
    impl_->in = ins[0];
    impl_->out = outs[0];
    impl_->threads = std::max(1, threads);
    return true;
#else
    (void)files;
    (void)threads;
    error = "this build has no ncnn (frame_install.sh builds it: installer/build_ncnn.sh)";
    return false;
#endif
}

bool Backbone::run(const float* crops, int n, int h, int w, Tensor& features, std::string& error, const bool* active) {
    if (impl_->cdsp) {
        // Empty detector slots (active[k] false) are not run: only the active crops plus ONE empty one go to the NPU,
        // and that one's features stand in for every empty slot (what the ncnn path does with its black-crop cache).
        // After 3 failed runs in a row the NPU is dropped for good and the backbone reloads in ncnn (fp16 on the same
        // files), so tracking carries on.
        auto npu = [&]() -> bool {
            const size_t px = static_cast<size_t>(h) * w;
            std::vector<int> sel;
            int spare = -1;
            for (int k = 0; k < n; ++k) {
                if (!active || active[k]) sel.push_back(k);
                else if (spare < 0) spare = k;
            }
            if (spare < 0)
                return impl_->cdsp->run(crops, n, h, w, features, error);
            const int m = static_cast<int>(sel.size());
            std::vector<float> packed(static_cast<size_t>(m + 1) * px);
            for (int j = 0; j < m; ++j) std::memcpy(&packed[j * px], crops + sel[j] * px, sizeof(float) * px);
            std::memcpy(&packed[m * px], crops + spare * px, sizeof(float) * px);
            Tensor part;
            if (!impl_->cdsp->run(packed.data(), m + 1, h, w, part, error) || part.shape.size() != 4) return false;
            const size_t per = static_cast<size_t>(part.shape[1]) * part.shape[2] * part.shape[3];
            features.shape = {n, part.shape[1], part.shape[2], part.shape[3]};
            features.data.resize(static_cast<size_t>(n) * per);
            std::vector<bool> done(static_cast<size_t>(n), false);
            for (int j = 0; j < m; ++j) {
                std::memcpy(&features.data[sel[j] * per], &part.data[j * per], sizeof(float) * per);
                done[sel[j]] = true;
            }
            for (int k = 0; k < n; ++k)
                if (!done[k]) std::memcpy(&features.data[k * per], &part.data[m * per], sizeof(float) * per);
            return true;
        };
        const auto t0 = std::chrono::steady_clock::now();
        const bool npu_ok = npu();
        {
            // One status line every 10 s: NPU runs, mean ms per run, failures (the tracker log has no per-backbone line).
            static std::atomic<long> runs{0}, fails{0}, us{0};
            static std::atomic<long long> last_ms{0};
            ++(npu_ok ? runs : fails);
            us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            const long long now = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch()).count();
            long long prev = last_ms.load();
            if (now - prev >= 10000 && last_ms.compare_exchange_strong(prev, now) && prev != 0) {
                const long r = runs.exchange(0), f = fails.exchange(0), u = us.exchange(0);
                std::fprintf(stderr, "fht-trackerd: cdsp_hmx: %ld runs, %.2f ms mean, %ld failed (last 10 s)\n", r,
                             r + f > 0 ? u / 1000.0 / static_cast<double>(r + f) : 0.0, f);
            }
        }
        if (npu_ok) {
            impl_->cdsp_fails = 0;
            return true;
        }
        if (++impl_->cdsp_fails < 3) return false;
#ifdef FHT_WITH_NCNN
        std::fprintf(stderr, "fht-trackerd: cdsp_hmx failed 3 times in a row (%s); switching this backbone to ncnn_fp16\n",
                     error.c_str());
        impl_->cdsp.reset();
        std::string e2;
        if (!load(impl_->files, Precision::Fp16, impl_->threads_req, e2)) {
            error = "cdsp_hmx failed and the ncnn fallback did not load: " + e2;
            return false;
        }
        error.clear();
#else
        return false;
#endif
    }
#ifdef FHT_WITH_NCNN
    const size_t px = static_cast<size_t>(h) * w;
    std::vector<ncnn::Mat> out(static_cast<size_t>(n));
    auto infer = [&](const float* crop, ncnn::Mat& result) {
        // ncnn reads the crop in place (it only reads its input).
        ncnn::Mat in(w, h, 1, const_cast<float*>(crop));
        ncnn::Extractor ex = impl_->net.create_extractor();
        return ex.input(impl_->in, in) == 0 && ex.extract(impl_->out, result) == 0;
    };
    std::vector<int> todo;
    todo.reserve(n);
    ncnn::Mat black;
    for (int k = 0; k < n; ++k) {
        if (!active || active[k]) {
            todo.push_back(k);
            continue;
        }
        if (black.empty()) {
            std::lock_guard<std::mutex> lk(impl_->black_m);
            if (impl_->black.empty() || impl_->black_h != h || impl_->black_w != w) {
                if (!infer(crops + k * px, black)) {
                    error = "backbone failed on an empty detector slot";
                    return false;
                }
                impl_->black = black;
                impl_->black_h = h;
                impl_->black_w = w;
            }
            black = impl_->black;
        }
        out[k] = black;
    }
    // Run the active crops side by side, using this thread for the first group.
    const int m = static_cast<int>(todo.size());
    const int groups = std::max(1, std::min(impl_->threads, m));
    auto group = [&](int g) {
        bool ok = true;
        for (int j = g; j < m; j += groups) ok = infer(crops + todo[j] * px, out[todo[j]]) && ok;
        return ok;
    };
    std::vector<std::future<bool>> others;
    for (int g = 1; g < groups; ++g) others.push_back(std::async(std::launch::async, group, g));
    bool ok = group(0);
    for (auto& f : others) ok = f.get() && ok;
    if (!ok || out.empty() || out[0].dims != 3) {
        error = "backbone failed";
        return false;
    }
    const int c = out[0].c, oh = out[0].h, ow = out[0].w;
    features.shape = {n, c, oh, ow};
    features.data.resize(static_cast<size_t>(n) * c * oh * ow);
    float* dst = features.data.data();
    for (int k = 0; k < n; ++k)
        for (int q = 0; q < c; ++q) {
            std::memcpy(dst, static_cast<const float*>(out[k].channel(q)), sizeof(float) * oh * ow);
            dst += oh * ow;
        }
    return true;
#else
    (void)crops; (void)n; (void)h; (void)w; (void)features; (void)active;
    error = "no ncnn";
    return false;
#endif
}

bool SplitNet::load_split(std::shared_ptr<Backbone> backbone, const std::string& head_path, int threads,
                          std::string& error) {
    if (!session_.load(head_path, threads, error)) return false;
    backbone_ = std::move(backbone);
    return true;
}

bool SplitNet::run(const std::vector<Tensor*>& inputs, std::vector<Tensor*>& outputs, std::string& error,
                   const bool* active, Timing* timing) {
    using Clock = std::chrono::steady_clock;
    auto start = timing ? Clock::now() : Clock::time_point{};
    auto run_head = [&](const std::vector<Tensor*>& in) {
        bool ok = session_.run(in, outputs, error);
        if (timing) timing->head_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return ok;
    };
    if (!backbone_) return run_head(inputs);
    const Tensor* images = nullptr;
    for (const Tensor* t : inputs)
        if (t->name == "images") images = t;
    if (!images || images->shape.size() != 4) {
        error = "no images input";
        return false;
    }
    const int n = static_cast<int>(images->shape[0] * images->shape[1]);
    if (!backbone_->run(images->data.data(), n, static_cast<int>(images->shape[2]), static_cast<int>(images->shape[3]),
                        features_, error, active))
        return false;
    if (timing) {
        auto end = Clock::now();
        timing->backbone_ms = std::chrono::duration<double, std::milli>(end - start).count();
        start = end;
    }
    head_inputs_.reserve(inputs.size() + 1);
    head_inputs_.assign(inputs.begin(), inputs.end());
    head_inputs_.push_back(&features_);
    return run_head(head_inputs_);
}

}  // namespace fht
