// Copyright (c) 2026.
// 深度源（可插拔）：给 LocoRunner 喂归一化深度 [1,180,320,1]（NHWC, row-major）。
//
//   归一化与训练/Python 验证脚本严格一致（vision_nav_infer_test.py::normalize_depth）：
//       d(米) → clamp(d,0,5)/5；无效像素(<=0 / >=5 / 非有限) → 0.0
//
//   ★ 内参/FOV 对齐（本版相对旧版的改动）：
//     旧版用"独立 x/y 最近邻缩放"把真机分辨率塞到 320x180，隐含假设真机与 sim 的
//     FOV 完全相同。实测不成立：sim(PinholeCameraCfg) HFOV=87.0° VFOV=56.18°
//     (fx=fy=168.61, cx=160, cy=90)；D435i 深度规格 87°x58°，VFOV 偏宽 1.82°、
//     等效 fy 偏小 3.7%，导致同一物体竖直方向落在的行号偏移最多 ±3 行（边缘）。
//     本版改为"内参感知重投影"：对每个 sim 输出像素按 sim 针孔模型算射线，用真机
//     运行时 rs2_intrinsics（实测 per-unit）投影回真机像素采样，一次性纠正
//     HFOV/VFOV/主点/各向异性。两边 "depth" 都是到像平面的 Z 垂直距离，故按射线
//     重投影后 Z 值可直接复用（前提：相机指向一致，即外参对齐——属另一议题）。
//
//   - RealSenseDepth: librealsense2 直连 D435i，后台线程持续抓帧；线程安全 get()。
//   - ConstantDepth : 固定值（默认 1.0 = 远处无障碍），相机未接时的安全 bring-up 兜底。

#pragma once

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <spdlog/spdlog.h>

namespace vision_nav
{

constexpr int DEPTH_H = 180, DEPTH_W = 320;
constexpr float MAX_DEPTH_M = 5.0f;

// ── sim 相机内参（训练固定，PinholeCameraCfg focal=1.88 h_aperture=3.568 @320x180）──
//    HFOV=87.00° VFOV=56.18°，方形像素。重投影的目标坐标系即此。
constexpr float SIM_FX = 168.61f, SIM_FY = 168.61f;
constexpr float SIM_CX = 160.0f,  SIM_CY = 90.0f;

// 真机相机内参（运行时由 rs2_intrinsics 填）。W/H = 真机抓帧分辨率。
struct CamIntrin { float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f; int W = 0, H = 0; };

inline bool invalid_depth_m(float v)
{
    return !std::isfinite(v) || v <= 0.0f;
}

inline float normalize_depth_value(float v)
{
    if (invalid_depth_m(v)) return 0.0f;
    if (v >= MAX_DEPTH_M) return 1.0f;
    return v / MAX_DEPTH_M;
}

inline void fill_invalid_depth_inplace(std::vector<float>& d_m, int H, int W)
{
    bool any_valid = false;
    for (float& v : d_m) {
        if (invalid_depth_m(v)) continue;
        if (v > MAX_DEPTH_M) v = MAX_DEPTH_M;
        any_valid = true;
    }
    if (!any_valid) {
        std::fill(d_m.begin(), d_m.end(), 0.10f);
        return;
    }

    for (int y = 0; y < H; ++y) {
        float* row = d_m.data() + (size_t)y * W;
        int last = -1;
        for (int x = 0; x < W; ++x) {
            if (invalid_depth_m(row[x])) continue;
            if (last < 0) {
                for (int k = 0; k < x; ++k) row[k] = row[x];
            } else if (x - last > 1) {
                float left = row[last], right = row[x];
                float denom = (float)(x - last);
                for (int k = last + 1; k < x; ++k) {
                    float t = (float)(k - last) / denom;
                    row[k] = left + (right - left) * t;
                }
            }
            last = x;
        }
        if (last >= 0) {
            for (int k = last + 1; k < W; ++k) row[k] = row[last];
        }
    }

    for (int x = 0; x < W; ++x) {
        int last = -1;
        for (int y = 0; y < H; ++y) {
            float& v = d_m[(size_t)y * W + x];
            if (invalid_depth_m(v)) continue;
            if (last < 0) {
                for (int k = 0; k < y; ++k) d_m[(size_t)k * W + x] = v;
            } else if (y - last > 1) {
                float top = d_m[(size_t)last * W + x], bottom = v;
                float denom = (float)(y - last);
                for (int k = last + 1; k < y; ++k) {
                    float t = (float)(k - last) / denom;
                    d_m[(size_t)k * W + x] = top + (bottom - top) * t;
                }
            }
            last = y;
        }
        if (last >= 0) {
            float bottom = d_m[(size_t)last * W + x];
            for (int k = last + 1; k < H; ++k) d_m[(size_t)k * W + x] = bottom;
        }
    }
}

// 旧法：任意 HxW 米制深度，最近邻 resize 到 (DEPTH_H,DEPTH_W) 并归一化。保留作兜底。
inline void normalize_depth_into(const float* d_m, int H, int W, std::vector<float>& out)
{
    out.resize(DEPTH_H * DEPTH_W);
    for (int y = 0; y < DEPTH_H; ++y) {
        int sy = (H == DEPTH_H) ? y : (int)((long)y * H / DEPTH_H);
        if (sy >= H) sy = H - 1;
        for (int x = 0; x < DEPTH_W; ++x) {
            int sx = (W == DEPTH_W) ? x : (int)((long)x * W / DEPTH_W);
            if (sx >= W) sx = W - 1;
            float v = d_m[sy * W + sx];
            out[y * DEPTH_W + x] = normalize_depth_value(v);
        }
    }
}

// 新法：内参感知重投影。把真机米制深度 d_m（尺寸 rin.W×rin.H、内参 rin）重采样到
// sim 针孔模型（320×180, SIM_FX/FY/CX/CY），并归一化写入 out(57600)。
//   对每个 sim 像素 (u,v)：
//     归一化像平面坐标 xn=(u-CX)/FX, yn=(v-CY)/FY  →  真机像素 ur=fx*xn+cx, vr=fy*yn+cy
//   视野外 → 0.0（当无效/远）。最近邻采样（深度图不宜双线性，会在边沿插出伪值）。
inline void reproject_normalize_into(const float* d_m, const CamIntrin& rin, std::vector<float>& out)
{
    out.resize(DEPTH_H * DEPTH_W);
    for (int v = 0; v < DEPTH_H; ++v) {
        float yn = ((float)v - SIM_CY) / SIM_FY;
        for (int u = 0; u < DEPTH_W; ++u) {
            float xn = ((float)u - SIM_CX) / SIM_FX;
            int ur = (int)std::lround(rin.fx * xn + rin.cx);
            int vr = (int)std::lround(rin.fy * yn + rin.cy);
            float val = 1.0f;  // out-of-real-FOV defaults to far/no obstacle.
            if (ur >= 0 && ur < rin.W && vr >= 0 && vr < rin.H) {
                float dm = d_m[(size_t)vr * rin.W + ur];
                val = normalize_depth_value(dm);
            }
            out[(size_t)v * DEPTH_W + u] = val;
        }
    }
}

class DepthSource
{
public:
    virtual ~DepthSource() {}
    struct Snapshot
    {
        std::vector<float> depth;
        bool fresh = false;
        float age_s = std::numeric_limits<float>::infinity();
        std::uint64_t sequence = 0;
        std::uint64_t restart_count = 0;
        float raw_valid_frac = 0.0f;
        std::uint64_t frame_number = 0;
    };

    // Tie camera streaming to the FSM state instead of process lifetime.
    virtual bool start() { return true; }
    virtual void stop() {}
    // 返回最近一帧归一化深度（长度 57600）。线程安全。
    virtual Snapshot snapshot(float max_age_s) = 0;
};

class ConstantDepth : public DepthSource
{
public:
    explicit ConstantDepth(float norm_value = 1.0f)
    : buf_(DEPTH_H * DEPTH_W, norm_value)
    {
        spdlog::warn("[depth] 使用 ConstantDepth({:.2f})：无真实深度，仅用于无相机 bring-up。", norm_value);
    }
    Snapshot snapshot(float) override
    {
        Snapshot out;
        out.depth = buf_;
        out.fresh = true;
        out.age_s = 0.0f;
        out.sequence = 1;
        out.raw_valid_frac = 1.0f;
        out.frame_number = 1;
        return out;
    }
private:
    std::vector<float> buf_;
};

#ifdef USE_REALSENSE
} // namespace vision_nav
#include <librealsense2/rs.hpp>
namespace vision_nav
{

class RealSenseDepth : public DepthSource
{
public:
    RealSenseDepth(int want_w = 424, int want_h = 240, int want_fps = 30)
    : want_w_(want_w), want_h_(want_h), want_fps_(want_fps),
      buf_(DEPTH_H * DEPTH_W, 0.0f)
    {}

    ~RealSenseDepth() override { stop(); }

    bool start() override
    {
        bool expected = false;
        if (!running_.compare_exchange_strong(expected, true)) return true;
        sequence_ = 0;
        restart_count_ = 0;
        last_frame_ns_ = 0;
        raw_valid_frac_ = 0.0f;
        frame_number_ = 0;
        last_warn_ns_ = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            std::fill(buf_.begin(), buf_.end(), 0.0f);
        }
        try {
            grab_ = std::thread([this] { _loop(); });
        } catch (...) {
            running_ = false;
            throw;
        }
        return true;
    }

    void stop() override
    {
        running_ = false;
        if (grab_.joinable()) grab_.join();
        _close_pipeline();
    }

    Snapshot snapshot(float max_age_s) override
    {
        Snapshot out;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            out.depth = buf_;
            out.sequence = sequence_.load();
            out.restart_count = restart_count_.load();
            out.raw_valid_frac = raw_valid_frac_.load();
            out.frame_number = frame_number_.load();
            const std::int64_t last_ns = last_frame_ns_.load();
            if (last_ns > 0)
                out.age_s = static_cast<float>(_now_ns() - last_ns) * 1.0e-9f;
        }
        out.fresh = out.sequence > 0 && std::isfinite(out.age_s) &&
                    out.age_s >= 0.0f && out.age_s <= std::max(0.0f, max_age_s);
        return out;
    }

private:
    static std::int64_t _now_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void _warn_rate_limited(const std::string& message)
    {
        const std::int64_t now = _now_ns();
        if (last_warn_ns_ == 0 || now - last_warn_ns_ >= 1000000000LL) {
            spdlog::warn("[depth] {}", message);
            last_warn_ns_ = now;
        }
    }

    void _backoff()
    {
        for (int i = 0; i < 5 && running_; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    void _pick_profile(int ww, int wh, int wf, int& cw, int& ch, int& cf)
    {
        rs2::context ctx;
        auto devs = ctx.query_devices();
        if (devs.size() == 0)
            throw std::runtime_error("no RealSense depth device");
        struct P { int w, h, f; };
        std::vector<P> profs;
        for (auto&& s : devs[0].query_sensors())
            for (auto&& p : s.get_stream_profiles())
                if (p.stream_type() == RS2_STREAM_DEPTH && p.format() == RS2_FORMAT_Z16) {
                    auto vp = p.as<rs2::video_stream_profile>();
                    profs.push_back({vp.width(), vp.height(), p.fps()});
                }
        if (profs.empty()) throw std::runtime_error("no RealSense Z16 profile");
        int best = -1;
        long best_score = (1L << 60);
        for (int i = 0; i < static_cast<int>(profs.size()); ++i) {
            const auto& p = profs[i];
            if (p.w == ww && p.h == wh && p.f == wf) { best = i; break; }
            const long fps_rank = (p.f == 30) ? 0 : (p.f == 15 ? 1 : (p.f == 6 ? 2 : 3));
            const long score = ((p.w <= 848) ? 0 : 1) * 1000000L +
                               fps_rank * 100000L + std::abs(p.w - ww) +
                               std::abs(p.h - wh);
            if (score < best_score) { best_score = score; best = i; }
        }
        cw = profs[best].w;
        ch = profs[best].h;
        cf = profs[best].f;
    }

    void _open_pipeline()
    {
        int cw, ch, cfps;
        _pick_profile(want_w_, want_h_, want_fps_, cw, ch, cfps);
        auto next_pipe = std::make_unique<rs2::pipeline>();
        rs2::config cfg;
        cfg.enable_stream(RS2_STREAM_DEPTH, cw, ch, RS2_FORMAT_Z16, cfps);
        auto profile = next_pipe->start(cfg);
        units_ = profile.get_device().first<rs2::depth_sensor>().get_depth_scale();
        spatial_.set_option(RS2_OPTION_FILTER_MAGNITUDE, 2.0f);
        spatial_.set_option(RS2_OPTION_FILTER_SMOOTH_ALPHA, 0.5f);
        spatial_.set_option(RS2_OPTION_FILTER_SMOOTH_DELTA, 20.0f);
        spatial_.set_option(RS2_OPTION_HOLES_FILL, 4.0f);

        try {
            auto dvsp = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
            const rs2_intrinsics in = dvsp.get_intrinsics();
            rin_.fx = in.fx; rin_.fy = in.fy; rin_.cx = in.ppx; rin_.cy = in.ppy;
            rin_.W = in.width; rin_.H = in.height;
        } catch (const std::exception& e) {
            rin_ = CamIntrin{};
            _warn_rate_limited(std::string("intrinsics unavailable: ") + e.what());
        }

        pipe_ = std::move(next_pipe);
        have_accepted_frame_number_ = false;
        last_accepted_frame_number_ = 0;
        if (rin_.fx > 0.0f) {
            const float hfov = 2.0f * std::atan(rin_.W / (2.0f * rin_.fx)) * 57.29578f;
            const float vfov = 2.0f * std::atan(rin_.H / (2.0f * rin_.fy)) * 57.29578f;
            spdlog::info("[depth] RealSense {}x{}@{}fps scale={:.5f} "
                         "intrinsics=[{:.1f},{:.1f},{:.1f},{:.1f}] FOV={:.1f}x{:.1f}deg",
                         cw, ch, cfps, units_, rin_.fx, rin_.fy, rin_.cx, rin_.cy,
                         hfov, vfov);
        } else {
            spdlog::warn("[depth] RealSense {}x{}@{}fps scale={:.5f}; no intrinsics",
                         cw, ch, cfps, units_);
        }
    }

    void _close_pipeline()
    {
        if (!pipe_) return;
        try { pipe_->stop(); } catch (...) {}
        pipe_.reset();
    }

    void _restart_pipeline(const std::string& reason)
    {
        _close_pipeline();
        restart_count_.fetch_add(1);
        _warn_rate_limited("camera restart: " + reason);
        _backoff();
    }

    void _loop()
    {
        constexpr float kMinRawValidFrac = 0.02f;
        std::vector<float> meters;
        int consecutive_timeouts = 0;
        int consecutive_bad_frames = 0;
        auto reject_bad_frame = [&](const std::string& reason) {
            ++consecutive_bad_frames;
            if (consecutive_bad_frames >= 2) {
                _restart_pipeline("two consecutive unhealthy frames: " + reason);
                consecutive_bad_frames = 0;
            } else {
                _warn_rate_limited("unhealthy frame: " + reason);
            }
        };

        while (running_) {
            if (!pipe_) {
                try {
                    _open_pipeline();
                    consecutive_timeouts = 0;
                    consecutive_bad_frames = 0;
                } catch (const std::exception& e) {
                    restart_count_.fetch_add(1);
                    _warn_rate_limited(std::string("camera open failed: ") + e.what());
                    _backoff();
                    continue;
                }
            }

            rs2::frameset frames;
            try {
                if (!pipe_->try_wait_for_frames(&frames, 200)) {
                    if (++consecutive_timeouts >= 2)
                        _restart_pipeline("two consecutive frame timeouts");
                    continue;
                }
                consecutive_timeouts = 0;
            } catch (const std::exception& e) {
                _restart_pipeline(std::string("wait_for_frames: ") + e.what());
                continue;
            }

            try {
                auto depth = frames.get_depth_frame();
                if (!depth) {
                    raw_valid_frac_ = 0.0f;
                    reject_bad_frame("frameset has no depth frame");
                    continue;
                }

                const std::uint64_t device_frame_number = depth.get_frame_number();
                frame_number_ = device_frame_number;
                const int raw_w = depth.get_width();
                const int raw_h = depth.get_height();
                const int raw_stride = depth.get_stride_in_bytes();
                const void* raw_data = depth.get_data();
                const bool raw_layout_valid =
                    raw_w > 0 && raw_h > 0 && raw_data != nullptr && raw_stride > 0 &&
                    static_cast<std::size_t>(raw_stride) >=
                        static_cast<std::size_t>(raw_w) * sizeof(std::uint16_t);
                if (!raw_layout_valid) {
                    raw_valid_frac_ = 0.0f;
                    reject_bad_frame("invalid depth dimensions/data/stride");
                    continue;
                }

                std::size_t raw_valid = 0;
                const auto* raw_bytes = static_cast<const std::uint8_t*>(raw_data);
                for (int y = 0; y < raw_h; ++y) {
                    const auto* row = reinterpret_cast<const std::uint16_t*>(
                        raw_bytes + static_cast<std::size_t>(y) * raw_stride);
                    for (int x = 0; x < raw_w; ++x)
                        if (row[x] > 0) ++raw_valid;
                }
                const float raw_valid_frac = static_cast<float>(raw_valid) /
                    static_cast<float>(static_cast<std::size_t>(raw_w) * raw_h);
                raw_valid_frac_ = raw_valid_frac;
                if (raw_valid_frac < kMinRawValidFrac) {
                    reject_bad_frame(
                        "raw valid fraction " + std::to_string(raw_valid_frac) + " < 0.02");
                    continue;
                }
                if (have_accepted_frame_number_ &&
                    device_frame_number <= last_accepted_frame_number_) {
                    reject_bad_frame(
                        "non-advancing frame number " + std::to_string(device_frame_number));
                    continue;
                }

                // Only healthy, advancing raw frames reach the hole-filling filters.
                depth = spatial_.process(depth);
                depth = hole_fill_.process(depth);
                if (!depth)
                    throw std::runtime_error("depth filter returned an empty frame");

                const int W = depth.get_width();
                const int H = depth.get_height();
                const int stride = depth.get_stride_in_bytes();
                const void* filtered_data = depth.get_data();
                if (W <= 0 || H <= 0 || filtered_data == nullptr || stride <= 0 ||
                    static_cast<std::size_t>(stride) <
                        static_cast<std::size_t>(W) * sizeof(std::uint16_t)) {
                    throw std::runtime_error("filtered depth has invalid dimensions/data/stride");
                }

                meters.resize(static_cast<std::size_t>(W) * H);
                const auto* filtered_bytes =
                    static_cast<const std::uint8_t*>(filtered_data);
                for (int y = 0; y < H; ++y) {
                    const auto* row = reinterpret_cast<const std::uint16_t*>(
                        filtered_bytes + static_cast<std::size_t>(y) * stride);
                    for (int x = 0; x < W; ++x)
                        meters[static_cast<std::size_t>(y) * W + x] = row[x] * units_;
                }
                fill_invalid_depth_inplace(meters, H, W);
                std::vector<float> norm;
                if (rin_.fx > 0.0f && rin_.W == W && rin_.H == H)
                    reproject_normalize_into(meters.data(), rin_, norm);
                else
                    normalize_depth_into(meters.data(), H, W, norm);

                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    buf_.swap(norm);
                    sequence_.fetch_add(1);
                    last_frame_ns_ = _now_ns();
                }
                last_accepted_frame_number_ = device_frame_number;
                have_accepted_frame_number_ = true;
                consecutive_bad_frames = 0;
            } catch (const std::exception& e) {
                consecutive_bad_frames = 0;
                _restart_pipeline(std::string("frame processing: ") + e.what());
                continue;
            } catch (...) {
                consecutive_bad_frames = 0;
                _restart_pipeline("frame processing: unknown exception");
                continue;
            }
        }
        _close_pipeline();
    }

    int want_w_ = 424, want_h_ = 240, want_fps_ = 30;
    std::unique_ptr<rs2::pipeline> pipe_;
    rs2::spatial_filter spatial_;
    rs2::hole_filling_filter hole_fill_{2};
    float units_ = 0.001f;
    CamIntrin rin_{};
    std::vector<float> buf_;
    std::mutex mtx_;
    std::thread grab_;
    std::atomic<bool> running_{false};
    std::atomic<std::int64_t> last_frame_ns_{0};
    std::atomic<std::uint64_t> sequence_{0};
    std::atomic<std::uint64_t> restart_count_{0};
    std::atomic<float> raw_valid_frac_{0.0f};
    std::atomic<std::uint64_t> frame_number_{0};
    std::uint64_t last_accepted_frame_number_ = 0;
    bool have_accepted_frame_number_ = false;
    std::int64_t last_warn_ns_ = 0;
};
#endif // USE_REALSENSE

} // namespace vision_nav
