#include "test_framework.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "telescope/cpu_reference.hpp"
#include "telescope/cuda_utils.cuh"
#include "telescope/fits_io.hpp"
#include "telescope/forward_model.cuh"
#include "telescope/phase_diversity.hpp"

using namespace telescope;

namespace {

bool cuda_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

OpticalParams small_params() {
    OpticalParams params;
    params.img_size = 64;
    params.oversample = 2;
    params.pupil_radius = 0.45f;
    return params;
}

StarField make_stars() {
    StarField stars;
    stars.x = {18.3f, 30.7f, 45.2f, 50.1f};
    stars.y = {17.6f, 33.2f, 28.8f, 49.4f};
    stars.flux = {1200.0f, 2500.0f, 4000.0f, 800.0f};
    return stars;
}

ZernikeCoeffs make_truth() {
    ZernikeCoeffs truth{};
    truth[2] = 1.15f;  // Z4 defocus
    truth[6] = 0.18f;  // Z8 coma x
    truth[7] = 0.12f;  // Z9 coma y
    return truth;
}

std::vector<float> copy_to_host(const DeviceBuffer<float>& buffer) {
    std::vector<float> host(buffer.count());
    TEL_CUDA_CHECK(cudaMemcpy(host.data(), buffer.get(),
                              host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
}

}  // namespace

TEST(gpu_psf_matches_cpu_reference) {
    if (!cuda_available()) {
        // P2-16: silent skip made ctest record PASS with zero GPU
        // coverage (false green).
        test::fail(__FILE__, __LINE__,
                     "no CUDA device, but linux-cuda requires one");
        return;
    }

    const OpticalParams params = small_params();
    const ZernikeCoeffs coeffs = make_truth();

    CpuForwardModel cpu(params);
    std::vector<float> psf_cpu;
    cpu.compute_psf(coeffs, 0.7f, psf_cpu);

    ForwardModelGPU gpu(params, 1);
    DeviceBuffer<float> d_psf(params.img_total());
    gpu.compute_psf(coeffs, 0.7f, d_psf.get());
    const std::vector<float> psf_gpu = copy_to_host(d_psf);

    REQUIRE(psf_cpu.size() == psf_gpu.size());
    double max_diff = 0.0;
    double sum_cpu = 0.0;
    double sum_gpu = 0.0;
    for (std::size_t i = 0; i < psf_cpu.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(psf_cpu[i]) - psf_gpu[i]));
        sum_cpu += psf_cpu[i];
        sum_gpu += psf_gpu[i];
    }

    CHECK_NEAR(sum_cpu, 1.0, 1e-5);
    CHECK_NEAR(sum_gpu, 1.0, 1e-5);
    CHECK(max_diff < 2e-4);
}

TEST(gpu_image_matches_cpu_reference) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const ZernikeCoeffs coeffs = make_truth();
    const StarField stars = make_stars();

    CpuForwardModel cpu(params);
    std::vector<float> image_cpu;
    cpu.generate_image(coeffs, stars, -1.0f, image_cpu);

    ForwardModelGPU gpu(params, 1);
    gpu.set_stars(stars);
    DeviceBuffer<float> d_image(params.img_total());
    gpu.generate_image(coeffs, -1.0f, d_image.get());
    const std::vector<float> image_gpu = copy_to_host(d_image);

    REQUIRE(image_cpu.size() == image_gpu.size());
    double max_diff = 0.0;
    double max_value = 0.0;
    for (std::size_t i = 0; i < image_cpu.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(image_cpu[i]) - image_gpu[i]));
        max_value = std::max(max_value, static_cast<double>(image_cpu[i]));
    }

    CHECK(max_value > 0.0);
    CHECK(max_diff / max_value < 5e-4);
}

TEST(gpu_normalize_frames) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs coeffs = make_truth();
    const std::vector<float> defocus = {0.0f, 1.0f, -1.0f};
    const int n = static_cast<int>(defocus.size());

    ForwardModelGPU gpu(params, n);
    gpu.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(n) * params.img_total());
    gpu.generate_frames(coeffs, defocus.data(), n, d_frames.get());
    gpu.normalize_frames(d_frames.get(), n);

    const std::vector<float> frames = copy_to_host(d_frames);
    for (int f = 0; f < n; ++f) {
        double sum = 0.0;
        for (int i = 0; i < params.img_total(); ++i) {
            sum += frames[static_cast<std::size_t>(f) * params.img_total() + i];
        }
        CHECK_NEAR(sum, 1.0, 1e-5);
    }
}

TEST(solver_cost_is_minimal_at_truth) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs truth = make_truth();
    const std::vector<float> defocus = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f};
    const int n = static_cast<int>(defocus.size());

    // 用 GPU 正向模型生成“无噪声”观测，再交给反演器。
    ForwardModelGPU generator(params, n);
    generator.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(n) * params.img_total());
    generator.generate_frames(truth, defocus.data(), n, d_frames.get());
    generator.normalize_frames(d_frames.get(), n);
    const std::vector<float> data = copy_to_host(d_frames);

    SolveOptions options;
    options.n_starts = 1;
    options.n_refine = 1;
    options.maxeval = 10;
    options.verbose = false;

    PhaseDiversitySolver solver(params, stars, data, defocus, truth, options);
    const double cost_true = solver.evaluate(truth);
    const double cost_zero = solver.evaluate(ZernikeCoeffs{});

    CHECK(cost_true < 1e-9);
    CHECK(cost_zero > cost_true);
}

TEST(solver_recovers_truth_end_to_end) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs truth = make_truth();
    const std::vector<float> defocus = {0.0f, 1.5f, -1.5f};
    const int n = static_cast<int>(defocus.size());

    ForwardModelGPU generator(params, n);
    generator.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(n) * params.img_total());
    generator.generate_frames(truth, defocus.data(), n, d_frames.get());
    generator.normalize_frames(d_frames.get(), n);
    const std::vector<float> data = copy_to_host(d_frames);

    SolveOptions options;
    options.n_starts = 20;
    options.n_refine = 2;
    options.seed = 7;
    options.maxeval = 400;
    options.verbose = false;

    PhaseDiversitySolver solver(params, stars, data, defocus, truth, options);
    const SolveResult result = solver.solve();

    CHECK(result.ok);
    CHECK(!result.pseudo_solution);
    // D3: 无噪声仿真上真解应可达，代价不应明显高于 cost(true)。
    CHECK(!result.underfit_solution);
    // WP4 P0-1（本测试曾是 gpu_unit 红灯）：无噪声仿真的 cost(true) 在舍入
    // 底 → 零基线成立，双向代价门必须关闭；终止原因必须被记录。
    CHECK(result.zero_baseline);
    CHECK(!result.stop_reason.empty());
    CHECK_NEAR(result.coeffs[2], truth[2], 0.05);
    CHECK_NEAR(result.coeffs[6], truth[6], 0.05);
    CHECK_NEAR(result.coeffs[7], truth[7], 0.05);
    CHECK(result.wavefront_rms < 0.05f);
    CHECK(result.evaluations > 0);
}

namespace {

// 生成"前向(真值) + 固定种子小噪声"的数据：cost_true 抬高到舍入底之上，
// zero_baseline=false，双向代价门有效（WP4 测试②的公共部分）。
std::vector<float> make_noisy_data(const OpticalParams& params,
                                   const StarField& stars,
                                   const ZernikeCoeffs& truth,
                                   const std::vector<float>& defocus,
                                   float sigma, unsigned seed) {
    const int n = static_cast<int>(defocus.size());
    ForwardModelGPU generator(params, n);
    generator.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(n) * params.img_total());
    generator.generate_frames(truth, defocus.data(), n, d_frames.get());
    generator.normalize_frames(d_frames.get(), n);
    std::vector<float> data = copy_to_host(d_frames);
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, sigma);
    for (float& v : data) v += gauss(rng);
    return data;
}

}  // namespace

// WP4 测试①：零基线用例。无噪声仿真 cost(true) ≈ 0 ≤ abs_floor →
// zero_baseline=true 且双向代价门关闭（underfit/pseudo 都不置位）。
TEST(solver_zero_baseline_disables_cost_gates) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs truth = make_truth();
    const std::vector<float> defocus = {0.0f, 1.5f, -1.5f};

    ForwardModelGPU generator(params, static_cast<int>(defocus.size()));
    generator.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(defocus.size()) *
                                 params.img_total());
    generator.generate_frames(truth, defocus.data(), static_cast<int>(defocus.size()),
                              d_frames.get());
    generator.normalize_frames(d_frames.get(), static_cast<int>(defocus.size()));
    const std::vector<float> data = copy_to_host(d_frames);

    SolveOptions options;
    options.n_starts = 2;
    options.n_refine = 1;
    options.seed = 11;
    options.maxeval = 60;

    PhaseDiversitySolver solver(params, stars, data, defocus, truth, options);
    const SolveResult result = solver.solve();

    CHECK(result.ok);
    CHECK(result.zero_baseline);
    CHECK(!result.underfit_solution);
    CHECK(!result.pseudo_solution);
    CHECK(!result.stop_reason.empty());
}

// WP4 测试②：有噪声 + 边界把真值挡在外面 → 优化器必然停在代价高于
// cost(true) 的位置 → underfit 必须置位（确定性场景，不依赖运气）。
TEST(solver_underfit_gate_flags_boundary_trapped_solution) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs truth = make_truth();  // c4 = 1.15
    const std::vector<float> defocus = {0.0f, 1.5f, -1.5f};
    // σ=1e-3（归一化帧峰值 ~0.1 的 1%）：cost_true ≈ 3 帧 × 4096 px × σ²，
    // 远高于 abs_floor；同时小到不淹没 c4 缺失 0.3λ 造成的模型失配。
    const std::vector<float> data =
        make_noisy_data(params, stars, truth, defocus, 1e-3f, 99u);

    SolveOptions options;
    options.n_starts = 3;
    options.n_refine = 1;
    options.seed = 5;
    options.maxeval = 200;
    // 故意把 c4 上界压到真值以下：优化器被边界挡住永远到不了真解，
    // final cost 必然显著高于 cost(true)。
    options.bounds = ZernikeBounds::default_bounds();
    options.bounds.upper[2] = truth[2] - 0.3f;

    PhaseDiversitySolver solver(params, stars, data, defocus, truth, options);
    const SolveResult result = solver.solve();

    CHECK(result.ok);
    CHECK(!result.zero_baseline);
    CHECK(result.underfit_solution);
    CHECK(!result.pseudo_solution);
}

// WP4 测试③：组合收敛判据的评估次数对照。同一数据、同一种子跑"判据关闭
// （现状基线）"与"判据开启（WP4）"两次：验收线 = 开启后评估次数不高于
// 基线的 110%（+梯度探针 ≤12 次余量），且反演质量不退化。
TEST(solver_combined_criteria_eval_budget) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const ZernikeCoeffs truth = make_truth();
    const std::vector<float> defocus = {0.0f, 1.5f, -1.5f};

    ForwardModelGPU generator(params, static_cast<int>(defocus.size()));
    generator.set_stars(stars);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(defocus.size()) *
                                 params.img_total());
    generator.generate_frames(truth, defocus.data(), static_cast<int>(defocus.size()),
                              d_frames.get());
    generator.normalize_frames(d_frames.get(), static_cast<int>(defocus.size()));
    const std::vector<float> data = copy_to_host(d_frames);

    // 与 solver_recovers_truth_end_to_end 相同的预算（20 起点、精修 2 名、
    // maxeval=400、seed=7）——该配置已被端到端测试证明能恢复真解；判据
    // 对照必须在"两种设置都收敛"的前提下比较评估次数才有意义。
    SolveOptions baseline;
    baseline.n_starts = 20;
    baseline.n_refine = 2;
    baseline.seed = 7;
    baseline.maxeval = 400;
    baseline.combined_stop = false;  // 现状行为：仅 nlopt 原生停止条件

    SolveOptions combined = baseline;
    combined.combined_stop = true;   // WP4 组合判据

    PhaseDiversitySolver a(params, stars, data, defocus, truth, baseline);
    const SolveResult ra = a.solve();
    PhaseDiversitySolver b(params, stars, data, defocus, truth, combined);
    const SolveResult rb = b.solve();

    CHECK(ra.ok);
    CHECK(rb.ok);
    CHECK(!ra.stop_reason.empty());
    CHECK(!rb.stop_reason.empty());
    // 质量不退化：两种设置都必须恢复真解。
    CHECK(ra.wavefront_rms < 0.05f);
    CHECK(rb.wavefront_rms < 0.05f);
    // 评估次数：组合判据 ≤ 基线 × 1.1（梯度探针双方都有，留 12 次余量）。
    const long long budget =
        static_cast<long long>(1.1 * static_cast<double>(ra.evaluations)) + 12;
    CHECK(rb.evaluations <= budget);
}

// WP4 测试④：45° 主用例（512²、40 起点）上验证组合判据的评估次数不高于
// 现状基线的 110%、代价锚点不漂移。数据由 forward_generate 本地生成：
//   TEL_45DATA=<theta_045deg 数据目录>
// 未设置时跳过（CI 无该数据；本地验证时设置后运行并记录结果）。
TEST(solver_combined_criteria_45deg_main_case) {
    const char* dir = std::getenv("TEL_45DATA");
    if (dir == nullptr) {
        std::printf("  (skipped: set TEL_45DATA to the theta_045deg data dir)\n");
        return;
    }
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    FrameSet frames;
    std::string error;
    REQUIRE(load_frame_set(dir, 45.0f, {0.0f, 1.0f, -1.0f, 2.0f, -2.0f},
                          frames, error));
    const std::vector<float> data = preprocess_frames(frames, BackgroundMode::kHeader,
                                                      nullptr);
    // 光学参数与 configs/default.conf 一致（256²、2× 过采样、r=0.45）。
    OpticalParams p45;
    p45.img_size = frames.img_size;
    p45.oversample = 2;
    p45.pupil_radius = 0.45f;

    SolveOptions baseline;
    baseline.n_starts = 40;
    baseline.n_refine = 3;
    baseline.maxeval = 2000;
    baseline.combined_stop = false;
    PhaseDiversitySolver a(p45, frames.stars, data, frames.defocus,
                           frames.truth, baseline);
    const SolveResult ra = a.solve();

    SolveOptions combined = baseline;
    combined.combined_stop = true;
    PhaseDiversitySolver b(p45, frames.stars, data, frames.defocus,
                           frames.truth, combined);
    const SolveResult rb = b.solve();

    CHECK(ra.ok);
    CHECK(rb.ok);
    CHECK(ra.wavefront_rms < 0.05f);
    CHECK(rb.wavefront_rms < 0.05f);
    CHECK(!rb.zero_baseline);  // 实测/带噪声数据：零基线不成立
    const long long budget =
        static_cast<long long>(1.1 * static_cast<double>(ra.evaluations)) + 12;
    CHECK(rb.evaluations <= budget);
}

TEST(preprocess_subtracts_median_background) {
    FrameSet frames;
    frames.img_size = 4;
    frames.defocus = {0.0f, 1.0f};
    frames.images = {
        std::vector<float>(16, 10.0f),
        std::vector<float>(16, 20.0f),
    };
    frames.images[0][5] = 110.0f;  // 信号 + 背景
    frames.images[1][6] = 220.0f;

    std::vector<float> backgrounds;
    const std::vector<float> normalized =
        preprocess_frames(frames, BackgroundMode::kMedian, &backgrounds);
    REQUIRE(normalized.size() == 32);
    REQUIRE(backgrounds.size() == 2);
    CHECK_NEAR(backgrounds[0], 10.0, 1e-6);
    CHECK_NEAR(backgrounds[1], 20.0, 1e-6);

    double sum0 = 0.0;
    double sum1 = 0.0;
    for (int i = 0; i < 16; ++i) {
        sum0 += normalized[i];
        sum1 += normalized[16 + i];
    }
    CHECK_NEAR(sum0, 1.0, 1e-6);
    CHECK_NEAR(sum1, 1.0, 1e-6);
    CHECK(normalized[5] > 0.99f);
    CHECK(normalized[16 + 6] > 0.99f);
}

TEST(preprocess_uses_true_even_median) {
    // 4 个像素是偶数：真中位数 = (3+4)/2 = 3.5，旧实现会返回上中位数 4。
    FrameSet frames;
    frames.img_size = 2;
    frames.defocus = {0.0f, 1.0f};
    frames.images = {
        std::vector<float>{2.0f, 3.0f, 4.0f, 13.0f},
        std::vector<float>{20.0f, 21.0f, 22.0f, 31.0f},
    };

    std::vector<float> backgrounds;
    const std::vector<float> normalized =
        preprocess_frames(frames, BackgroundMode::kMedian, &backgrounds);
    REQUIRE(backgrounds.size() == 2);
    CHECK_NEAR(backgrounds[0], 3.5, 1e-6);
    CHECK_NEAR(backgrounds[1], 21.5, 1e-6);
    CHECK(normalized.size() == 8);
}

TEST(preprocess_rejects_zero_signal_frame) {
    // 整帧等于背景：扣完背景总信号为 0，必须显式失败而不是静默跳过归一化。
    FrameSet frames;
    frames.img_size = 2;
    frames.defocus = {0.0f, 1.0f};
    frames.images = {
        std::vector<float>(4, 10.0f),
        std::vector<float>(4, 10.0f),
    };
    CHECK_THROWS(preprocess_frames(frames, BackgroundMode::kMedian, nullptr));
}

TEST(loader_rejects_inconsistent_theta) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "telescope_test_loader_mismatch";
    fs::remove_all(dir);
    fs::create_directories(dir);

    auto path_for = [&](float defocus) {
        char name[512];
        std::snprintf(name, sizeof(name),
                      "%s/star_field_theta%03d_defocus_%+.1fwaves.fits",
                      dir.string().c_str(), 45, static_cast<double>(defocus));
        return std::string(name);
    };

    FitsMetadata meta;
    meta.img_size = 8;
    meta.theta_deg = 45.0f;
    meta.background = 200.0f;
    meta.star_x = {3.0f};
    meta.star_y = {4.0f};
    meta.star_flux = {1000.0f};
    const std::vector<float> image(64, 200.0f);

    meta.defocus = 0.0f;
    REQUIRE(write_fits_image(path_for(0.0f), image, meta));
    // 第二帧头部写成 46°，但文件名仍是 45°：加载器必须发现不一致。
    meta.defocus = 1.0f;
    meta.theta_deg = 46.0f;
    REQUIRE(write_fits_image(path_for(1.0f), image, meta));

    FrameSet frames;
    std::string error;
    const bool ok = load_frame_set(dir.string(), 45.0f, {0.0f, 1.0f}, frames, error);
    CHECK(!ok);
    CHECK(error.find("theta mismatch") != std::string::npos);
    fs::remove_all(dir);
}

TEST(gpu_requires_stars_before_generate) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    ForwardModelGPU gpu(params, 2);
    DeviceBuffer<float> d_frames(static_cast<std::size_t>(2) * params.img_total());
    const std::vector<float> defocus = {0.0f, 1.0f};
    // 未调用 set_stars() 时生成星场图没有意义，应显式失败而不是静默输出全 0。
    CHECK_THROWS(gpu.generate_frames(ZernikeCoeffs{}, defocus.data(), 2, d_frames.get()));
}

TEST(solver_rejects_bad_options) {
    if (!cuda_available()) {
        std::printf("  (skipped: no CUDA device)\n");
        return;
    }

    const OpticalParams params = small_params();
    const StarField stars = make_stars();
    const std::vector<float> defocus = {0.0f, 1.0f};
    const int n = static_cast<int>(defocus.size());
    const std::vector<float> data(static_cast<std::size_t>(n) * params.img_total(), 0.0f);

    SolveOptions options;
    options.n_starts = 0;  // candidates.front() 会 UB，必须提前拒绝
    PhaseDiversitySolver solver(params, stars, data, defocus, ZernikeCoeffs{}, options);
    CHECK_THROWS(solver.solve());
}
