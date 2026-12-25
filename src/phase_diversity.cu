#include "telescope/phase_diversity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>

#include <nlopt.hpp>

#include "telescope/cuda_utils.cuh"
#include "telescope/forward_model.cuh"
#include "telescope/fits_io.hpp"
#include "telescope/zernike.hpp"

// ---------------------------------------------------------------------------
// Phase-diversity inversion pipeline
//   1) preprocess_frames: per-frame bias subtraction + energy normalization
//   2) evaluate(): image-domain SSE against the 5-frame model
//   3) solve(): 40 random starts + coordinate descent, top-3 BOBYQA
// The model/data normalization and the pseudo-solution diagnostic are
// deliberate: they were added after observing a sign/bias failure mode.
// ---------------------------------------------------------------------------

namespace telescope {

// 反演实际拟合的槽位：2/6/7（工程编号 Z4/Z8/Z9）。
const std::vector<int>& active_zernike_indices() {
    static const std::vector<int> kActive = {2, 6, 7};
    return kActive;
}

namespace {

constexpr int kBlock = 256;

// 每帧 SSE 归约：输入仍是 fp32 图像，但减法/平方/累加全部提升为 double。
// fp32 归约的舍入噪声 ε≈1.2e-7（相对量级）会直接进入代价函数，见
// solve() 中 set_ftol_rel 的注释——阈值低于该噪声时 BOBYQA 永远看不到
// 收敛信号。
__global__ void cost_reduce_kernel(const float* data,
                                   const float* model,
                                   double* costs,
                                   int total,
                                   int n_frames) {
    const int frame = blockIdx.x;
    if (frame >= n_frames || total <= 0) return;

    const float* a = data + static_cast<std::size_t>(frame) * total;
    const float* b = model + static_cast<std::size_t>(frame) * total;
    double s = 0.0;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }

    __shared__ double smem[kBlock];
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) costs[frame] = smem[0];
}

// 文件名按 %+.1f 量化（kDefocusNameQuantum）。名字因此只承载 0.1 waves
// 的信息；加载时的头部校验容差（kDefocusHeaderTolerance）必须与之联动。
std::string frame_path(const std::string& dir, float theta_deg, float defocus) {
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf),
                                "%s/star_field_theta%03d_defocus_%+.1fwaves.fits",
                                dir.c_str(), static_cast<int>(std::lround(theta_deg)),
                                static_cast<double>(defocus));
    if (n < 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
        throw std::runtime_error("frame_path: path too long for buffer");
    }
    return std::string(buf);
}

// 真中位数：偶数个样本取中间两个的平均。原实现直接返回上中位数，
// 在 65536 像素（偶数）时会产生半个像素量级的背景偏差。
float median_of(std::vector<float> values) {
    if (values.empty()) return 0.0f;
    const std::size_t mid = values.size() / 2;
    const auto mid_it = values.begin() + static_cast<std::ptrdiff_t>(mid);
    std::nth_element(values.begin(), mid_it, values.end());
    if (values.size() % 2 != 0) return *mid_it;

    // 偶数：前半部分的最大值就是下中位数。
    const float upper = *mid_it;
    const float lower = *std::max_element(values.begin(), mid_it);
    return 0.5f * (lower + upper);
}

}  // namespace

class PhaseDiversitySolver::Impl {
public:
    Impl(const OpticalParams& params,
         const StarField& stars,
         const std::vector<float>& data,
         const std::vector<float>& defocus,
         int n_frames)
        : model(params, n_frames), host_defocus(defocus), host_costs(n_frames) {
        const int img_total = params.img_total();
        d_data.allocate(static_cast<std::size_t>(n_frames) * img_total);
        d_model.allocate(static_cast<std::size_t>(n_frames) * img_total);
        d_costs.allocate(static_cast<std::size_t>(n_frames));
        TEL_CUDA_CHECK(cudaMemcpy(d_data.get(), data.data(),
                                  data.size() * sizeof(float), cudaMemcpyHostToDevice));
        model.set_stars(stars);
    }

    ForwardModelGPU model;
    std::vector<float> host_defocus;
    std::vector<double> host_costs;  // 复用，避免每次 evaluate 都分配
    // P1-9: coarse-search global evaluation budget. 40 starts x 200 rounds
    // x 6 dirs worst case ~48k evaluate() calls (each 5x512^2 cuFFT):
    // unbounded wall time. Cap the total; on overrun keep the current
    // best (best is tracked by minf).
    DeviceBuffer<float> d_data;
    DeviceBuffer<float> d_model;
    DeviceBuffer<double> d_costs;
    long long eval_count = 0;
};

PhaseDiversitySolver::PhaseDiversitySolver(const OpticalParams& params,
                                           const StarField& stars,
                                           const std::vector<float>& data_normalized,
                                           const std::vector<float>& defocus,
                                           const ZernikeCoeffs& truth,
                                           SolveOptions options)
    : params_(params),
      stars_(stars),
      data_(data_normalized),
      defocus_(defocus),
      truth_(truth),
      options_(options),
      n_frames_(static_cast<int>(defocus.size())),
      img_total_(params.img_total()) {
    if (n_frames_ < 2) {
        throw std::invalid_argument("phase diversity needs at least 2 frames");
    }
    if (n_frames_ > kMaxFrames) {
        throw std::invalid_argument("too many frames (kMaxFrames = 16)");
    }
    if (data_.size() != static_cast<std::size_t>(n_frames_) * img_total_) {
        throw std::invalid_argument("data size does not match frames * img_size^2");
    }
    if (!stars_.valid() || stars_.size() <= 0) {
        throw std::invalid_argument("invalid or empty star table");
    }
    if (!options_.bounds.valid()) {
        throw std::invalid_argument("invalid Zernike bounds: lower must be <= upper");
    }
    for (float d : defocus_) {
        if (!std::isfinite(d)) throw std::invalid_argument("defocus contains NaN/Inf");
    }
    for (float v : data_) {
        if (!std::isfinite(v)) throw std::invalid_argument("data contains NaN/Inf");
    }
    impl_ = std::make_unique<Impl>(params_, stars_, data_, defocus_, n_frames_);
}

PhaseDiversitySolver::~PhaseDiversitySolver() = default;

double PhaseDiversitySolver::evaluate(const ZernikeCoeffs& coeffs) {
    ++impl_->eval_count;
    impl_->model.generate_frames(coeffs, impl_->host_defocus.data(), n_frames_,
                                 impl_->d_model.get());
    impl_->model.normalize_frames(impl_->d_model.get(), n_frames_);

    cost_reduce_kernel<<<n_frames_, kBlock>>>(
        impl_->d_data.get(), impl_->d_model.get(), impl_->d_costs.get(),
        img_total_, n_frames_);
    TEL_CUDA_CHECK(cudaGetLastError());

    TEL_CUDA_CHECK(cudaMemcpy(impl_->host_costs.data(), impl_->d_costs.get(),
                              impl_->host_costs.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    // host 端也用 double 累加：帧间求和的 fp32 舍入同样是代价噪声的一部分。
    double total = 0.0;
    for (double c : impl_->host_costs) total += c;
    return total;
}

namespace {

struct NloptContext {
    PhaseDiversitySolver* solver;
    const std::vector<int>* active;
    // WP4 组合收敛判据状态（每次精修重建窗口/增量跟踪）。
    bool combined_stop = true;
    double ftol_rel = 2e-7;
    double xtol_abs = 1e-6;
    double abs_floor = 1e-12;
    std::deque<double> rel_gaps;   // 最近 K 次评估的相对残差 |J_k−J_best|/scale
    double best_cost = std::numeric_limits<double>::infinity();
    std::vector<double> best_x;    // 本次精修见过的最优评估点
    std::vector<double> prev_x;
    bool have_prev = false;
    bool stop_requested = false;
};

double nlopt_objective(const std::vector<double>& x,
                       std::vector<double>& /*grad*/,
                       void* data) {
    auto* ctx = static_cast<NloptContext*>(data);
    ZernikeCoeffs coeffs{};
    for (std::size_t a = 0; a < ctx->active->size(); ++a) {
        coeffs[(*ctx->active)[a]] = static_cast<float>(x[a]);
    }
    double J = 0.0;
    try {
        J = ctx->solver->evaluate(coeffs);
    } catch (const std::exception&) {
        return 1.0e30;  // 让优化器远离不可行区域，而不是把异常抛进 C 回调。
    }

    // WP4: 跟踪本次精修的全局最优评估点。forced_stop 之后 nlopt 传回的
    // minf/x 不保证携带最优值，用它兜底。
    if (J < ctx->best_cost) {
        ctx->best_cost = J;
        ctx->best_x = x;
    }

    if (ctx->combined_stop) {
        // 判据 A（残差）：滑动窗口 K=5 次 |J_k − J_best|/max(|J_best|,
        // abs_floor) ≤ ftol_rel 连续成立。abs_floor 防止无噪声工况下
        // |J_best| 本身在舍入底、相对阈值失去意义。
        constexpr int kWindow = 5;
        const double scale = std::max(std::fabs(ctx->best_cost), ctx->abs_floor);
        ctx->rel_gaps.push_back(std::fabs(J - ctx->best_cost) / scale);
        while (ctx->rel_gaps.size() > static_cast<std::size_t>(kWindow)) {
            ctx->rel_gaps.pop_front();
        }
        const bool crit_a = ctx->rel_gaps.size() == static_cast<std::size_t>(kWindow) &&
                            std::all_of(ctx->rel_gaps.begin(), ctx->rel_gaps.end(),
                                        [&](double g) { return g <= ctx->ftol_rel; });
        // 判据 B（参数增量）：‖x_k − x_{k−1}‖∞ ≤ xtol_abs。这里是相邻两次
        // 评估点的间距：BOBYQA 平台期的评估点间距 ≈ 信任域半径 rho，因此
        // 判据 B 实际度量的是"信任域已经收缩到分辨率以下"。
        bool crit_b = false;
        if (ctx->have_prev) {
            double dinf = 0.0;
            for (std::size_t a = 0; a < x.size(); ++a) {
                dinf = std::max(dinf, std::fabs(x[a] - ctx->prev_x[a]));
            }
            crit_b = dinf <= ctx->xtol_abs;
        }
        ctx->prev_x = x;
        ctx->have_prev = true;
        // A+B 同时满足才停：单看残差会把"烧满 maxeval"误判为收敛；
        // 单看参数增量会被信任域步长欺骗（理由见 docs/相位差算法设计说明.md）。
        if (crit_a && crit_b) {
            ctx->stop_requested = true;
            throw nlopt::forced_stop();  // nlopt 优雅终止，保留当前最优
        }
    }
    return J;
}

// WP4 事后物理判据③：数据帧无源区的噪声底 RMS（参考字段，不做硬门）。
// 星点中心 5 px 半径内视为有源区；无源区扣背景后近似零均值，方差 =
// E[v²] − E[v]²。残差 RMS 与它同量纲，可直接比较。
float estimate_noise_floor_rms(const std::vector<float>& data,
                               int n_frames, int img_size,
                               const StarField& stars) {
    if (img_size <= 0 || n_frames <= 0) return 0.0f;
    constexpr float kSourceRadius = 5.0f;
    const float r2 = kSourceRadius * kSourceRadius;
    const std::size_t total = static_cast<std::size_t>(img_size) * img_size;
    double var_acc = 0.0;
    int frames_used = 0;
    for (int f = 0; f < n_frames; ++f) {
        const float* img = data.data() + static_cast<std::size_t>(f) * total;
        double s1 = 0.0;
        double s2 = 0.0;
        long n = 0;
        for (int y = 0; y < img_size; ++y) {
            for (int x = 0; x < img_size; ++x) {
                bool near_star = false;
                for (std::size_t s = 0; s < stars.x.size(); ++s) {
                    const float dx = static_cast<float>(x) - stars.x[s];
                    const float dy = static_cast<float>(y) - stars.y[s];
                    if (dx * dx + dy * dy <= r2) {
                        near_star = true;
                        break;
                    }
                }
                if (near_star) continue;
                const double v = img[static_cast<std::size_t>(y) * img_size + x];
                s1 += v;
                s2 += v * v;
                ++n;
            }
        }
        if (n < 16) continue;  // 无源区太小，估计无意义
        const double mean = s1 / n;
        var_acc += std::max(s2 / n - mean * mean, 0.0);
        ++frames_used;
    }
    if (frames_used == 0) return 0.0f;
    return static_cast<float>(std::sqrt(var_acc / frames_used));
}

}  // namespace

SolveResult PhaseDiversitySolver::solve() {
    // P1-9: coarse-search global evaluation budget (see the
    // member comment above the evaluate() accounting).
    constexpr int kMaxCoarseEvals = 20000;
    int coarse_evals = 0;
    if (options_.n_starts < 1) throw std::invalid_argument("n_starts must be >= 1");
    if (options_.n_refine < 1) throw std::invalid_argument("n_refine must be >= 1");
    if (options_.maxeval < 1) throw std::invalid_argument("maxeval must be >= 1");

    SolveResult result;
    const auto& active = active_zernike_indices();
    const bool verbose = options_.verbose;

    result.cost_true = evaluate(truth_);
    result.cost_zero = evaluate(ZernikeCoeffs{});

    if (verbose) {
        std::printf("\n=== 代价函数诊断 ===\n");
        std::printf("cost(true) = %.6e\n", result.cost_true);
        std::printf("cost(zero) = %.6e\n", result.cost_zero);
    }

    struct Candidate {
        ZernikeCoeffs coeffs;
        double cost;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(options_.n_starts));

    std::mt19937 rng(options_.seed);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    if (verbose) std::printf("\n=== 多起点粗搜（%d 起点）===\n", options_.n_starts);
    bool budget_hit = false;
    for (int s = 0; s < options_.n_starts && !budget_hit; ++s) {
        ZernikeCoeffs coeffs{};
        for (int k : active) {
            coeffs[k] = options_.bounds.lower[k] +
                        uniform(rng) * (options_.bounds.upper[k] - options_.bounds.lower[k]);
        }

        double best = evaluate(coeffs);
        ++coarse_evals;
        float step = 0.3f;
        for (int iter = 0; iter < 200 && step >= 1e-4f && !budget_hit; ++iter) {
            bool improved = false;
            for (int k : active) {
                for (int dir : {-1, 1}) {
                    ZernikeCoeffs trial = coeffs;
                    trial[k] = options_.bounds.clamp(
                        k, coeffs[k] + static_cast<float>(dir) * step);
                    if (trial[k] == coeffs[k]) continue;

                    const double cost = evaluate(trial);
                    ++coarse_evals;
                    if (cost < best) {
                        best = cost;
                        coeffs = trial;
                        improved = true;
                    }
                    // P1-9: 全局预算用尽就停在当前最优，别让一个病态工况
                    // 把整个反演拖成数分钟；把当前起点记入候选后退出粗搜。
                    if (coarse_evals >= kMaxCoarseEvals) {
                        budget_hit = true;
                        break;
                    }
                }
                if (budget_hit) break;
            }
            if (budget_hit) {
                if (verbose) {
                    std::printf("coarse search hit the %d-eval budget; "
                                "keeping current best\n", kMaxCoarseEvals);
                }
                break;
            }
            if (!improved) step *= 0.5f;
        }

        candidates.push_back({coeffs, best});
        if (verbose) {
            std::printf("start %2d: Z4=%.4f Z8=%.4f Z9=%.4f | cost=%.4e\n",
                        s, coeffs[2], coeffs[6], coeffs[7], best);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });

    const int refine = std::min(options_.n_refine, static_cast<int>(candidates.size()));
    if (verbose) {
        std::printf("\n=== BOBYQA 精修（前 %d 名）===\n", refine);
    }

    NloptContext ctx;
    ctx.solver = this;
    ctx.active = &active;
    ctx.combined_stop = options_.combined_stop;
    // WP4: 绝对下限 = max(1e-12, 1e-6·cost_zero)。零系数基线是"模型完全
    // 错"的代价，其 1e-6 倍是 fp32 舍入在整机上的合理下限；cost(true) 低
    // 于它说明数据里没有可分辨的模型差异（无噪声仿真），相对代价门失效。
    const double abs_floor = std::max(1e-12, 1e-6 * result.cost_zero);
    ctx.abs_floor = abs_floor;
    Candidate best_global = candidates.front();
    std::string best_reason = "maxeval";

    for (int rank = 0; rank < refine; ++rank) {
        // 每次精修重建窗口/增量/最优跟踪状态。
        ctx.rel_gaps.clear();
        ctx.best_cost = std::numeric_limits<double>::infinity();
        ctx.best_x.clear();
        ctx.prev_x.clear();
        ctx.have_prev = false;
        ctx.stop_requested = false;

        try {
            nlopt::opt opt(nlopt::LN_BOBYQA, static_cast<unsigned>(active.size()));

            std::vector<double> lower(active.size());
            std::vector<double> upper(active.size());
            std::vector<double> x(active.size());
            for (std::size_t a = 0; a < active.size(); ++a) {
                lower[a] = options_.bounds.lower[active[a]];
                upper[a] = options_.bounds.upper[active[a]];
                x[a] = candidates[rank].coeffs[active[a]];
            }

            opt.set_lower_bounds(lower);
            opt.set_upper_bounds(upper);
            opt.set_min_objective(nlopt_objective, &ctx);
            opt.set_maxeval(options_.maxeval);
            // P1-9: fp32 代价噪声 ε≈1.2e-7（模型生成/数据都是 fp32）。ftol
            // 低于噪声时优化器永远观察不到“足够小的改进”，每次精修都会烧满
            // maxeval；取 2e-7（>= 2×噪声）。
            opt.set_ftol_rel(2e-7);
            opt.set_xtol_rel(1e-6);
            // WP4 判据 B 的 nlopt 侧实现：逐维 1e-6。与 objective 内的组合
            // 判据同阈值——nlopt 原生或自定义谁先触发都是同一收敛语义。
            const std::vector<double> xtol(active.size(), 1e-6);
            opt.set_xtol_abs(xtol);

            double minf = 0.0;
            nlopt::result status = nlopt::SUCCESS;
            bool forced = false;
            try {
                status = opt.optimize(x, minf);
            } catch (const nlopt::forced_stop&) {
                // WP4: 组合判据 A+B 触发的优雅终止，不是错误。
                forced = true;
            }

            std::string reason;
            if (ctx.stop_requested) {
                reason = "converged_combined";
            } else if (forced) {
                reason = "forced";
            } else if (status == nlopt::MAXEVAL_REACHED) {
                reason = "maxeval";
            } else if (status == nlopt::FTOL_REACHED ||
                       status == nlopt::XTOL_REACHED) {
                // nlopt 原生 ftol/xtol 与组合判据同阈值，先到先停，等价收敛。
                reason = "converged_combined";
            } else {
                reason = "forced";
            }

            // 正常返回时 nlopt 的 (x, minf) 就是本次精修最优；forced_stop
            // 时以 ctx 跟踪的最优评估为准（minf 不保证携带最优值）。
            double run_cost = minf;
            const std::vector<double>* run_x = &x;
            if (ctx.best_x.size() == x.size() && ctx.best_cost < run_cost) {
                run_cost = ctx.best_cost;
                run_x = &ctx.best_x;
            }

            ZernikeCoeffs coeffs{};
            for (std::size_t a = 0; a < active.size(); ++a) {
                coeffs[active[a]] = static_cast<float>((*run_x)[a]);
            }

            if (verbose) {
                std::printf("rank %d: Z4=%.4f Z8=%.4f Z9=%.4f | cost=%.4e (stop=%s)\n",
                            rank, coeffs[2], coeffs[6], coeffs[7], run_cost,
                            reason.c_str());
            }

            if (run_cost < best_global.cost) {
                best_global = {coeffs, run_cost};
                best_reason = reason;
            }
        } catch (const std::exception& e) {
            // 某一起点精修失败不应让整个反演失败：保留粗搜候选继续。
            if (verbose) std::printf("rank %d: nlopt 异常: %s\n", rank, e.what());
        }
    }

    result.coeffs = best_global.coeffs;
    result.cost = best_global.cost;
    result.ok = !candidates.empty();
    result.stop_reason = best_reason;

    // ---- WP4 事后物理判据①：双向代价门（含绝对下限与零基线）----
    // P0-1 修复：无噪声仿真里 cost(true) 本身就在 fp32 舍入底（≈0），
    // "final cost 高于 cost(true) 1%"没有物理意义——任何有限代价都会触发
    // 欠拟合误报（gpu_unit solver_recovers_truth_end_to_end 红灯的根源）。
    // cost(true) ≤ abs_floor 时记 zero_baseline，关闭双向代价门，收敛质量
    // 改由波前 RMS / 梯度平稳性 / 残差-噪声比承担。
    result.zero_baseline =
        std::isfinite(result.cost_true) && result.cost_true <= abs_floor;
    // 拟合 3 个参数本身就能把噪声代价压低约 3/像素数（远小于 0.1%），
    // 因此用 1% 的相对阈值，避免把正常的噪声过拟合误报为伪解；绝对下限
    // 防止接近零基线时由舍入噪声决定门的方向。
    constexpr double kPseudoCostTolerance = 0.01;
    result.pseudo_solution =
        std::isfinite(result.cost_true) && !result.zero_baseline &&
        result.cost < result.cost_true * (1.0 - kPseudoCostTolerance) - abs_floor;
    // D3 反方向：代价明显高于真值代价说明优化器没收敛到真解（起点不足 /
    // 粗搜预算截断 / 触边），此时误差不能归到模型头上。
    result.underfit_solution =
        std::isfinite(result.cost_true) && !result.zero_baseline &&
        result.cost > result.cost_true * (1.0 + kPseudoCostTolerance) + abs_floor;

    const PupilGrid grid = make_pupil_grid(params_);
    result.wavefront_rms = wavefront_rms(result.coeffs, truth_, grid);

    // ---- WP4 事后物理判据②：终点梯度∞范数（中心差分）----
    // BOBYQA 无显式梯度，用有限差分做"收敛到平稳点"的独立旁证：3 维共
    // ≤6 次评估。d=1e-3 waves：小于边界量程 3 个量级、大于代价噪声对应的
    // 系数分辨率；≤1e-3 记 gradient_stationary（参考判据，不做硬门）。
    {
        constexpr float kProbe = 1e-3f;
        constexpr double kGradStationary = 1e-3;
        double grad_inf = 0.0;
        const double j0 = result.cost;
        for (int idx : active) {
            const float xi = result.coeffs[idx];
            const float dp = options_.bounds.clamp(idx, xi + kProbe) - xi;
            const float dm = options_.bounds.clamp(idx, xi - kProbe) - xi;
            double g = 0.0;
            bool have = false;
            if (dp > 0.0f && dm < 0.0f) {
                ZernikeCoeffs cp = result.coeffs;
                ZernikeCoeffs cm = result.coeffs;
                cp[idx] = xi + dp;
                cm[idx] = xi + dm;
                g = (evaluate(cp) - evaluate(cm)) / static_cast<double>(dp - dm);
                have = true;
            } else if (dp > 0.0f) {
                ZernikeCoeffs cp = result.coeffs;
                cp[idx] = xi + dp;
                g = (evaluate(cp) - j0) / dp;
                have = true;
            } else if (dm < 0.0f) {
                ZernikeCoeffs cm = result.coeffs;
                cm[idx] = xi + dm;
                g = (evaluate(cm) - j0) / dm;
                have = true;
            }
            if (have) grad_inf = std::max(grad_inf, std::fabs(g));
        }
        result.gradient_stationary = grad_inf <= kGradStationary;
        if (verbose) {
            std::printf("post-hoc: |grad|_inf = %.3e (stationary=%d), stop=%s\n",
                        grad_inf, result.gradient_stationary ? 1 : 0,
                        result.stop_reason.c_str());
        }
    }

    // ---- WP4 事后物理判据③：残差 RMS vs 无源区噪声底（参考字段）----
    const double total_pixels = static_cast<double>(n_frames_) * img_total_;
    result.residual_rms = static_cast<float>(
        std::sqrt(std::max(result.cost, 0.0) / std::max(total_pixels, 1.0)));
    result.noise_floor_rms =
        estimate_noise_floor_rms(data_, n_frames_, params_.img_size, stars_);

    result.evaluations = impl_->eval_count;
    return result;
}

bool load_frame_set(const std::string& data_dir,
                    float theta_deg,
                    const std::vector<float>& defocus,
                    FrameSet& out,
                    std::string& error) {
    if (defocus.size() < 2 || defocus.size() > static_cast<std::size_t>(kMaxFrames)) {
        error = "defocus needs 2..16 frames";
        return false;
    }
    if (!std::isfinite(theta_deg)) {
        error = "theta_deg must be finite";
        return false;
    }

    out = FrameSet{};
    out.defocus = defocus;

    for (std::size_t f = 0; f < defocus.size(); ++f) {
        const std::string path = frame_path(data_dir, theta_deg, defocus[f]);
        std::vector<float> image;
        FitsMetadata meta;
        if (!read_fits_image(path, image, meta)) {
            error = "cannot read FITS: " + path;
            return false;
        }
        if (meta.img_size <= 0 ||
            image.size() != static_cast<std::size_t>(meta.img_size) * meta.img_size) {
            error = "corrupt image size in " + path;
            return false;
        }
        // 头部自描述必须和本次请求一致，否则很容易把不同角度/离焦的帧
        // 混在一起，得到“看起来收敛”的错误结果。
        if (std::fabs(meta.theta_deg - theta_deg) > 0.5f) {
            error = "theta mismatch in " + path + ": header " +
                    std::to_string(meta.theta_deg) + " vs requested " +
                    std::to_string(theta_deg);
            return false;
        }
        // D5: 容差严格小于文件名的半个量子（0.05），避免相邻量子步进的
        // 帧恰好卡在边界上、由 float 舍入决定通过与否。
        if (std::fabs(meta.defocus - defocus[f]) > kDefocusHeaderTolerance) {
            error = "defocus mismatch in " + path + ": header " +
                    std::to_string(meta.defocus) + " vs requested " +
                    std::to_string(defocus[f]);
            return false;
        }

        if (f == 0) {
            out.img_size = meta.img_size;
            out.truth = meta.zernike;
            out.background = meta.background;
            out.stars.x = meta.star_x;
            out.stars.y = meta.star_y;
            out.stars.flux = meta.star_flux;
        } else {
            if (meta.img_size != out.img_size) {
                error = "inconsistent image size in " + path;
                return false;
            }
            if (meta.star_x != out.stars.x || meta.star_y != out.stars.y ||
                meta.star_flux != out.stars.flux) {
                error = "star table differs between frames: " + path;
                return false;
            }
            for (int k = 0; k < kNumZernike; ++k) {
                if (std::fabs(meta.zernike[k] - out.truth[k]) > 1e-4f) {
                    error = "truth Zernike differs between frames: " + path;
                    return false;
                }
            }
        }

        out.header_backgrounds.push_back(meta.background);
        out.images.push_back(std::move(image));
    }

    if (out.img_size <= 0) {
        error = "empty frame set";
        return false;
    }
    if (!out.stars.valid() || out.stars.size() == 0) {
        error = "FITS header does not contain a valid star table "
                "(regenerate data with the v2 forward_generate)";
        return false;
    }
    return true;
}

std::vector<float> preprocess_frames(const FrameSet& frames,
                                     BackgroundMode mode,
                                     std::vector<float>* frame_backgrounds) {
    const int n = static_cast<int>(frames.images.size());
    const int img_total = frames.img_size * frames.img_size;
    if (n < 1 || img_total <= 0) {
        throw std::invalid_argument("preprocess_frames: empty frame set");
    }
    if (!frames.defocus.empty() && static_cast<int>(frames.defocus.size()) != n) {
        throw std::invalid_argument("preprocess_frames: defocus/images size mismatch");
    }

    std::vector<float> out(static_cast<std::size_t>(n) * img_total, 0.0f);
    if (frame_backgrounds) frame_backgrounds->assign(n, 0.0f);

    for (int f = 0; f < n; ++f) {
        if (static_cast<int>(frames.images[f].size()) != img_total) {
            throw std::invalid_argument("frame size mismatch in preprocess_frames");
        }

        float bg = 0.0f;
        bool have_header_bg = false;
        if (mode == BackgroundMode::kHeader) {
            if (f < static_cast<int>(frames.header_backgrounds.size()) &&
                frames.header_backgrounds[f] > 0.0f) {
                bg = frames.header_backgrounds[f];
                have_header_bg = true;
            } else if (frames.background > 0.0f) {
                bg = frames.background;
                have_header_bg = true;
            }
        }
        if (!have_header_bg) {
            std::vector<float> tmp = frames.images[f];
            bg = median_of(std::move(tmp));
        }
        if (frame_backgrounds) (*frame_backgrounds)[f] = bg;

        float sum = 0.0f;
        for (int i = 0; i < img_total; ++i) {
            // 背景扣除后必须保留负值。若在这里 clamp 到 0，泊松噪声会被
            // 翻成正偏置（约 5.6 count/像素），总量被抬高数倍，归一化后
            // 科学信号被稀释，代价函数会把解推向“最锐利”的伪解。
            const float v = frames.images[f][i] - bg;
            out[static_cast<std::size_t>(f) * img_total + i] = v;
            sum += v;
        }
        // 旧实现 sum<=0 时静默跳过归一化，导致该帧量纲和其他帧不同，
        // 代价函数被单帧主导。这里显式失败，让调用方看到坏数据。
        if (!std::isfinite(sum) || sum <= 1e-12f) {
            throw std::runtime_error("frame " + std::to_string(f) +
                                     " has non-positive total signal; check background");
        }
        const float inv = 1.0f / sum;
        for (int i = 0; i < img_total; ++i) {
            out[static_cast<std::size_t>(f) * img_total + i] *= inv;
        }
    }
    return out;
}

}  // namespace telescope
