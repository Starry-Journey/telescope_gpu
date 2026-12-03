#pragma once

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "telescope/types.hpp"

namespace telescope {

// 一次相位差观测：n 帧不同离焦量的星场图 + 星点表 + 真值。
struct FrameSet {
    int img_size = 0;
    std::vector<float> defocus;
    std::vector<std::vector<float>> images;  // [frame][pixel]
    StarField stars;
    ZernikeCoeffs truth{};
    float background = 0.0f;
    // 每帧 FITS 头部记录的背景。仿真数据里这是真值，优先使用；
    // 真实数据没有这个信息时退回中位数估计。
    std::vector<float> header_backgrounds;
};

// 文件名里离焦量的量化量子（waves）。文件名按 %+.1f 输出，所以一张帧
// 只能唯一确定到 ±0.05；加载容差必须严格小于半个量子（见
// kDefocusHeaderTolerance），否则相邻量子步进的帧正好落在边界上。
constexpr float kDefocusNameQuantum = 0.1f;
// 头部离焦校验容差。必须 < kDefocusNameQuantum/2：若取满 0.05，请求 0.75
// 时文件名落到 +0.8，而一张真值 0.80 的帧与请求正好差 0.05，float 舍入
// 决定是否通过。0.049 留出 1e-3 的 guard，语义仍是“同名帧”。
constexpr float kDefocusHeaderTolerance = 0.049f;

// 从 data_dir 读取 forward_generate 写出的 FITS。
// 文件名约定：star_field_theta%03d_defocus_%+.1fwaves.fits。
bool load_frame_set(const std::string& data_dir,
                    float theta_deg,
                    const std::vector<float>& defocus,
                    FrameSet& out,
                    std::string& error);

enum class BackgroundMode {
    kHeader,  // 用 FITS 头部 BKG（仿真真值；真实数据可由定标得到）
    kMedian,  // 用每帧中位数（无头部信息时的保守估计）
};

// 每帧：扣背景 -> 按总能量归一化。负值必须保留（见 src/phase_diversity.cu
// 中的注释：clamp 会把泊松噪声翻成正偏置，导致信号被稀释和伪解）。
// 返回 [frame][pixel] 的连续数组；实际使用的背景写入 frame_backgrounds。
std::vector<float> preprocess_frames(
    const FrameSet& frames,
    BackgroundMode mode = BackgroundMode::kHeader,
    std::vector<float>* frame_backgrounds = nullptr);

struct SolveOptions {
    int n_starts = 40;
    int n_refine = 3;
    unsigned seed = 12345;
    int maxeval = 2000;
    ZernikeBounds bounds = ZernikeBounds::default_bounds();
    // 库默认不打印；app 显式打开。避免库在被复用时污染调用方 stdout。
    bool verbose = false;
    // WP4 组合收敛判据（精修阶段，objective 内实现）：判据 A（滑动窗口
    // K=5 次残差相对改善 ≤ ftol_rel）与判据 B（参数增量 ‖Δx‖∞ ≤
    // xtol_abs）同时满足 → 抛 nlopt::forced_stop 优雅终止并保留当前最优。
    // 判据 C（maxeval 硬上限）仍由 nlopt 自带。默认开启；测试置 false 可
    // 跑"判据关闭"的基线，做评估次数对照（≤110% 断言）。
    bool combined_stop = true;
};

struct SolveResult {
    ZernikeCoeffs coeffs{};
    // 代价以 double 报告：GPU 归约已改为 double 累加（fp32 归约的舍入噪声
    // ε≈1.2e-7 会淹没任何小于它的 ftol_rel 阈值）。
    double cost = std::numeric_limits<double>::infinity();
    double cost_true = std::numeric_limits<double>::infinity();
    double cost_zero = std::numeric_limits<double>::infinity();
    float wavefront_rms = 0.0f;
    bool ok = false;
    // 若 final cost 比 cost(true) 低超过 1%，说明正向模型与反演变量集合
    // 不一致，反演结果是伪解。留 1% 余量是因为噪声数据上多拟合 3 个参数
    // 本来就会让代价略微下降。该诊断来自原始项目，保留并做成显式字段。
    bool pseudo_solution = false;
    // 与 pseudo_solution 对称的方向（D3）：若 final cost 比 cost(true) 高
    // 超过 1%（且带绝对下限，见下），说明优化器没有落到真解附近（起点
    // 不足 / 粗搜预算被截断 / 触边）。此时系数误差主要由优化器解释，不能
    // 当作模型误差。
    bool underfit_solution = false;
    // WP4 P0-1：零代价基线。无噪声仿真里 cost(true) 本身就在 fp32 舍入底
    // （≈0），此时"final cost 高于 cost(true) 1%"没有意义——任何有限代价
    // 都会触发欠拟合误报（gpu_unit 红灯的根源）。abs_floor =
    // max(1e-12, 1e-6·cost_zero)：cost(true) 低于该地板时记 zero_baseline
    // = true，双向代价门（伪解/欠拟合）都关闭，只保留波前 RMS 等物理判据。
    bool zero_baseline = false;
    // WP4 事后物理判据②：终点梯度∞范数（中心差分，3 维共 ≤6 次评估）
    // ≤ 1e-3 时记 true。BOBYQA 无显式梯度，这是收敛质量的独立旁证；参考
    // 字段，不做硬门。
    bool gradient_stationary = false;
    // WP4 事后物理判据③的参考字段：final cost 换算的残差 RMS
    // （sqrt(cost / 总像素数)）与数据帧无源区估计的噪声底 RMS（方差传播，
    // 扣星点半径 5 px）。二者同量纲可直接比较；参考字段，不做硬门。
    float residual_rms = 0.0f;
    float noise_floor_rms = 0.0f;
    // WP4：精修终止原因。converged_combined = 组合判据 A+B（或等价的
    // nlopt 原生 ftol/xtol）触发；maxeval = 预算耗尽；forced = 其它强制
    // 停止（数值故障等）。多起点精修时记录产生 best_global 那一次的原因。
    std::string stop_reason;
    // 整个 solve() 期间调用正向模型的次数，用于性能/收敛分析。
    // （WP4 起包含终点梯度中心差分的 ≤6 次探针。）
    long long evaluations = 0;
};

// 反演实际拟合的 Zernike 槽位：2/6/7，即工程编号 Z4/Z8/Z9。
// app、测试、报告都从这里取，避免 "Z4/Z8/Z9" 散落在多个文件里。
const std::vector<int>& active_zernike_indices();

// 只拟合 Z4 / Z8 / Z9（数组下标 2 / 6 / 7）。
// 扩展项集合时修改 active_zernike_indices()，并同步 kNumZernike、
// 边界和正向模型的 Zernike 项集合。
class PhaseDiversitySolver {
public:
    PhaseDiversitySolver(const OpticalParams& params,
                         const StarField& stars,
                         const std::vector<float>& data_normalized,
                         const std::vector<float>& defocus,
                         const ZernikeCoeffs& truth,
                         SolveOptions options);
    ~PhaseDiversitySolver();

    PhaseDiversitySolver(const PhaseDiversitySolver&) = delete;
    PhaseDiversitySolver& operator=(const PhaseDiversitySolver&) = delete;

    // 代价函数：sum_frames sum_pixels (data - model)^2。
    // model 在 GPU 上生成并按帧归一化，不产生逐帧 D2H。
    // 返回 double：与 double 归约的内核/host 累加一致，避免在接口处
    // 再引入一次 fp32 舍入。
    double evaluate(const ZernikeCoeffs& coeffs);

    SolveResult solve();

private:
    OpticalParams params_;
    StarField stars_;
    std::vector<float> data_;
    std::vector<float> defocus_;
    ZernikeCoeffs truth_;
    SolveOptions options_;
    int n_frames_ = 0;
    int img_total_ = 0;

    class Impl;
    // 析构在 .cu 中出线定义（Impl 在那里才完整），unique_ptr 成员因此安全。
    std::unique_ptr<Impl> impl_;
};

}  // namespace telescope
