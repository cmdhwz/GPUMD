import glob
import os

import matplotlib.pyplot as plt
import numpy as np

# K：动能对流；U：势能对流；W：位力。交叉项已包含两个时间顺序。
# W+U = WW + UU + UW；total 为六项之和。各轨迹等权平均。
HAC_PATTERN = "hac_terms_*.out"
OUTPUT_FILE = "thermal_conductivity_terms_averaged.out"
MAX_TIME = None                 # ps；None 使用全部时间
AVG_WINDOW_PS = 2.0             # 末端平均窗口，ps
CUMULATIVE_Y_LIM = None         # 例如 [-10, 30]；None 自动缩放

TIME_UNIT_CONVERSION = 10.18051
K_B = 8.617343e-5
KAPPA_UNIT_CONVERSION = 1.573769e5
BASE_TERMS = ("KK", "UU", "WW", "KU", "KW", "UW")
TERMS = BASE_TERMS + ("W+U", "total")
DIRECTIONS = ("x", "y", "z", "avg")
COLUMNS = "time_ps " + " ".join(f"{term}_{direction}" for term in BASE_TERMS for direction in DIRECTIONS[:3])


def load_file(path):
    metadata = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, _, value = line[1:].strip().partition(" ")
            if key in metadata:
                raise ValueError(f"{path}: 重复的头字段 {key}")
            metadata[key] = value.strip()
    required = {"hac_terms_version", "temperature_K", "volume_A3", "sample_dt_ps", "n_lags", "columns"}
    if not required.issubset(metadata) or metadata["hac_terms_version"] != "1":
        raise ValueError(f"{path}: 头字段缺失或版本不支持")
    if metadata["columns"] != COLUMNS:
        raise ValueError(f"{path}: 列定义不符合版本 1 格式")
    temperature = float(metadata["temperature_K"])
    volume = float(metadata["volume_A3"])
    dt = float(metadata["sample_dt_ps"])
    n_lags = int(metadata["n_lags"])
    if not np.isfinite([temperature, volume, dt]).all() or min(temperature, volume, dt) <= 0 or n_lags < 1:
        raise ValueError(f"{path}: 温度、体积、时间间隔或行数无效")
    data = np.loadtxt(path, ndmin=2)
    if data.shape != (n_lags, 19) or not np.isfinite(data).all():
        raise ValueError(f"{path}: 数据须为 {n_lags} 行 19 列有限数值")
    if not np.allclose(data[:, 0], np.arange(n_lags) * dt, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{path}: 时间轴与 sample_dt_ps 不符")
    return data, temperature, volume, dt


def derived(values):
    # shape: time, term, direction；交叉项已为双向之和。
    wu = values[:, 1] + values[:, 2] + values[:, 5]
    total = values.sum(axis=1)
    values = np.concatenate((values, wu[:, None], total[:, None]), axis=1)
    return np.concatenate((values, values.mean(axis=2, keepdims=True)), axis=2)


def plot_terms(time, values, ylabel, filename):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for direction, ax in enumerate(axes.flat):
        for term, label in enumerate(TERMS):
            ax.plot(time, values[:, term, direction], label=label,
                    linestyle="--" if label in ("KU", "KW", "UW") else "-",
                    color="#111111" if label == "total" else None,
                    linewidth=1.8 if label == "total" else 0.9)
        ax.set_title(DIRECTIONS[direction])
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        if ylabel.startswith("Running") and CUMULATIVE_Y_LIM is not None:
            ax.set_ylim(CUMULATIVE_Y_LIM)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main():
    files = sorted(p for p in glob.glob(HAC_PATTERN) if os.path.isfile(p))
    if not files:
        raise ValueError(f"没有找到匹配 {HAC_PATTERN} 的文件")
    if CUMULATIVE_Y_LIM is not None:
        bounds = np.asarray(CUMULATIVE_Y_LIM, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("CUMULATIVE_Y_LIM 应为 [下限, 上限] 或 None")
    reference = None
    total_hac = total_rtc = None
    metadata = []
    for path in files:
        data, temperature, volume, dt = load_file(path)
        metadata.append((path, temperature, volume))
        time = data[:, 0]
        if reference is None:
            reference = time.copy()
        elif not np.array_equal(reference, time):
            raise ValueError(f"{path}: 与其他轨迹的时间轴不一致")
        hac = data[:, 1:].reshape(-1, 6, 3)
        factor = (dt * 1000 / TIME_UNIT_CONVERSION) * 0.5 * KAPPA_UNIT_CONVERSION / (K_B * temperature**2 * volume)
        rtc = np.zeros_like(hac)
        rtc[1:] = np.cumsum((hac[:-1] + hac[1:]) * factor, axis=0)
        if total_hac is None:
            total_hac, total_rtc = hac.copy(), rtc
        else:
            total_hac += hac
            total_rtc += rtc
    if len({(temperature, volume) for _, temperature, volume in metadata}) > 1:
        print("注意：输入轨迹的 Tref 或体积不同；已按各轨迹独立归一化后等权平均。")
    for path, temperature, volume in metadata:
        print(f"  {path}: Tref={temperature:g} K, V={volume:g} Å³")
    hac = derived(total_hac / len(files))
    rtc = derived(total_rtc / len(files))
    if MAX_TIME is not None:
        if not np.isfinite(MAX_TIME) or MAX_TIME < 0:
            raise ValueError("MAX_TIME 必须为非负数或 None")
        keep = reference <= MAX_TIME
        if not keep.any():
            raise ValueError("MAX_TIME 小于首个时间")
        reference, hac, rtc = reference[keep], hac[keep], rtc[keep]
    if not np.isfinite(AVG_WINDOW_PS) or AVG_WINDOW_PS < 0:
        raise ValueError("AVG_WINDOW_PS 必须为非负数")
    window = reference >= reference[-1] - AVG_WINDOW_PS
    averages = rtc[window].mean(axis=0)
    labels = [f"{quantity}_{term}_{direction}" for quantity in ("HAC", "kappa") for term in TERMS for direction in DIRECTIONS]
    output = np.column_stack((reference, hac.reshape(len(reference), -1), rtc.reshape(len(reference), -1)))
    header = ("Equal-weight trajectory average; cross terms already contain both orders.\n"
              + "Inputs (file, Tref K, volume A^3):\n" + "\n".join(f"{p} {t:.12g} {v:.12g}" for p, t, v in metadata) + "\n"
              + f"Window: {reference[window][0]:.12g} to {reference[-1]:.12g} ps\n"
              + "Window kappa (W/mK), term x y z avg:\n"
              + "\n".join(f"{term} " + " ".join(f"{x:.12g}" for x in averages[i]) for i, term in enumerate(TERMS))
              + "\n" + " ".join(["time_ps"] + labels))
    np.savetxt(OUTPUT_FILE, output, header=header, fmt="%.15e")
    plot_terms(reference, hac, "HAC (eV³/amu)", "hac_terms_components.png")
    plot_terms(reference, rtc, "Running kappa (W/mK)", "kappa_terms_components.png")
    print(f"已平均 {len(files)} 条轨迹；结果写入 {OUTPUT_FILE}")
    for term, vals in zip(TERMS, averages):
        print(f"{term:>5}: x={vals[0]:.6g}, y={vals[1]:.6g}, z={vals[2]:.6g}, avg={vals[3]:.6g} W/mK")


if __name__ == "__main__":
    main()
