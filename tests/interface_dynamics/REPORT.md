# 界面动力学本机验收

在 `GPUMD-codex-nve-hac-batch` 的 `codex/nve-hac-batch` 工作树验证。HEAD 为 `853ace5`。原有工作区含未提交的界面和合批实现，旧版对照为本次修改前的工作区快照编译物。下文数字是特定输入的一次实测，不能外推至生产轨迹。

## 1　编译与旧输入

本机 WSL，RTX 3060 Laptop 6 GB，CUDA sm_86，NetCDF 开启。使用 `pack/AlAs_GaAs_nemd_iter04/nep.txt` 的三元素 NEP4。原生 `gpumd` 与 `makefile_wpe` 的 `gpumd-wpe` 编译成功。WPE 构建在隔离目录使用与本机动态库配套的头文件。新代码未发现编译警告。原有 `run.cu` 的 `same_type` 等未使用变量或函数警告仍在，整仓未达到零警告。

原有命令不加任何新参数，4×4×16、2048 原子、NVE 1000 步。两次旧程序和一次新程序使用相同初速度种子。7 份文件的注释表头、行列及有限值位置通过检查。按全表 max |Δ| / max |旧值| 计算，包含索引列。这是数值回归检查，不能视为每个小量的逐元素相对误差。

| 旧输出 | 行 × 列 | 新旧差 | 旧版重复差 |
|---|---:|---:|---:|
| shc_shc_correlation.out | 49 × 6 | 6.03e-7 | 2.96e-7 |
| shc_plane_flux.out | 100 × 7 | 4.73e-6 | 3.97e-6 |
| shc_shc_blocks.out | 101 × 11 | 7.61e-6 | 2.23e-6 |
| shc_shc.out | 101 × 18 | 7.61e-6 | 2.23e-6 |
| dos_vacf.out | 900 × 12 | 1.06e-8 | 8.34e-9 |
| dos_vdos.out | 3636 × 13 | 8.66e-9 | 6.30e-9 |
| profile.out | 16 × 19 | 1.23e-8 | 1.10e-8 |

## 2　能量均分和双边谱

纯 AlAs，4×4×16，晶格常数 5.66 Å。1 fs 步长，300 K Langevin 预热 1.5 ps，再 NVE 6 ps，每 10 步采样。每层厚 45.28 Å。种子 112 的平均温度 304.233 K，按每层、元素和笛卡尔分量独立导出的实空间温度范围 294.17–314.58 K。600 帧双边 Parseval 最大绝对差 8.53e-13，相对容差 1e-12 通过。

用 112–119 共 8 个初速度种子复测。对每个层、元素、方向的模态均方值，用同轨迹每 100 步导出的实空间质量加权均方速度归一，再平均。标准误按种子估计。

| qz / (2π/L) | 均方比 | 标准误 | 正负频功率比 |
|---:|---:|---:|---:|
| 1 | 1.0584 | 0.0649 | 0.9786 |
| 2 | 1.0418 | 0.0698 | 0.9383 |
| 3 | 0.9869 | 0.0513 | 0.8897 |
| 4 | 0.9652 | 0.0482 | 0.8492 |
| 5 | 0.9720 | 0.0740 | 0.9500 |
| 6 | 1.0267 | 0.0569 | 1.0219 |

均方比总平均 1.00849。去掉 DC 和 Nyquist 后，正负频总功率比 0.93763，配对差距零 0.87 个标准误。合并后最强对称峰在 ±3.0 THz，正负峰比 0.95949。短时单轨迹可有明显不对称，尚不能据此定量判断反射率。

## 3　解析行波

64 个等间距位置，64 个时间点。在正 qz 上对 `cos(qz z ∓ ωt)` 施加负空间相位，再用正时间指数变换。两次峰位依次为 +7.0 和 −7.0 THz，符号均正确。

## 4　极化恒等式

平面在 33.96、45.28、56.60 Å。两块，每块 100 帧，Nc=25，时间间隔 10 fs。GPU 总和与两个分量独立累加。294 组正负延迟记录的 max |Kxy + Kz − Ktot| / max |Ktot| 为 **6.86e-16**。606 组频率记录对照原分块谱，相对残差 3.13e-12，含文本舍入。两条路径均核对块号与平面编号。

## 5　应力、局域热流和功率

纯 AlAs 的近零压固定盒用 5.6641 Å，依据 5.66 Å 的预跑压力选择。预热 1.5 ps，再采 5 ps。体积平均应力 xx、yy、zz 为 +0.01571、+0.01004、+0.01239 GPa。16 个箱各分量时间均值最大绝对值 0.02914 GPa。全盒应力与 thermo 压力相加的最大绝对值 2.24e-14 GPa。

功率核对使用 z 开放、横向周期、固定两端晶胞的 AlAs/GaAs，避免周期边界另一路输运。300 K，热浴 ±60 K，预驱动 20 ps，采样 60 ps。下表按 12 个连续的 5 ps 块估计标准误，块间相关可能使误差偏小。热浴功率按累计能量的分块增量除以时间和截面积，正方向取热源到冷源。

| 观测量 | 平均 GW/m² | 分块标准误 GW/m² |
|---|---:|---:|
| 粗箱 0 | 25.754 | 1.440 |
| 粗箱 1 | 24.549 | 1.632 |
| 粗箱 2 | 24.979 | 1.101 |
| 粗箱 3 | 24.966 | 1.452 |
| 跨界面 SHC 零延迟热流 | 24.383 | 1.562 |
| 热端注入 | 26.123 | 2.984 |
| 冷端接收 | 25.224 | 2.040 |

四箱平均 25.062 GW/m²。逐块配对后，分别减去跨面、热端、冷端的结果为 +0.679 ± 0.712、−1.061 ± 2.953、−0.162 ± 1.778 GW/m²。三个差均小于一个标准误。对累计功做全程直线拟合得到热端 26.632、冷端 25.490 GW/m²。该开放构型只有一条传热通路。空间协方差的分块读取结果与 NumPy 全矩阵对照一致。

## 6　对齐分箱与成本

平整参考模型的 [11.32,79.24) Å 窗口，界面 45.28 Å，近场半宽 22.64 Å，近远步长 2.83 和 11.32 Å。18 箱中混装为 0，(Al+Ga)/As 最小和最大均为 1。独立输出两个 VACF 块，保留原始零延迟幅值。该理想模型结果不代表热扰动后的参考结构一定纯净。

8×8×177、90,624 原子，固定盒合成体系，原生单卡，每次 1000 步，1 fs，采样间隔 10 步。基线保留旧 profile、均匀 DOS 和单面 SHC。开启时使用 4 个 100 Å 层、60 个 q、速度和位移、32 个粗箱、应力、对齐 DOS、极化 SHC。两组 Nc=25、每块 100 帧。交错顺序关、开、开、关。下表取 GPUMD 本段计时，括号外为 ms/步，括号内为进程启动到退出秒数。

| 轮次 | 关 | 开 | 开 | 关 | 平均步时增幅 |
|---|---:|---:|---:|---:|---:|
| 初测 | 27.557 (28.76) | 30.172 (31.20) | 29.082 (30.41) | 26.545 (27.75) | +9.52% |
| 增加独立总量累加后 | 23.898 (25.05) | 26.065 (27.18) | 25.575 (26.70) | 25.890 (27.30) | +3.72% |

两轮都在目标范围。轮间波动明显，不能把增幅变化归因于某一项代码优化。对齐模式改变了 DOS 箱数，表中为整套配置的净成本。测试未计入可选微轨迹。没有测试 45 万原子、长相关窗、多卡、800 K 或实际 300–500 nm 生产轨迹。

## 补充核对

- 微轨迹 128 个原子、5 帧，缓冲 3 帧，核查尾帧。用独立双精度原子输出重算坐标、速度、力、Al 首个 q 的速度与位移投影和 4 箱两路热流。微轨迹容差 1e-6、投影 1e-5、热流绝对容差 1e-7。全原子导出仅用于小体系验证。
- 原始验收时，原生和 WPE 可执行文件均通过双 case、1000 步、文本和 compact 两种输出，核对每个 case 的各路文件和极化数值；当时 heat 合批强制使用原生批量力。另用原生和 Wisevolve 1.0.0 单结构运行使用说明示例，均读出 200 帧、98 行 K 和 202 行 S。未验证两个引擎的逐步数值等价。
- 原始验收的两种构建均使用普通 NEP4，未验证带电模型的极化路径、HIP 及多 GPU 分片。新增极化模式要求不分片的历史缓冲。

## 本轮后端复查

WPE 构建的普通 NEP4 双 case、1000 步，默认和显式 `wpe` 的文本及 compact 均通过；`batch_diagnostics.out` 中独立 WPE 首步力、势能、原子维里最大绝对差分别为 2.61e-7 eV/Å、3.81e-6 eV、5.96e-7 eV。显式 `native`、异盒显式 `wpe` 拒绝和标准程序拒绝 `wpe` 的短检查均通过。上面的性能数据属于旧版原生路径，不代表 WPE 性能。

qNEP charge1、81 原子，关闭交叉验证，NVT 2 步接 heat 4 步，宽度 1 与 2 的局域热流、应力、浴功最大绝对差分别小于 5e-8 GW/m²、4e-8 GPa、2e-8 eV。另以默认 PPPM 和 SHC 跑双 case、8 步，宽度 1 与 2 的面热流 max|差|/max|单宽| 分别为 2.89e-8、2.12e-7。这些均为一次短测。

再次编译复测时，qNEP 两种批宽下局域热流、应力和热浴功最大差分别为 3.41e-7 GW/m² 以内、2.91e-8 GPa 以内和约 1e-8 eV。普通 NEP 三轨迹使用四个队列槽位，续算按 2+1 运行，各 case 的热浴记录从 4 行增加到 6 行。

本轮修正了 `src/force/nep_charge.cu` 的局域能量和维里需求判断。在 81 原子水模型上，将 `dump_xyz` 的 `potential` 与 `potential virial` 输出对照，首帧单原子势能最大差由 0.083132 eV 降至本次实测的 0。扩展了 `check.py`，并新增 `qnep_heat.py`。

## 复现

在空白临时目录运行。`repo`、`exe`、`wpe`、`model` 设为绝对路径，Python 环境需有 NumPy。旧程序放在 `exe` 所在目录的上一级，命名 `baseline`。每项使用独立目录。`extended` 包含短测应力和延长的功率核对，`p1b` 可用于先做短测。测速时关闭其他 GPU 任务。

```sh
set -e
for stage in p0 ensemble p1a p1b extended p1c p2 legacy batch perf wpe
do
    mkdir "$stage"
    binary="$exe"
    if [ "$stage" = wpe ]; then binary="$wpe"; fi
    (cd "$stage" && python -B "$repo/tests/interface_dynamics/check.py" "$binary" "$model" "$stage")
done
```

qNEP 短测使用 `python -B "$repo/tests/interface_dynamics/qnep_heat.py" "$exe" "$wpe"`；脚本在临时目录保留输出与日志。

## 文件变更

| 路径 | 职责 |
|---|---|
| `src/main_gpumd/main.cu` | 合批语法检查、输出名冲突检查 |
| `src/main_gpumd/run.cu` | 阶段条件、采样步请求维里、批量调度 |
| `src/measure/measure.cu` | 单结构命令注册和 profile 扩展 |
| `src/measure/slab_dynamics.cuh`、`src/measure/slab_dynamics.cu` | P0、P1b、P2 的校验、固定索引、GPU 归约及缓冲写出 |
| `src/measure/interface_shc.cuh`、`src/measure/interface_shc.cu` | P1a 的极化相关、正负延迟、谱与输出 |
| `src/measure/interface_dos.cuh`、`src/measure/interface_dos.cu` | P1c 的非等宽边界、成分表和分箱映射 |
| `src/measure/batch_heat.cuh`、`src/measure/batch_heat.cu` | 各 case 的原子偏移、全局步幅和独立采样 |
| `tools/read_slab_nmd.py` | 内存映射、双边谱和分块空间协方差 |
| `tests/interface_dynamics/check.py` | 算例生成、独立数值核对和性能脚本 |
| `tests/interface_dynamics/qnep_heat.py` | qNEP 热浴及局域观测量短测 |
| `INTERFACE_DYNAMICS_USAGE.md`、`tests/interface_dynamics/REPORT.md` | 使用说明和本报告 |

沿用本分支 Action 生命周期与 CompactWriter。构建系统自动收集 measure 目录的 CUDA 文件。未更改势函数内核、积分器或构建规则。


## 架构优化与预平衡加速复测（修复前记录）

下列邻居表跳检方案已撤销。旧版 3.88% 只计 MD 主循环，旧版 CSVR 测试重新初始化了速度。修复后原生版在同一 90,624 原子 ABBA 算例上，含后处理的每步平均耗时从 24.199 ms 增至 24.668 ms（+1.94%），进程墙钟均值从 25.160 s 增至 25.727 s（+2.25%）。同期 WPE 编译占用 CPU。两次配对开销为 0.17% 和 3.79%，仅适用于这组短测。连续 LAN、CSVR、heat_lan 的阶段边界检查通过，短试跑未达到稳态。

完成以下优化与新增功能并重新编译（CUDA sm_86，NetCDF 开启，新文件无新增编译警告）：

- **分析流水线**：`Measure` 与 `BatchHeatOutput` 共享单个 `CompactWriter` 与低优先级 `stats_stream`；`slab_dynamics.cu` 改为双缓冲锁页内存异步 D2H、SoA 布局、跳过空桶、多帧批量 FP64 DGEMM（超 512 MiB 自动 32 MiB `Q`-tile 复算）、Split-K warp-shuffle `local_fields`、`snprintf` 应力格式化以及共享内存合并写 `gather_slab`；单轨 `ComputeInterfaceSHC` 接入 `NEP::arm_batch_plane_flux` 主力核融合，`InterfaceSHCGemm` 支持 `split_polarization 1` 且门槛降至 `Nc >= 16`；单轨 `ComputeInterfaceDOS` 将 `gpu_interface_vdos` 移至 `post_run`；`tools/read_slab_nmd.py` 改为单遍分块协方差并新增 `sed_all`。
- **核心 NEP / NEMD 引擎**：新增 `Box::virial_mode`（`0` 无 / `1` 对角+z 行 `[0,1,2,7,8]` / `2` 全量），在仅需应力或局域热流的采样步跳过 4/9 维里 `atomicAdd`；`compact_angular_force` 对中心原子改为共享内存 4-warp 归约后再单次 `atomicAdd`；`Neighbor::check_atom_distance` 增加自适应安全步幅跳过（基于 `max_d2` 与 0.015 Å/步下界，最多跳过 4 步）。
- **预平衡加速**：新增 `ensemble heat_profile lan|csvr`（支持 `file` / `linear` / `jump`）及 `tools/pre_equilibrate_nemd.py`（`init` / `update` / `check`，含长度守恒一维预应变坐标生成）。

### 复测结果

- `p0`：Parseval 最大绝对残差 `8.526512829121202e-13`，行波峰位 `+7.0 / -7.0 THz`。
- `p1a`：极化相对残差 `3.5402269500413983e-16`，频谱相对残差 `3.314652977268224e-12`。
- `p1b`：平均应力 `[0.01570881, 0.01003635, 0.0123882]` GPa，最大箱均值 `0.0291416` GPa，应力+压强残差 `4.23e-15` GPa。
- `p1c`：18 箱，0 混装，计量比 `1.0:1.0`。
- `p2`：微轨迹 128 原子 × 5 帧与离线 NMD/flux 逐帧核对通过。
- `batch`：原生双 case 文本与 compact 均通过，标准程序拒绝 `wpe` 通过。
- `perf`（8×8×177，90,624 原子，1000 步，每 10 步采样）：OFF `25.5671 / 26.2319 ms/step`（均 `25.900 ms/step`），ON `26.0095 / 27.7996 ms/step`（均 `26.905 ms/step`），净 P0+P1 额外开销 **+3.88%**。
- `test_pre_eq.py`：
  - `heat_profile lan`：`left_T = 355.7 K`, `right_T = 242.7 K`，固定原子最大位移 `0.000e+00 A`。
  - `heat_profile csvr`：`left_T = 293.0 K`, `right_T = 236.7 K`，通过。
