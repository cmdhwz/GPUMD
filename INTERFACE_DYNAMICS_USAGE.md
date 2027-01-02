# AlAs/GaAs 界面动力学

新增统计默认关闭。保留原有界面温度、DOS 和 SHC 的命令与表格。适用于固定正交盒、固定时间步、固定元素的经典 MD。薄层、局域场示例沿 z。单结构可在 NVE、恒容恒温或热浴阶段采样。原生和 WPE 的结构合批使用 `heat_lan` 阶段。使用新目录或未使用过的输出名，避免和已有数据冲突。

## 可运行的小体系示例

以测试脚本生成的 `4×4×16` 闪锌矿模型为例，晶格常数 5.66 Å。`model.xyz` 的第一套 group 以 1、2 标热浴，第二套区分材料。`nep.txt` 含 Al、Ga、As。生产算例应先建立稳态，再开启统计。下面的短块用于检查输出，不能用于拟合寿命。

`run.in`

```text
potential nep.txt
velocity 300 seed 112
time_step 1
ensemble nvt_lan 300 300 100
run 1500
ensemble heat_lan 300 100 20 1 2
interface_geometry geometry.in geo
compute_interface_profile 10 100 yes profile.out stress 1
compute_local_flux_series 10 4 22.64 67.92 31
compute_interface_dos 10 25 100 101 150 2 14 -1 dos interface_aligned 45.28 22.64 2.83 11.32
compute_interface_shc 10 25 100 101 150 1.5 com shc split_polarization 1
compute_slab_nmd 10 slabs q ref_file model.xyz output_u 1 flush_frames 37 prefix nm
dump_interface_slab 10 42 48 prefix micro flush_frames 3
run 2000
```

`geometry.in`

```text
axis z
bin_width_A 5.66
interfaces 1 45.28
material_group 1
bath_groups 0 1 2
```

`slabs` 和 `q` 分别为两个文本文件。区间左闭右开，允许独立选择重叠薄层。生产时建议避开热浴，用整数个晶胞和公度波矢。

```text
left 0 45.28
right 45.28 90.56
```

```text
units invA
# qx qy qz in inverse angstrom
0 0 0.138762926
0 0 -0.138762926
```

合批时在 `run.in` 首行加 `nvt_batch 2 . native`，WPE 可用 `nvt_batch 2 . wpe` 或省略后端选择。根目录放势文件及共享输入，`case0/`、`case1/` 各放自己的模型及几何文件。薄层、q、参考文件优先取 case 目录中的同名文件。每个 case 独立写出。合批可在 `ensemble heat_lan` 后、`interface_geometry` 前加 `nemd_output compact 1`，以二进制保存原有统计。新增文件的格式不随该开关变化。

含 `heat_lan` 的序列可显式选择 `wpe` 或 `native` 力后端；标准程序拒绝 `wpe`。WPE 程序默认对兼容的普通 NEP 使用 WPE，对异质结构或 qNEP 使用 native。显式 `wpe` 要求同批结构的盒、周期边界、原子数和类型顺序一致；否则请使用宽度 1 或 `native`。热浴和 SHC 观察器仍由 GPUMD 计算。单结构同一 run 内只写一条 `compute_slab_nmd`，需要多个薄层和 q 点时放在对应文件中。

## 采样与单位

```text
compute_slab_nmd interval slab_file qpoint_file [ref_file path] [output_u 0|1] [flush_frames N] [prefix name]
compute_interface_shc interval Nc block_samples num_omega max_omega_rad_ps max_displacement_A [com] prefix [split_polarization 0|1]
compute_interface_profile interval samples_per_block yes|no output_file [stress 0|1]
compute_local_flux_series interval n_bins z_min_A z_max_A [flush_frames]
compute_interface_dos interval Nc block_samples num_omega max_omega_rad_ps bin_lo bin_hi type_id prefix [interface_aligned z_if W dz_near dz_far]
dump_interface_slab interval z_min_A z_max_A [prefix name] [flush_frames N]
```

`interval` 是 MD 步数。每个二进制时间序列有 `<prefix>_meta.json` 和 `<prefix>_steps.bin`。步号为本 run 内从 interval 开始的 int64，时间为 `step × dt_fs`。数据为本机字节序、C 顺序，无帧头。`flush_frames` 默认 500，受剩余帧数和每路约 32 MiB 的设备缓冲限制。整批拷回后交给后台写线程，尾帧在最后一次采样提交。提交和持久化有时间差，异常中断后先核实文件长度。用新目录运行下一段。

| 数据 | 文件与维度 | 单位及换算 |
|---|---|---|
| 模态速度、位移 | `nm_v.bin`、`nm_u.bin`，float64，帧 × 层 × 元素 × q × 3 × 2 | √amu·Å/ps、√amu·Å。末维为实部和虚部 |
| 粗箱热流 | `local_flux_series.bin`，float64，帧 × 箱 × 2 | GW/m²，末维依次为 xy 和 z。已乘 JSON 的 `Wv_to_GW_m2` |
| 微轨迹 | `micro.bin`，float32，帧 × 所选原子 × 9 | xyz 为 Å，速度为 Å/ps，力为 eV/Å。内部速度乘 `1000/TIME_UNIT_CONVERSION` |
| 应力 | `interface_stress.out` | GPa，拉正压负，1 eV/Å³ 约为 160.218 GPa |
| 极化 | `shc_pol.out` | K 为 W/m²，S 为 W/m² 每 rad/ps。角频率除 2π 得 THz |

### P0 分层投影

每层每元素按固定参考位置筛选，按 `sqrt(m/N) exp(-i q·r0)` 加权。位移在周期方向做最小镜像。`ref_file` 读取 XYZ 或前四列为元素、x、y、z 的 extxyz，校验原子数和元素顺序。同元素原子互换无法从元素名识别。参考文件需与当前盒子、坐标原点一致。同元素质量须一致。省略时以该阶段起点为参考，`ref_mode=initial`，精确位移分析推荐无热扰动参考。`prefix` 默认 `slab_nmd`，`output_u` 默认 1，设 0 可将投影数据量减半。元素顺序、质量、分层计数及 Al/Ga 混装标记见 JSON，计数为零的通道跳过分析。

对 `cos(qz z − ωt)`，正 qz 投影保留 `exp(−iωt)`。时间变换采用正指数，脚本用 NumPy `ifft`。在这个约定下正频率给出沿 +z 的行波，负频率给出反向行波。实速度的 ±q 共轭，避免重复计数。要区分入射和反射还需结合界面位置、色散和群速度。确定分支 ν 和线宽需要一致相位的本征矢投影、足够长的时间窗以及谱峰拟合。

### P1a 跨面热流

`split_polarization 1` 在同一批跨面力和速度上独立累加总量、切向与法向贡献。对 z 界面即 xy 和 z。`com` 只影响位移保护。`Nc` 包括零延迟，`block_samples ≥ 2 Nc`。新增表列为 K/S、块、面、带符号延迟索引或频率索引、时间 ps 或角频率 rad/ps、切向、法向。S 和原 SHC 使用同一双边相关余弦变换与 Δt/π 因子。按角频率积分，换成 THz 作横坐标时谱密度需乘 2π。只处理完整块，在阶段结束写极化表。极化分解不等同于声子分支。启用时使用 FP64 非分片历史，不能设置 `GPUMD_SHC_TILE_ATOMS` 或 `GPUMD_SHC_GPUS`。

### P1b 应力和局域热流

`stress 1` 使用 profile 的几何箱和采样节奏，剔除固定及移动原子。输出块、箱、箱中心 Å、体积 Å³、原子数、样本数、xx、yy、zz。按 `−⟨Σ(mvα²+Wαα)⟩/V` 计算。温度去漂移选项 yes/no 不改变应力使用的原始速度。

`compute_local_flux_series` 在起始位置按等宽粗箱固定成员，包含范围内全部原子，建议排除两端热浴。按 GPUMD 维里排列取 7、8、2 分量，分别计算 `Wzx vx + Wzy vy` 与 `Wzz vz`，乘 `1.602176634e7/(TIME_UNIT_CONVERSION × V_A3)`。这是固体的势能传热项，不含对流。空间协方差使用每箱去均值后的等时总热流，按相同距离的箱对平均。跨不同材料平均前应确认所选区域可比。

### P1c 界面对齐 DOS

`bin_lo` 到 `bin_hi` 为原几何箱的左闭右开编号范围。以 `z_if` 为边界向两侧排箱，近区半宽 W、近远步长均为 Å，边缘按区域裁切。新编号从 0 开始，查 `dos_composition.out` 的上下界、总数、Al、Ga、As 数、纯度和 (Al+Ga)/As。纯度仅检查非空且 Al/Ga 不混装。计量比需单独查看。该表按几何参考统计全部原子，VACF 延续原有热浴、固定、移动和元素筛选。`type_id=-1` 选全部元素。实际热扰动或互混可能影响纯度，务必检查成分表。

文本模式保留 `dos_vacf.out` 的原始 Å²/ps² 和归一化相关、`dos_vdos.out` 的绝对谱，以及 `profile.out`、`shc_plane_flux.out`、`shc_shc_correlation.out`、`shc_shc_blocks.out`、`shc_shc.out`。各列单位见表头。按块分析用原始 VACF 及独立块谱。合批 compact 可用 `python tools/nemd_compact.py dos_vacf.bin dos_spectrum.txt` 和 `python tools/nemd_compact.py shc_shc.bin shc_spectrum.txt` 导出最终谱，逐块记录可用该脚本的 `read` 读取。

### P2 局部微轨迹

`prefix` 默认 `interface_slab`。按阶段初始 z 锁定范围内的原子，JSON 中 `atom_ids` 是 case 内从 0 开始的编号，另附元素、质量、初始位置。每帧占 `36 × 原子数` 字节。坐标未展开，长轨迹跨周期需离线处理。仅在有需要的短时段开启。

## 离线读取

在结果目录运行，脚本路径替换为源码中的实际路径。索引从 0 开始。单通道功率按双边频点求和等于时域均方值，若需每 THz 的密度再除以频率间隔。

```sh
python /path/to/tools/read_slab_nmd.py nm --mode 0 0 0 2 > signed_sed.txt
python /path/to/tools/read_slab_nmd.py local_flux_series --flux > covariance.txt
```

```python
import json
import numpy as np
from read_slab_nmd import read, sed, sed_all, spatial_flux  # 将源码 tools 加入 PYTHONPATH

m, steps, v = read("nm")
freq, power = sed(v[:, 0, 0, 0, 2], m["dt_fs"] * m["sample_interval"])
np.testing.assert_allclose(power.sum(), np.mean(abs(v[:, 0, 0, 0, 2])**2))
u = read("nm", "u")[2]  # output_u 1
meta, ticks, j = read("local_flux_series", "flux")
C = spatial_flux(j)
with open("micro_meta.json") as f:
    atoms = json.load(f)
t = np.memmap("micro_steps.bin", mode="r", dtype="int64")
traj = np.memmap("micro.bin", mode="r", dtype="float32").reshape(len(t), len(atoms["atom_ids"]), 9)
sigma = np.loadtxt("interface_stress.out", ndmin=2)
comp = np.loadtxt("dos_composition.out", ndmin=2)
pol = np.loadtxt("shc_pol.out", dtype=str, ndmin=2, skiprows=1)
K = pol[pol[:, 0] == "K", 1:].astype(float)
S = pol[pol[:, 0] == "S", 1:].astype(float)
```

`sed_all(v, sample_fs, channel_block=128)` 默认对每个通道使用完整时间序列，按通道分块控制 FFT 临时内存，频率间隔为 1000/(帧数 × 采样间隔_fs) THz；输出功率数组仍需完整内存。可显式指定 `chunk_frames` 对等长、不重叠时间段的功率取平均，频率间隔由该段长度决定；帧数不能整除时会报错，不会丢弃末尾数据。

性能测试采用关闭、开启、开启、关闭（ABBA）顺序，分别报告进程 wall、MD、post-run 和含 post-run 的总时间、两组平均及配对增量；15% 阈值比较含 post-run 的总时间。

[验证、性能与文件变更清单](tests/interface_dynamics/REPORT.md)


## 预平衡加速（`ensemble heat_profile` 与 `tools/pre_equilibrate_nemd.py`）

空间温度剖面控温只用于预平衡。CSVR 会改变速度和瞬时热流。切回 `ensemble heat_lan` 后，保留原子坐标与速度，重新确认热流、温度剖面和界面温跃稳定，再开始生产采样。

### 1. `ensemble heat_profile` 语法

```text
# 逐原子局域 Langevin（快速建立动能 + 势能梯度并阻尼纵波驻波）
ensemble heat_profile lan <tau_steps> file <profile_file> [axis x|y|z] [seed <int>] [init_vel 0|1] [remove_drift 0|1]
ensemble heat_profile lan <tau_steps> linear <z_lo> <T_lo> <z_hi> <T_hi> [jump <z_if> <T_if_lo> <T_if_hi>] [axis x|y|z] [seed <int>] [init_vel 0|1] [remove_drift 0|1]

# 局域 CSVR/BDP 速度重标（各向同性按箱缩放）
ensemble heat_profile csvr <tau_steps> file <profile_file> [axis x|y|z] [bins <int>] [seed <int>] [init_vel 0|1] [remove_drift 0|1]
ensemble heat_profile csvr <tau_steps> linear <z_lo> <T_lo> <z_hi> <T_hi> [jump <z_if> <T_if_lo> <T_if_hi>] [axis x|y|z] [bins <int>] [seed <int>] [remove_drift 0|1]
```

`<profile_file>` 支持 3 列分箱表 `z_lo z_hi T_target` 或 2 列分段线性节点 `z T_target`。分箱须按坐标顺序连续、无重叠；节点须非递减且有非零范围，同一坐标最多出现两次以表示温跃。温度必须为正。固定组速度在初始化时置零，移动组以 `move` 指定速度移动；两组均不参与控温。

`init_vel 1` 对 LAN 和 CSVR 的活动原子按局域目标温度初始化速度。LAN 默认在初始化时去除活动原子整体质心速度，显式 `remove_drift 0` 可关闭；LAN 的显式 `remove_drift` 要求 `init_vel 1`。CSVR 的 `remove_drift` 默认 0，设为 1 时初始化去除整体质心速度，并在各箱内相对各箱质心速度重标，保留各箱质心速度。CSVR 的空间分箱按阶段初始化时的原子位置固定。

### 2. `tools/pre_equilibrate_nemd.py` 工作流

```bash
# 1) 求解一维串联热阻网络并生成初始 T(z) 剖面及可选预应变坐标
python tools/pre_equilibrate_nemd.py init \
  --z-lo 5.66 --z-hi 175.46 --z-if 90.56 \
  --T-hot 360 --T-cold 240 --kappa-left 60 --kappa-right 45 --G-int 0.35 \
  --bins 32 --out profile_T.in --src-xyz model.xyz --dst-xyz model_prestrained.xyz

# 2) 短时自由 heat_lan 试跑后，根据实测 profile.out + local_flux_series 反推有效 (k_L, k_R, G_int) 并更新目标剖面
python tools/pre_equilibrate_nemd.py update \
  --profile profile.out --flux-prefix local_flux_series \
  --z-lo 16.98 --z-hi 164.14 --z-if 90.56 --T-hot 360 --T-cold 240 \
  --bins 32 --out profile_T_next.in

# 3) 定量稳态判据检查（局域热流平坦度 + 纵向应力空间标准差）
python tools/pre_equilibrate_nemd.py check --flux-prefix local_flux_series --profile profile.out --stress interface_stress.out --tol 0.05
```

`update` 需要至少五个能与后半段热流时间窗对齐的剖面块。热流、梯度或温跃无法分辨时，程序拒绝更新并保留原文件。`check` 仅提供热流时最多报告 `FLUX_ONLY_STEADY`。加上 `--profile` 会检查浴功率、温度和温跃，`--stress` 单独启用应力判据，默认容差为 0.1 GPa，可用 `--stress-tol-gpa` 调整。分块检查用于初筛，生产数据还应独立评估统计误差。
