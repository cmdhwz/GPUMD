# AlAs/GaAs 双界面频谱示例

这是参数示意，不包含实际结构或训练好的 qNEP，也未声称已运行验证。以下命令需使用包含共享界面分析功能的 GPUMD 构建，先提供匹配的 `model.xyz`、`nep.txt` 并验证势、结构和单位。

假设正交、全周期盒子为 80 × 80 × 100 Å，沿 z 方向 0–50 Å 为 AlAs、50–100 Å 为 GaAs，物理界面在 z=0（周期接缝）及 50 Å。假设 `model.xyz` 的 grouping method 0 中热源组为 0（约 z=25 Å）、冷源组为 1（约 z=75 Å）、其余为 2；method 1 中材料标签分别为 0 和 1（两组均有原子），浴区原子也保留材料标签。材料标签不等于元素类型：示例假设 qNEP 类型 0 是 Al、类型 1 是 Ga，且各自选中范围的每个 bin 均有对应类型的非浴原子；务必按模型实际类型顺序、原子分布修改。两浴在周期盒中形成两条输运路径，各界面与热流的关系须分别确认。

在独立工作目录创建 `geometry.in`：

```text
axis z
bin_width_A 2.0
interfaces 2 0.0 50.0
sampling_planes 3 45.0 50.0 55.0
material_group 1
bath_groups 0 0 1
```

以下是固定步长的生产段示意；先独立平衡并确认达到稳态，在 `model.xyz` 保存并提供对应结构和速度后再使用；此生产段不重新初始化速度。`dump_interface_atoms` 在较长生产运行中可能占用大量内存，应先按下述方法估算，必要时单独进行较短、独立的采样运行。

```text
potential nep.txt
kspace ewald
time_step 1.0
ensemble heat_lan 300 100 50 0 1
interface_geometry geometry.in geom
compute_interface_profile 10 200 yes profile.out
compute_interface_dos 10 100 200 201 100 20 24 0 al_dos
compute_interface_dos 10 100 200 201 100 26 30 1 ga_dos
compute_interface_shc 10 100 200 201 100 1.0 flux
dump_interface_atoms 10 200 20 30 atoms
run 100000
```

因此四种输出均每 10 步采样、每 200 个样本为一个完整块（1 fs 步长下每块 2 ps）；检查实际 block 起止时间再配对。两个 DOS 的 `[20,24)` 和 `[26,30)` 分别是 z=40–48 Å 与 52–60 Å，原子输出 `[20,30)` 是 z=40–60 Å，均为固定初始 bin，不能用来跟踪跨 bin 原子。profile 和原子输出可保留尾块；DOS/SHC 丢弃不完整尾块。`geom_groups.dat` 可连接原子 ID、材料、类型和浴标签。若更换为续算的额外 `run`，须重新声明几何并使用新输出名；输出文件必须不存在，所有结果在正常结束的 post-run 才写入。

在排序后的采样面中 ID 0、1、2 分别对应 45、50、55 Å，ID 1 在物理界面中心。各面均沿全局 +z 定义正号；热源在 25 Å、冷源在 75 Å 的路径通常是 +z，可比较跨界面的 `2 - 0` 及各子区段的 `1 - 0`、`2 - 1`。这些差值是空间输运诊断，不能直接划分跨界面或同侧的模态散射通道。接缝附近另一条路径的流向相反，不能直接复用这一解释；以实际浴功率、平面通量和坐标核对。浴计数为 system-to-bath：加热通常使源计数下降、冷却使汇计数上升。qNEP 长程部分采用代码所述绕行约定，比较时保持相同原点和约定。

对于 10 fs 采样，Nyquist 角频率约 314 rad/ps，示例上限 100 rad/ps（约 15.92 THz），覆盖示意的 10–13 THz 高频段；201 点间隔为 0.5 rad/ps，且 `Δω × (Nc−1) × 0.01 ps ≈ 0.495 < π`。仍须检查输出的频率分辨率和截断标记，并按目标频段、采样长度收敛。qNEP 要求全周期静态正交大盒、无 DFTD3；检查真实截断半径 `rc`，每个周期方向满足 `rc + 2 × 1 Å < L/2`，z 方向更须满足 `< 0.4 Lz`，且实际位移不能超过 1 Å。这个位移阈值只是示意，必须先验证。SHC 历史缓存约 `24*N*Nc*(plane_count+1)` 字节；DOS 及全程缓存、原子快照另占 CPU/GPU 内存。运行前查看程序打印的估算，先做短测试；例如 N=100000 时单此 SHC 项约 960 MB。比较 PPPM 时需单独指定 `kspace pppm 0.5`，并验证网格收敛、Ewald 对照和能量平衡。

运行完成后，从仓库根目录调用工具（将路径替换为运行目录；质量须与所选类型实际质量一致）：

```sh
python tools/interface_spectra.py dos RUN/al_dos_vdos.out --type 0 --mass-amu 26.9815385 --band 1 3 > al_band.csv
python tools/interface_spectra.py dos RUN/ga_dos_vdos.out --type 1 --mass-amu 69.723 --band 1 3 > ga_low.csv
python tools/interface_spectra.py dos RUN/al_dos_vdos.out --type 0 --mass-amu 26.9815385 --band 10 13 > al_high.csv
python tools/interface_spectra.py dos RUN/ga_dos_vdos.out --type 1 --mass-amu 69.723 --band 10 13 > ga_high.csv
python tools/interface_spectra.py shc RUN/flux_shc_blocks.out --upstream 0 --downstream 2 --band 1 3 > flux_low.csv
python tools/interface_spectra.py shc RUN/flux_shc_blocks.out --upstream 0 --downstream 2 --band 10 13 > flux_high.csv
python tools/interface_spectra.py shc RUN/flux_shc_blocks.out --upstream 0 --downstream 1 --band 10 13 > flux_left_high.csv
python tools/interface_spectra.py shc RUN/flux_shc_blocks.out --upstream 1 --downstream 2 --band 10 13 > flux_right_high.csv
```

频段用 THz；DOS 输出每块每 bin、方向的原始谱积分及单方向动能等效温度，SHC 给每块平面频段积分和下游减上游。多频段分别运行，不能把某频段当作已识别的声子模。检查空 bin、负谱值、采样窗口、块相关性和统计误差。

纯 AlAs、纯 GaAs 可用相同温度、尺寸、势、时间步、采样及相应浴布局独立建立参考；另做对应温度和应变的平衡参考，区分界面效应与温度、应变、体相非平衡背景。匹配结构、截断及长程设置并重复种子，独立核对能量守恒与收敛；周期双界面、有限尺寸及两条路径均应纳入比较。

若进一步做 IFC3/IFC4 分解，先准备外部 `reference.npz`（此处未提供）：包含与 `RUN/atoms_atoms.out` 完全匹配的递增 atom_id、mass_amu、equilibrium_A、实数正交质量加权 eigenvectors、omega_rad_ps，以及至少一个完全展开对称的 ifc3/ifc4 表；`mode_side` 和 `mode_branch` 是每个模态由用户提供的定长字符串标签。工具要求完整等间隔帧和匹配的展开坐标参考，且不是通用复数模态投影。可运行：

```sh
python tools/interface_modal_power.py RUN/atoms_atoms.out reference.npz modal.out --channels channels.out --grouped grouped.out
```

这些文件是 signed time-mean 接收模态功率及按标签聚合的功率，不是事件统计。分析需要独立平衡参考结构、经过验证的 IFC2/3/4、原子映射和足够邻域，并在**同一帧**计算各阶力和速度投影：带符号的瞬时功率或其时间平均反映所定义分量的能量交换，不直接等于散射事件数、概率或寿命；交叉项、截断残差和模型误差也要报告。混合极化/界面局域态不能简单按体相模式归类。对非局域效应可改变界面间距、采样面距离和横向尺寸，比较单界面附近及远场，并采用纯材料、平衡及反向热流等对照；确认差异在独立块和重复运行中稳定后再解释。现有输出本身不计算 IFC 阶次、模式投影或散射事件。
