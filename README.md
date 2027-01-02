<div align="left">
<img src="./logo/logo-main-arctic.png" alt="GPUMD logo" width="25%" />
</div>

# GPUMD

**Graphics Processing Units Molecular Dynamics**

GPUMD is a high-performance, general-purpose molecular dynamics package implemented on GPUs. It supports empirical interatomic potentials and neuroevolution potentials (NEPs), and provides tools for training NEP models and using them in atomistic simulations.

[User manual](https://gpumd.org/) · [Development manual](https://gpumd.org/dev/) · [Examples](https://github.com/brucefan1983/GPUMD/blob/master/examples/README.md) · [Tutorials](https://github.com/brucefan1983/GPUMD-Tutorials) · [Tools](https://github.com/brucefan1983/GPUMD/blob/master/tools/readme.md) · [Citations](#citations)

## 本分支中文使用说明（codex/nve-hac-batch）

本分支在 GPUMD 基础上增加了单 GPU 多条独立轨迹合批（batch）计算，包括经典 NVT/NPT、NVE–Green–Kubo、HNEMD 三方向热输运、PIMD，以及质子换氧统计。合批并不是把不同结构拼成一个物理体系；各轨迹独立积分和输出。普通 GPUMD 使用原生力计算，WPE 版本还可利用兼容的 WPE 队列。

### 1. 下载与编译

```bash
git clone -b codex/nve-hac-batch https://github.com/cmdhwz/GPUMD.git
cd GPUMD/src
make -j4 CUDA_ARCH="-arch=sm_89"
```

按实际 GPU 修改架构（例如 A800 为 sm_80、RTX 5000 Ada 为 sm_89），确保 CUDA 与编译器兼容。若已有 WPE SDK、接口源码及动态库，可另行编译：

```bash
make -j4 -f makefile_wpe WPE_ROOT=/path/to/wpe WPE_SO_ROOT=/path/to/wpe.so CUDA_ARCH="-arch=sm_89"
```

可选 `USE_NETCDF=1` 开启 NetCDF 输出（需要 NetCDF-C）。在计算目录中调用相应的 `gpumd` 或 `gpumd-wpe`；WPE 库不包含在本仓库中。

### 2. 多轨迹目录组织

以下目录结构适用于 NVT、NPT、PIMD 和多结构 HNEMD。根目录仅需一个 `run.in`；每个子目录放自己的 `model.xyz`。

```text
work/
├── run.in
├── nep.txt
├── case_01/model.xyz
├── case_02/model.xyz
└── case_03/model.xyz
```

Batch 命令的数字是每批最多同时计算的结构数，不是总结构数；程序依次处理全部匹配的结构。小于批宽的最后一批也会计算。同一次调用使用共同的势文件。下列示例参数仅为格式示范，应根据体系和 GPU 显存调整。步长单位 fs，温度 K，压强 GPa。

### 3. 经典 NVT batch

```text
nvt_batch 16 .
potential nep.txt
time_step 0.5
ensemble nvt_lan 300 300 100
batch_temperature case_01 150 150
batch_temperature case_02 300 300
dump_thermo 1000
dump_xyz 10000 trajectory.xyz velocity
dump_restart 100000
run 600000
```

未单独设置温度的结构使用 ensemble 默认值。各自的 thermo.out、trajectory.xyz 和 restart.xyz 保存在各计算子目录。固定温度时删除 batch_temperature 行即可。若从各子目录续算，先备份 model.xyz，再将各自 restart.xyz 复制为 model.xyz。保留输入中的速度即可继续相空间状态，但新进程的随机流不一定与原轨迹连续。

若输入是一个包含多帧的 XYZ 文件（例如根目录的 restart.xyz），使用 `nvt_batch 16 restart.xyz`；结果在 `restart.xyz.frames/frame_000001/` 等目录。这里不是逐子目录读取 restart.xyz。

### 4. NPT → NVT batch（各结构独立压强和温度）

```text
npt_batch 16 .
potential nep.txt
time_step 0.5
ensemble npt_scr 300 300 100 30 100 1000
npt_pressure case_01 25 25
npt_pressure case_02 38 38
batch_temperature case_02 350 350
dump_thermo 1000
dump_restart 100000
run 200000

ensemble nvt_lan 300 300 100
batch_temperature case_02 350 350
dump_thermo 1000
dump_restart 100000
run 600000
```

NPT 阶段各晶胞独立变化，NVT 使用各自 NPT 结束后的晶胞。每段 run 的温度、压强覆盖项需重新配置。正交胞各向异性示例：`ensemble npt_scr 300 300 100 30 30 30 100 100 100 1000`；三斜胞六分量顺序为 xx、yy、zz、yz、xz、xy。详细格式见 [npt_batch](doc/gpumd/input_parameters/npt_batch.rst) 和 [nvt_batch](doc/gpumd/input_parameters/nvt_batch.rst)。

### 5. NVE batch：经典 EMD / Green–Kubo

先从平衡轨迹中保存含速度的多个独立初态，例如 restart_backups 目录中的 XYZ 文件。每个计算批次内要求相同晶胞、原子数、元素顺序和质量等。

```text
nve_batch 16 restart_backups 300 native
potential nep.txt
time_step 0.2
ensemble nve
compute_hac 10 5000 1
hac_terms on
run 150000
```

第三个参数 300 是 HAC 归一化的参考温度；qNEP charge1/charge2（含 ZBL）的多轨迹默认使用 native，WPE 编译版可显式选择 wpe，此时各轨迹使用独立实例。qNEP NVE 按原子数、晶胞、周期边界和元素顺序自动分组，每组仍检查质量、电荷、速度和分组信息。compute_hac 的参数依次为采样步间隔、关联点数、输出间隔。各轨迹写出 hac_step_*.out 或 hac_file_*.out，hac_terms on 另存动能、势能、维里热流的自关联和交叉关联项；需要对独立轨迹统计平均并检查积分收敛。输出同名文件会被覆盖。详见 [nve_batch](doc/gpumd/input_parameters/nve_batch.rst) 和 [compute_hac](doc/gpumd/input_parameters/compute_hac.rst)。

### 6. HNEMD batch：每个结构同时计算 x、y、z

```text
hnemd_batch 2 . wpe
potential nep.txt
time_step 0.2
ensemble nvt_lan 300 300 200
dump_thermo 1000
run 200000

ensemble nvt_nhc 300 300 500
compute_hnemd 1000 0.0005 0 0
compute_shc 4 1000 0 800 750
run 1000000
```

上例每批最多 2 个结构，预平衡后为每个结构生成 3 条独立驱动轨迹（最多 6 条），分别使用 +x、+y、+z 的等强度外场。预热必须使用 nvt_lan，生产必须使用恒温 nvt_nhc；不要将三个非零外场写在同一行。每个 case 内独立输出方向热导率与可选 SHC 文件。若每个结构只需一个方向，改为 `hnemd_batch 2 . single wpe`，用 compute_hnemd 指定方向，或用 `batch_hnemd case_02 1000 0 0.0005 0` 单独指定。普通 GPUMD 使用 native，WPE 模式需相应可执行文件。外场应在所研究体系的线性响应范围内验证。详见 [compute_hnemd](doc/gpumd/input_parameters/compute_hnemd.rst)。

### 7. PIMD batch：NPT → NVT

```text
pimd_batch 2 .
potential nep.txt
pimd_beads case_02 16
time_step 0.2
ensemble pimd_scr 32 300 300 100 25 25 100 1000
npt_pressure case_02 35 35
dump_thermo 1000
dump_pimd_restart 100000
run 250000

ensemble pimd 32 300 300 100
dump_thermo 1000
dump_pimd_restart 100000 restart_backups
run 800000
```

同一批可使用不同珠数（2–128 的偶数）；pimd_beads 覆盖项贯穿所有阶段。若仅做不控压 PIMD，保留固定晶胞 ensemble pimd 段即可，该段可用 batch_temperature 分别设温，压力控制阶段不支持此项。dump_xyz 输出质心，dump_beads 可输出各珠，dump_pimd_restart 保存完整环聚合物状态而非仅质心；从各 case 的 restart_beads.xyz 开始新方案用 `read_pimd_restart restart_beads.xyz`，按原方案断点续算用 `read_pimd_restart restart_beads.xyz continue`，保持原 case 名与检查点对应。详见 [pimd_batch](doc/gpumd/input_parameters/pimd_batch.rst)。

原生和 WPE 均可用 `USE_NETCDF=1` 编译，需支持 NetCDF-4 的 NetCDF-C。原生版切换构建选项时先清理旧目标文件。单结构和批量都支持以下写法，每段选一种。

```text
dump_pimd_restart 4000 restart_backups
dump_pimd_restart 4000 restart_backups cdf
dump_pimd_restart 4000 - cdf
```

第一行保留原 XYZ 行为。第二行更新 `restart_beads.cdf` 并保存带累计步数的 CDF 备份。第三行只更新最新 CDF。格式必须写在第 4 列，单独写在第 3 列的 `cdf` 仍是目录名。CDF 对双精度珠坐标和速度做无损压缩，每个原子的元素、质量只保存一次。

单结构和 `pimd_batch` 均可从完整珠检查点直接启动 RPMD 或 TRPMD。保留匹配的 `model.xyz`，在第一段前指定 `read_pimd_restart restart_beads.cdf` 或 `read_pimd_restart restart_beads.xyz`，格式按内容识别。珠数须匹配。`ensemble rpmd 32` 使用各自的检查点温度，`ensemble rpmd 32 300` 显式指定 300 K，TRPMD 同理。旧文件缺少温度时须显式指定。显式温度不会重置速度。质子统计在该段的 `ensemble` 和 `run` 之间加入 `compute_proton_ring 1 pairs proton_pairs.dat`，各 case 独立读写。新方案的 `run` 给出追加步数。批量按原方案断点续算用 `read_pimd_restart restart_beads.cdf continue`。

### 8. 质子换氧统计

在经典 NVT/NPT batch 需要统计的 run 前加入，例如：

```text
compute_proton_hopping 50 1.15 0.10 100
```

参数为采样步间隔、最大 O–H 距离（Å）、最近两个氧距离的最小差（Å）、确认驻留时间（fs）。每个结构输出 proton_hopping.out（累计事件与频率）和 proton_events.out（换氧时间和原子编号）。每段 run 独立统计，阈值应根据体系验证。详细定义见 [npt_batch](doc/gpumd/input_parameters/npt_batch.rst#proton-hopping)。

可在命令末尾加入 `detail`，或加入 `detail geometry`。前者另写首次确认和逐 H 候选连续段，后者还写正式事件的起始及确认几何。需要固定正时间步；普通经典运行、结构批处理、独立 `nve_batch` 和原生单方向 `hnemd_batch` 均支持，PIMD 不支持。详细文件以实际采样步为时间主键，段头给出参数与旧事件文件的字节偏移标识，正常结束有段尾。可用 `python scripts/replay_proton_hopping.py case_A/proton_segments.out` 校验，加 `--dwell-fs 10` 可输出 10 fs 驻留时间的重放结果。候选段不能恢复更密采样或改变几何阈值，几何仅记录原判据下正式事件。

可选的 `restrain_oh O H 1.15 15625 4 1000 1.25` 对初始固定配对施加四次软墙；它不会保证零换氧，系数仅为示例，需针对体系验证。绑定跨同次运行的各段及 HNEMD 预热交接保持，重启后重新建立；墙势能已计入势能。日志采样可能漏掉步间最大距离，需要逐步检查时将间隔设为 1。绑定后不支持 MC 类型交换，启用时不支持 PIMD。语法与日志位置见 [restrain_oh](doc/gpumd/input_parameters/restrain_oh.rst)。

**注意：** 所有 batch 功能均为单 GPU 计算；不同进程可通过 CUDA_VISIBLE_DEVICES 分配至不同 GPU。普通 GPUMD 与 GPUMD-WPE 的后端支持范围不同，WPE 不兼容的批次可能回退至原生 NEP。建议先用小结构、少步数核对输入、能量和独立输出，再提交长时间计算。原始 GPUMD 英文文档与引用要求保留如下。

## Programs

| Executable | Purpose | Main input files |
| --- | --- | --- |
| `gpumd` | Molecular dynamics simulations and static calculations with empirical or NEP models. | `run.in`, `model.xyz`, and the specified potential files. |
| `nep` | Training and prediction with NEP models. | `nep.in` and datasets such as `train.xyz`. |

Applications include heat transport, thermodynamic and mechanical properties, lattice dynamics, shock compression, path-integral molecular dynamics, and coarse-grained simulations. See the [manual](https://gpumd.org/dev/) for supported methods and the [citation guide](#citations) for the corresponding publications.

## Quick start

### Prerequisites

For the NVIDIA/CUDA build, you need a CUDA-capable NVIDIA GPU, a compatible NVIDIA driver and CUDA toolkit, a supported host C++ compiler, and GNU Make. Ensure that `nvcc` is available in your command search path. Linux builds use GCC; native Windows builds use MSVC and a compatible version of Make. The shell commands below use Unix syntax.

The GPU architecture, CUDA toolkit, and host compiler must be compatible with one another. Consult the [installation guide](https://gpumd.org/dev/installation.html) for platform-specific instructions and optional build features.

### Compile

Download the source and enter the source directory:

```bash
git clone https://github.com/brucefan1983/GPUMD.git
cd GPUMD/src
```

Before compiling, set `CUDA_ARCH` in [src/makefile](src/makefile) to match your GPU and CUDA toolkit. Then build:

```bash
make
```

This generates `gpumd` and `nep` in `src/`.

Instead of editing the makefile, you can override the architecture on the command line. For example, the following command targets a GPU with compute capability **8.9**:

```bash
make CUDA_ARCH="-arch=sm_89"
```

Replace `sm_89` with the target appropriate for your GPU; see [NVIDIA's compute-capability table](https://developer.nvidia.com/cuda/gpus). After changing the architecture, toolkit, or compiler flags, run `make clean` before rebuilding. Add a bounded parallel option such as `-j4` to compile several files concurrently.

**CUDA compatibility:** the makefile currently defaults to `sm_60`. CUDA 13.0 removed offline compilation and library support for Maxwell, Pascal, and Volta GPUs, so this default cannot be used with CUDA 13.x. Set a supported target for a newer GPU, or use a compatible older toolkit for older hardware. See the [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures).

For the CMake build, AMD GPUs through ROCm/HIP, and optional interfaces, follow the [installation guide](https://gpumd.org/dev/installation.html).

### Run a molecular dynamics example

From the repository root (`GPUMD/`), run:

```bash
(cd examples/gpumd_dynamic && ../../src/gpumd)
```

The executable reads `run.in` and `model.xyz` in the working directory. This example uses the supplied model at `examples/nep_train/nep.txt`; keep the example directory structure intact, or update the potential path in `run.in`.

### Train or evaluate a NEP model

From the repository root, run the PbTe training example:

```bash
(cd examples/nep_train && ../../src/nep)
```

To evaluate the dataset in the separate prediction example:

```bash
(cd examples/nep_prediction && ../../src/nep)
```

These examples read their own `nep.in` files. Input formats, training options, and outputs are described in the [NEP manual](https://gpumd.org/dev/nep/index.html). Calculations write results into their working directories; save previous results before rerunning an example.

See [examples/README.md](https://github.com/brucefan1983/GPUMD/blob/master/examples/README.md) for additional examples. GPU selection and multi-GPU execution are described in the [installation guide](https://gpumd.org/dev/installation.html).

## Documentation and tutorials

| Resource | What it provides |
| --- | --- |
| [Released-version manual](https://gpumd.org/) | Documentation for the latest released version. |
| [Development manual](https://gpumd.org/dev/) | Documentation for the development version; use this when working with `master`. |
| [GPUMD-Tutorials](https://github.com/brucefan1983/GPUMD-Tutorials) | Worked examples of GPUMD applications and related tools. |
| [Colab tutorial](https://colab.research.google.com/drive/1QnXAveZgzwut4Mvldsw-r2I0EWIsj1KA?usp=sharing) | A PbTe workflow covering NEP construction and atomistic simulations in Google Colab. |
| [Developer guide](developer/) | Guidance for working on the GPUMD source code. |

## Potentials and datasets

Published NEP models and their associated training and testing data are available in the [nep-data repository](https://gitlab.com/brucefan1983/nep-data). Additional potential files are provided in [potentials/](potentials/).

Check each model's documentation, intended application range, and citation requirements before using it. A model's coverage of particular elements does not by itself establish accuracy for every structure or thermodynamic condition involving those elements.

## Tools

The [tools directory](https://github.com/brucefan1983/GPUMD/blob/master/tools/readme.md) contains auxiliary scripts for format conversion, structure preparation, dataset processing, and analysis. Its README also lists separately maintained packages related to GPUMD and NEP. Consult each tool's or package's documentation for dependencies, compatibility, and usage instructions.

## CPU version of NEP

[NEP_CPU](https://github.com/brucefan1983/NEP_CPU) provides a standalone C++ implementation for evaluating NEP models on CPUs. It serves as the computational engine for several Python packages and includes an interface to [LAMMPS](https://github.com/lammps/lammps).

NEP_CPU is a separate project, not a CPU build of the full GPUMD simulation package. Consult its documentation for supported NEP model variants and installation instructions.

## Support and contributions

Use [GitHub Discussions](https://github.com/brucefan1983/GPUMD/discussions) or the [GPUMD forum on matsci.org](https://matsci.org/c/gpumd/68) for usage questions and scientific discussions. Report reproducible software problems through [GitHub Issues](https://github.com/brucefan1983/GPUMD/issues).

For a bug report, include the GPUMD version or commit, operating system, GPU model, toolkit and compiler versions, relevant input files, and the error output. A small reproducing example helps isolate the problem.

Code, documentation, examples, and updates to the package list in `tools/readme.md` are welcome through pull requests. Consult the [developer guide](developer/) before making substantial code changes.

## Citations

For work using GPUMD, please cite **[Xu2025](https://doi.org/10.1002/mgea.70028)**. In addition, cite the papers relevant to the potentials and methods used in your work. The table below links directly to each publication; full references are provided in the expandable section.

| Reference | Cite when using |
| --- | --- |
| [Xu2025](https://doi.org/10.1002/mgea.70028) | Any work using GPUMD. |
| [Fan2017a](https://doi.org/10.1016/j.cpc.2017.05.003) | The original GPUMD implementation (historical reference). |
| [Fan2015](https://doi.org/10.1103/PhysRevB.92.094301) | Virial and heat-current formulations for many-body potentials. |
| [Fan2017b](https://doi.org/10.1103/PhysRevB.95.144309) | In-plane/out-of-plane decomposition and related spectral decomposition. |
| [Fan2019](https://doi.org/10.1103/PhysRevB.99.064308) | Homogeneous nonequilibrium MD (HNEMD) and related spectral decomposition. |
| [Gabourie2021](https://doi.org/10.1103/PhysRevB.103.205421) | Equilibrium MD (EMD) and HNEMD-based modal analyses. |
| [Brorsson2021](https://doi.org/10.1002/adts.202100217) | Force constant potential (FCP). |
| [Fan2021](https://doi.org/10.1103/PhysRevB.104.104309) | The NEP framework and NEP1. |
| [Fan2022JPCM](https://doi.org/10.1088/1361-648X/ac462b) | NEP2. |
| [Fan2022JCP](https://doi.org/10.1063/5.0106617) | NEP3. |
| [Liu2023](https://doi.org/10.1103/PhysRevB.108.054312) | NEP with ZBL short-range repulsion. |
| [Ying2024](https://doi.org/10.1088/1361-648X/ad1278) | NEP with D3 dispersion correction. |
| [Shi2023](https://doi.org/10.1103/PhysRevLett.131.146101) | MSST integrator for shock-wave simulations. |
| [Fan2024](https://doi.org/10.1088/1361-648X/ad31c2) | Linear-scaling quantum transport. |
| [Song2024](https://doi.org/10.1038/s41467-024-54554-x) | NEP4 or UNEP-v1 for 16 elemental metals and their alloys. |
| [Xu2024](https://doi.org/10.1021/acs.jctc.3c01343) | Tensorial NEP (TNEP) models of dipole and polarizability. |
| [Song2026](https://doi.org/10.1002/mgea.70049) | Hybrid Monte Carlo and molecular dynamics (MCMD). |
| [Ying2025](https://doi.org/10.1063/5.0241006) | Path-integral MD (PIMD) and thermostatted ring-polymer MD (TRPMD). |
| [Pan2024](https://doi.org/10.1103/PhysRevB.110.224101) | NEMD and NPHug shock methods. |
| [Jiang2025](https://doi.org/10.1021/acsnano.4c12148) | Hybrid Stillinger-Weber and anisotropic interlayer potential (SW + ILP). |
| [Liang2026](https://doi.org/10.1038/s43588-026-01009-6) | NEP89 for inorganic and organic materials across 89 elements. |
| [Huang2026](https://doi.org/10.1016/j.cpc.2025.109994) | NEP training with analytical gradients. |
| [Fan2026a](https://doi.org/10.1021/acs.jctc.6c00146) | qNEP: NEP with dynamic charges. |
| [Li2025](https://doi.org/10.1038/s41524-025-01849-2) | [CGNEP](https://github.com/lmqnuaa/CGNEP) for mesoscale multilayered graphene. |
| [Fan2026b](https://doi.org/10.1016/j.commt.2026.100055) | NEP-CG and NEP-AACG coarse-grained and multiscale models. |
| [Bu2026](https://doi.org/10.1016/j.jmps.2026.106540) | Hybrid NEP and anisotropic interlayer potential (NEP + ILP). |

## References

<details>
<summary>Expand the complete reference list</summary>

**[Xu2025]** Ke Xu, Hekai Bu, Shuning Pan, Eric Lindgren, Yongchao Wu, Yong Wang, Jiahui Liu, Keke Song, Bin Xu, Yifan Li, Tobias Hainer, Lucas Svensson, Julia Wiktor, Rui Zhao, Hongfu Huang, Cheng Qian, Shuo Zhang, Zezhu Zeng, Bohan Zhang, Benrui Tang, Yang Xiao, Zihan Yan, Jiuyang Shi, Zhixin Liang, Junjie Wang, Ting Liang, Shuo Cao, Yanzhou Wang, Penghua Ying, Nan Xu, Chengbing Chen, Yuwen Zhang, Zherui Chen, Xin Wu, Wenwu Jiang, Esme Berger, Yanlong Li, Shunda Chen, Alexander J. Gabourie, Haikuan Dong, Shiyun Xiong, Ning Wei, Yue Chen, Jianbin Xu, Feng Ding, Zhimei Sun, Tapio Ala-Nissila, Ari Harju, Jincheng Zheng, Pengfei Guan, Paul Erhart, Jian Sun, Wengen Ouyang, Yanjing Su, Zheyong Fan. [GPUMD 4.0: A high-performance molecular dynamics package for versatile materials simulations with machine-learned potentials](https://doi.org/10.1002/mgea.70028). MGE Advances **3**, e70028 (2025).

**[Fan2017a]** Zheyong Fan, Wei Chen, Ville Vierimaa, and Ari Harju. [Efficient molecular dynamics simulations with many-body potentials on graphics processing units](https://doi.org/10.1016/j.cpc.2017.05.003). Computer Physics Communications **218**, 10 (2017).

**[Fan2015]** Zheyong Fan, Luiz Felipe C. Pereira, Hui-Qiong Wang, Jin-Cheng Zheng, Davide Donadio, and Ari Harju. [Force and heat current formulas for many-body potentials in molecular dynamics simulations with applications to thermal conductivity calculations](https://doi.org/10.1103/PhysRevB.92.094301). Phys. Rev. B **92**, 094301 (2015).

**[Fan2017b]** Zheyong Fan, Luiz Felipe C. Pereira, Petri Hirvonen, Mikko M. Ervasti, Ken R. Elder, Davide Donadio, Tapio Ala-Nissila, and Ari Harju. [Thermal conductivity decomposition in two-dimensional materials: Application to graphene](https://doi.org/10.1103/PhysRevB.95.144309). Phys. Rev. B **95**, 144309 (2017).

**[Fan2019]** Zheyong Fan, Haikuan Dong, Ari Harju, and Tapio Ala-Nissila. [Homogeneous nonequilibrium molecular dynamics method for heat transport and spectral decomposition with many-body potentials](https://doi.org/10.1103/PhysRevB.99.064308). Phys. Rev. B **99**, 064308 (2019).

**[Gabourie2021]** Alexander J. Gabourie, Zheyong Fan, Tapio Ala-Nissila, Eric Pop. [Spectral Decomposition of Thermal Conductivity: Comparing Velocity Decomposition Methods in Homogeneous Molecular Dynamics Simulations](https://doi.org/10.1103/PhysRevB.103.205421). Phys. Rev. B **103**, 205421 (2021).

**[Brorsson2021]** Joakim Brorsson, Arsalan Hashemi, Zheyong Fan, Erik Fransson, Fredrik Eriksson, Tapio Ala-Nissila, Arkady V. Krasheninnikov, Hannu-Pekka Komsa, Paul Erhart. [Efficient calculation of the lattice thermal conductivity by atomistic simulations with ab-initio accuracy](https://doi.org/10.1002/adts.202100217). Advanced Theory and Simulations **4**, 2100217 (2021).

**[Fan2021]** Zheyong Fan, Zezhu Zeng, Cunzhi Zhang, Yanzhou Wang, Keke Song, Haikuan Dong, Yue Chen, and Tapio Ala-Nissila. [Neuroevolution machine learning potentials: Combining high accuracy and low cost in atomistic simulations and application to heat transport](https://doi.org/10.1103/PhysRevB.104.104309). Phys. Rev. B **104**, 104309 (2021).

**[Fan2022JPCM]** Zheyong Fan. [Improving the accuracy of the neuroevolution machine learning potentials for multi-component systems](https://doi.org/10.1088/1361-648X/ac462b). Journal of Physics: Condensed Matter **34**, 125902 (2022).

**[Fan2022JCP]** Zheyong Fan, Yanzhou Wang, Penghua Ying, Keke Song, Junjie Wang, Yong Wang, Zezhu Zeng, Ke Xu, Eric Lindgren, J. Magnus Rahm, Alexander J. Gabourie, Jiahui Liu, Haikuan Dong, Jianyang Wu, Yue Chen, Zheng Zhong, Jian Sun, Paul Erhart, Yanjing Su, Tapio Ala-Nissila. [GPUMD: A package for constructing accurate machine-learned potentials and performing highly efficient atomistic simulations](https://doi.org/10.1063/5.0106617). The Journal of Chemical Physics **157**, 114801 (2022).

**[Liu2023]** Jiahui Liu, Jesper Byggmästar, Zheyong Fan, Ping Qian, and Yanjing Su. [Large-scale machine-learning molecular dynamics simulation of primary radiation damage in tungsten](https://doi.org/10.1103/PhysRevB.108.054312). Phys. Rev. B **108**, 054312 (2023).

**[Ying2024]** Penghua Ying and Zheyong Fan. [Combining the D3 dispersion correction with the neuroevolution machine-learned potential](https://doi.org/10.1088/1361-648X/ad1278). Journal of Physics: Condensed Matter **36**, 125901 (2024).

**[Shi2023]** Jiuyang Shi, Zhixing Liang, Junjie Wang, Shuning Pan, Chi Ding, Yong Wang, Hui-Tian Wang, Dingyu Xing, and Jian Sun. [Double-Shock Compression Pathways from Diamond to BC8 Carbon](https://doi.org/10.1103/PhysRevLett.131.146101). Phys. Rev. Lett. **131**, 146101 (2023).

**[Fan2024]** Zheyong Fan, Yang Xiao, Yanzhou Wang, Penghua Ying, Shunda Chen, and Haikuan Dong. [Combining linear-scaling quantum transport and machine-learning molecular dynamics to study thermal and electronic transports in complex materials](https://doi.org/10.1088/1361-648X/ad31c2). Journal of Physics: Condensed Matter **36**, 245901 (2024).

**[Song2024]** Keke Song, Rui Zhao, Jiahui Liu, Yanzhou Wang, Eric Lindgren, Yong Wang, Shunda Chen, Ke Xu, Ting Liang, Penghua Ying, Nan Xu, Zhiqiang Zhao, Jiuyang Shi, Junjie Wang, Shuang Lyu, Zezhu Zeng, Shirong Liang, Haikuan Dong, Ligang Sun, Yue Chen, Zhuhua Zhang, Wanlin Guo, Ping Qian, Jian Sun, Paul Erhart, Tapio Ala-Nissila, Yanjing Su, Zheyong Fan. [General-purpose machine-learned potential for 16 elemental metals and their alloys](https://doi.org/10.1038/s41467-024-54554-x). Nature Communications **15**, 10208 (2024).

**[Xu2024]** Nan Xu, Petter Rosander, Christian Schäfer, Eric Lindgren, Nicklas Österbacka, Mandi Fang, Wei Chen, Yi He, Zheyong Fan, Paul Erhart. [Tensorial properties via the neuroevolution potential framework: Fast simulation of infrared and Raman spectra](https://doi.org/10.1021/acs.jctc.3c01343). J. Chem. Theory Comput. **20**, 3273 (2024).

**[Song2026]** Keke Song, Jiahui Liu, Yuanxu Zhu, Shunda Chen, Zheyong Fan, Yanjing Su, Ping Qian. [Solute Segregation in Polycrystalline Aluminum From Hybrid Monte Carlo and Molecular Dynamics Simulations With a Unified Neuroevolution Potential](https://doi.org/10.1002/mgea.70049). Materials Genome Engineering Advances **4**, e70049 (2026).

**[Ying2025]** Penghua Ying, Wenjiang Zhou, Lucas Svensson, Esmée Berger, Erik Fransson, Fredrik Eriksson, Ke Xu, Ting Liang, Jianbin Xu, Bai Song, Shunda Chen, Paul Erhart, Zheyong Fan. [Highly efficient path-integral molecular dynamics simulations with GPUMD using neuroevolution potentials: Case studies on thermal properties of materials](https://doi.org/10.1063/5.0241006). J. Chem. Phys. **162**, 064109 (2025).

**[Pan2024]** Shuning Pan, Jiuyang Shi, Zhixin Liang, Cong Liu, Junjie Wang, Yong Wang, Hui-Tian Wang, Dingyu Xing, and Jian Sun. [Shock compression pathways to pyrite silica from machine learning simulations](https://doi.org/10.1103/PhysRevB.110.224101). Phys. Rev. B **110**, 224101 (2024).

**[Jiang2025]** Wenwu Jiang, Ting Liang, Hekai Bu, Jianbin Xu, and Wengen Ouyang. [Moiré-driven interfacial thermal transport in twisted transition metal dichalcogenides](https://doi.org/10.1021/acsnano.4c12148). ACS Nano **19**, 16287 (2025).

**[Liang2026]** Ting Liang, Ke Xu, Eric Lindgren, Zherui Chen, Rui Zhao, Jiahui Liu, Esmée Berger, Benrui Tang, Bohan Zhang, Yanzhou Wang, Keke Song, Penghua Ying, Nan Xu, Haikuan Dong, Shunda Chen, Paul Erhart, Zheyong Fan, Tapio Ala-Nissila, Jianbin Xu. [NEP89: Universal neuroevolution potential for inorganic and organic materials across 89 elements](https://doi.org/10.1038/s43588-026-01009-6). Nature Computational Science **6**, 789 (2026).

**[Huang2026]** Hongfu Huang, Junhao Peng, Kaiqi Li, Jian Zhou, Zhimei Sun. [Efficient GPU-accelerated training of a neuroevolution potential with analytical gradients](https://doi.org/10.1016/j.cpc.2025.109994). Computer Physics Communications **320**, 109994 (2026).

**[Fan2026a]** Zheyong Fan, Benrui Tang, Esmée Berger, Ethan Berger, Erik Fransson, Ke Xu, Zihan Yan, Zhoulin Liu, Zichen Song, Haikuan Dong, Shunda Chen, Lei Li, Ziliang Wang, Yizhou Zhu, Julia Wiktor, Paul Erhart. [qNEP: A highly efficient neuroevolution potential with dynamic charges for large-scale atomistic simulations](https://doi.org/10.1021/acs.jctc.6c00146). J. Chem. Theory Comput. **22**, 4787 (2026).

**[Li2025]** Mingqian Li, Lifeng Wang, Zhuoqun Zheng. [Coarse-grained machine learning potential for mesoscale multilayered graphene](https://doi.org/10.1038/s41524-025-01849-2). npj Computational Materials **11**, 374 (2025).

**[Fan2026b]** Zheyong Fan, Wenjun Zhang, Zhenhao Zhang, Ke Xu, Xuecheng Shao, Haikuan Dong. [NEP-CG and NEP-AACG: Efficient coarse-grained and multiscale all-atom-coarse-grained neuroevolution potentials](https://doi.org/10.1016/j.commt.2026.100055). Computational Materials Today **10**, 100055 (2026).

**[Bu2026]** Hekai Bu, Wenwu Jiang, Penghua Ying, Ting Liang, Zheyong Fan, and Wengen Ouyang. [Modular hybrid machine learning and physics-based potentials for scalable modeling of Van der Waals heterostructures](https://doi.org/10.1016/j.jmps.2026.106540). J. Mech. Phys. Solids **210**, 106540 (2026).

</details>

## License

Copyright 2017 Zheyong Fan and GPUMD development team.

The source code and header files under `src/`, including subdirectories, are licensed under the GNU Lesser General Public License, version 3 or any later version (LGPL-3.0-or-later), except for files with their own third-party license notices. See the [LGPL v3](LICENSES/LGPL-3.0.txt) and [GPL v3](LICENSES/GPL-3.0.txt) license texts.

Existing third-party licenses and notices are preserved. Contributor consent records are archived in [doc/relicensing/issue-1808/](doc/relicensing/issue-1808/).
