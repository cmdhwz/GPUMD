# AlAs/GaAs 开放 z 方向 2 ps 接口测试

本例记录本地一次短程 smoke run，输入来自 `build/interface-sm86/AlAs_GaAs_2ps/{run.in,geometry.in,model.xyz}`，只使用 `model.xyz` 的头部核对结构信息。结构含 11520 个原子，盒长约 33.9815 × 33.9603 × 226.3736 Å，周期条件为 `T T F`。势函数类型顺序为 Al、Ga、As。这个 2 ps 计算用于检查接口输出，并非热导率收敛计算。

源结构为 `$source_dir/restart.xyz`；势函数是同目录的 `nep_inter_sacn-d3_iter04-best_nzbl_legacy.txt`。本例保留 restart 文件前两种分组及其中的速度；没有重新生成速度。固定组原子的原速度也保留，积分时由 `fix 3` 约束。Langevin 随机数种子可能不同，重跑不保证逐位复现。

在检查元素与坐标后，追加第三种分组（从 0 开始编号的方法 2）：第二种分组标签小于 20 时材料标签为 0，否则为 1。源数据中两侧各有 2880 个 As，低侧另有 2880 个 Al，高侧另有 2880 个 Ga；所有原子的这种材料标签均与其 z 坐标位于 113.1868004278954 Å 界面的哪一侧一致。不要把此映射直接用于未经核验的其他结构。

实际 `run.in`：

```text
potential nep.txt
time_step 1
fix 3
ensemble heat_lan 300 200 10 1 2
interface_geometry geometry.in geom
compute_interface_profile 5 200 yes profile.out
compute_interface_dos 5 100 200 401 628.318530717 16 20 0 al
compute_interface_dos 5 100 200 401 628.318530717 20 24 1 ga
compute_interface_dos 5 100 200 401 628.318530717 16 24 2 arsenic
compute_interface_shc 5 100 200 401 628.318530717 2.0 flux
dump_interface_atoms 10 100 19 21 local
run 2000
```

实际 `geometry.in`：

```text
axis z
bin_width_A 5.659340021394772
interfaces 1 113.1868004278954
sampling_planes 5 90.54944034231634 107.5274604065007 113.1868004278954 118.8461404492902 135.8241605134745
material_group 2
bath_groups 0 1 2
```

在有 CUDA 和上述本地数据的 WSL 环境中，可在全新临时目录复现；从仓库内执行，先将 `source_dir` 设为输入目录。下列步骤只读取原始结构和势文件，在新目录生成副本，不需要重新分发它们。`build/interface-sm86/gpumd` 须为此版本编译的可执行文件。

```bash
repo="$(git rev-parse --show-toplevel)"
: "${source_dir:?Set source_dir to the folder containing restart.xyz and the potential}"
export source_dir
work=$(mktemp -d)
cp "$repo/build/interface-sm86/AlAs_GaAs_2ps/run.in" "$repo/build/interface-sm86/AlAs_GaAs_2ps/geometry.in" "$work/"
cp "$source_dir/nep_inter_sacn-d3_iter04-best_nzbl_legacy.txt" "$work/nep.txt"
cd "$work"
python3 - <<'PY'
import os
from collections import Counter
from pathlib import Path

source = Path(os.environ['source_dir']) / 'restart.xyz'
lines = source.read_text(encoding='utf-8').splitlines()
assert int(lines[0]) == 11520 and len(lines) == 11522
assert 'group:I:2' in lines[1] and 'pbc="T T F"' in lines[1]
rows = []
counts = Counter()
for line in lines[2:]:
    fields = line.split()
    assert len(fields) == 10
    material = int(fields[9]) >= 20
    z = float(fields[3])
    assert 0 <= z < 226.37360085579087
    assert material == (z >= 113.1868004278954)
    assert fields[0] in (('Ga', 'As') if material else ('Al', 'As'))
    counts[(fields[0], material)] += 1
    rows.append(line.rstrip() + ' ' + str(int(material)))
assert counts == {('Al', False): 2880, ('As', False): 2880,
                  ('Ga', True): 2880, ('As', True): 2880}
Path('model.xyz').write_text(lines[0] + '\n' + lines[1].replace('group:I:2', 'group:I:3')
                             + '\n' + '\n'.join(rows) + '\n', encoding='utf-8')
PY
"$repo/build/interface-sm86/gpumd" > run.log 2>&1
printf 'results: %s\n' "$work"
```

`profile.out` 是固定参考映射下的空间分箱结果。`al_vdos.out`、`ga_vdos.out` 和 `arsenic_vdos.out` 分别给出指定原子类型和 bin 范围的速度自相关谱；`direction` 是逐个笛卡尔分量，不能直接把单个分量当作三方向总和。它们是经典 MD 谱，输出表头记录归一化和单位。`flux_shc_blocks.out` 是按采样面和完整时间块输出的晶格 SHC；采样面编号按 `sampling_planes_A` 从小到大排序，频率列为角频率 rad/ps。`local_atoms.out` 是所选局部窗口的原子轨迹，文件可能较大。

该次运行有两个 1 ps 块。将 10–13 THz 的有符号 SHC 频带积分后，采样面 4 减采样面 0 分别为 **+3.55** 和 **−1.37 GW/m²**；这两个短块的符号不同，不能据此建立物理机制。所记录的近 Nyquist 截止下，平均热流与频谱积分的绝对差不超过 0.11 W/m²；该一致性检查不等于统计收敛或频带物理解读成立。不同随机轨迹会有波动。

此流程不会自动获得 IFC，也不会从上述谱差推断热导率。解释频带贡献前需要更长轨迹、独立重复和收敛检查。
