# 开放 z 方向 TTM 接口后处理

`tools/interface_ttm.py` 将固定参考映射的 `compute_interface_profile` v3 与 `ttm_electron_temperature.out`、`ttm_energy_exchange.out` 合并，输出逐时间块、逐 bin CSV：

```bash
python tools/interface_ttm.py profile.out ttm_electron_temperature.out ttm_energy_exchange.out props.in > result.csv
```

适用条件：正交盒、`pbc 1 1 0`、沿 z 的均匀 `1 1 Nz` 电子网格；profile 每个 bin 与一个电子格点尺寸和位置一致。必须在 `ensemble heat_ttm` 中使用对应的 `ttm_properties_file props.in` 和 `ttm_work 1`，且 `ttm_out_interval` 等于 profile 的采样步数乘以每块采样次数。温度与工作文件均需从 step 0 开始，并且只包含同一段运行、每个完整 profile 块恰好对应一个快照；缺失、重复、续跑或部分块会被拒绝。`props.in` 必须是生成这些数据时实际使用的文件：TTM 表头只记录是否使用属性文件，不保存其文件名或内容，因此脚本不能验证其身份。命令中的重定向由 shell 处理，失败时可能留下空的 `result.csv`。

每行的 `electron_start_K` 和 `electron_end_K` 是块边界的电子温度；`lattice_mean_K` 是原 profile 给出的块平均晶格温度，空 bin 可为 `nan`。profile 的 `block_start_ps` 是首个采样时刻，CSV 的 `start_step` 是前一个块边界（首块为 0）。

`actual_ep_W_m2` 和 `grid_ep_W_m2` 分别是 `ttm_energy_exchange.out` 两列累计值在块内的增量，除以块时长和截面积。正值表示电子向晶格转移能量；`actual_minus_grid_W_m2` 是两个估算之差。前者来自 TTM 两次半步施力的实际动能变化，后者来自电子网格更新中扣除的耦合功；离散方式不同，有限步长下不要求完全相同。这些是单位截面积的块平均交换功率，单个 bin 的值不能直接当作跨界面热流。

`electron_upper_face_endpoint_W_m2` 是使用**块末**相邻电子温度计算的上表面扩散热流近似，正号指向 +z。界面导热系数采用实现中的谐均值 `2*k1*k2/(k1+k2)`；任一侧非活动、温度非正或导热系数非正时为零，最上端开放边界也为零。这是端点快照估计，不是该时间块逐内部子步积分的平均电子热流。换算采用 `1 eV/(ps Å²) = 1.602176634e13 W/m²`。

属性文件每行 `ix iy iz C_vol kappa_e gamma_p eta`；其中 `C_vol` 单位为 eV/(K Å³)，`kappa_e` 为 eV/(ps K Å)，`gamma_p` 为 amu/ps，`eta` 无量纲。`gamma_p` 是模型的原子摩擦参数，不是可直接标作 SI 体积电声耦合系数 G 的数值。各参数需由适合材料、温度与模型的独立依据确定。

这里没有计算频率分辨的电子—声子耦合，也不能将 `actual_minus_grid` 解释为电子—声子谱或界面电声热导。需要另外核对能量守恒、参数来源、网格和时间步收敛，以及统计不确定度。
