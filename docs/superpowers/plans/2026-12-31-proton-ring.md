# 质子统计实施计划

目标与物理约定沿用 ../specs/2026-12-31-proton-ring-design.md。CUDA 与 NetCDF4。仅存有用原始统计、事件和质量信息。

1. tests_regression/test_proton_ring_gpu.py 构造跨边界与混合轨迹，先检查旧版不识别命令。核对 hist 总数、阈值、样例及缺口。
2. src/measure/proton_ring.cuh/.cu 及内部头实现 ProtonRing。构造参数 tokens、目录、零基段号。begin 绑定坐标和恢复信息，sample 读取完整步和当前设备盒，checkpoint 保存状态，finish 完成段。只读物理量。
3. src/measure/measure.cu、src/main_gpumd/run.cu、pimd_batch.cu 和 checkpoint 文件接入。禁止触发额外 virial，跨批、重启不得重复采样。使用同一测试对比单例、batch 和 continue。
4. tools/proton_ring.py 与 doc/gpumd/input_parameters/compute_proton_ring.rst 固定实际 schema。用每条边的已知状态序列核对成功率、时间分母和回跳。
5. 分别编译原生与 WPE，运行 python tests_regression/test_proton_ring_gpu.py <exe> 和原 test_qnep_pimd_batch_gpu.py，核对开关前后坐标与短程性能。git diff --check 检查改动。
