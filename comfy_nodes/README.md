# NeDO 原生 ComfyUI 节点 · By T8star

把发行目录放到 `ComfyUI/custom_nodes/ComfyUI-NeDO`，用 ComfyUI 自己的 Python 安装本目录的 `requirements.txt`。需要可用的 NVIDIA CUDA 版 PyTorch，节点沿用宿主的 PyTorch。Windows 的开发基准是 Python 3.12、Torch 2.14.1+cu130、Triton Windows 3.8 和 Warp 1.18。

把 [NeDO 权重](https://huggingface.co/t8star/Nedo-Comfy) 放进 `ComfyUI/models/nedo`，重启 ComfyUI。将 `example_workflows/sphere.json` 拖入画布并选择权重。示例工作流预选 `weights_500000.pt`。场景的资产目录填官方示例 ZIP 解包后的根目录，其中有 `rumba`、`franka` 等子目录。球和两根梁只需权重。配置输入也可填写自定义场景 YAML 的绝对路径。

求解结果进入 `ComfyUI/output/nedo`。预览节点输出标准 IMAGE，可接 Preview Image。导出节点可复制轨迹、指标和配置到 `ComfyUI/output/nedo_exports`，勾选视频时额外编码 MP4。

`workflows/basketball.json` 将篮球求解设置为每步 30 次迭代并关闭 CUDA Graph，同时开启 MP4 导出。填好场景资产目录后即可执行。手动搭建节点时，内置篮球和官方 12-08 权重也默认使用 30 次迭代。若要复测上游的 20 次迭代，可在覆盖配置中填写 `{"solver":{"iterations":20}}`。

宿主使用 `cudaMallocAsync` 时，节点在本进程使用逐步求解。内置篮球使用任一官方权重时，默认关闭 CUDA Graph。内置街舞使用官方 12-08 权重时也采用逐步求解。在场景节点中打开 `disable_cuda_graph` 可手动使用逐步求解，该选择优先于 JSON 中的 `solver.cuda_graph`。实际生效配置写入 `plan.yaml`。如需测试 CUDA Graph 性能，可用 ComfyUI 的 `--disable-cuda-malloc` 启动，并通过场景覆盖项配置 `solver.cuda_graph`。仿真节点的 `result_json` 提供 `saved_frame_stretch`，记录拉伸峰值和最早超限帧，NPZ 中的 `saved_bad_edge_fractions` 按保存帧给出对应数值。

权重与示例数据的用途见 [上游作者说明](https://github.com/zhojyu/nedo/issues/3#issuecomment-7509725111)。
