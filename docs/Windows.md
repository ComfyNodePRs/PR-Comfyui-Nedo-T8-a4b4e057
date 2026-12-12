# NeDO 独立整合包 · By T8star

[GitHub](https://github.com/T8mars/Comfyui-Nedo-T8) · [模型下载](https://huggingface.co/t8star/Nedo-Comfy) · [程序更新](https://github.com/T8mars/Comfyui-Nedo-T8/releases/latest)

完整版请解压到可写目录。GitHub 的 `NeDO-Windows-update.zip` 是程序更新文件，需要已有整合包中的运行环境。首次升级旧版可把更新包解压到含 `NeDO.exe` 的目录，覆盖前备份自行改过的代码。模型、配置、运行库和输出文件不包含在更新包内。

整合包启动后会在后台检查正式版，使用 GitHub 发布的 SHA-256 和包内清单校验。退出所有工作台后，下次启动安装。原程序文件备份在 `.nedo-updates`。更新涉及本地修改时会暂停安装。关闭“自动更新”后仍可点“检查更新”手动获取并在重启时安装。网络不可用时仍可离线运行。

## Windows 整合包

双击 `NeDO.exe`，等待浏览器打开本地工作台。粉白工作区分为场景仿真、训练器与任务历史。运行前可检查场景配置、权重和资产路径。运行后可逐帧查看轨迹，或导出 MP4、下载 NPZ 与指标。保存帧出现明显拉伸时，结果页可直接跳到最早的一帧。在场景的高级参数中，可将求解方式切换为“关闭 CUDA Graph”。该选择优先于 JSON 中的 `solver.cuda_graph`。输出路径默认为整合包里的 `outputs`，也可用 `launch-nedo.cmd --output "D:\NeDO输出"` 启动到其他路径。

把本地权重放在 `assets/weights`，把官方示例目录放在 `assets/examples`。旋转球和两根梁只需要权重，其余示例需要官方示例资产。全新工作区优先选用 `2026-12-08.pt`。内置篮球使用任一官方权重时，默认关闭 CUDA Graph。内置街舞使用官方 12-08 权重时也采用逐步求解。实际设置可在结果的 `plan.yaml` 查看。两版权重及示例数据各有使用条件。[官方权重仓库](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c/checkpoints) · [作者答复](https://github.com/zhojyu/nedo/issues/3#issuecomment-7509725111)

使用官方 12-08 权重运行内置篮球时，默认每步求解 30 次。如需复测原版参数，在高级参数填写 `{"solver":{"iterations":20}}`。检查场景时会在本机读取权重并核对网络结构、数值和关键配置。

同一输出目录可打开多个工作台窗口。运行中的任务会显示在这些窗口里，可从任一窗口请求停止。同一时间只允许一个任务写入该目录。导出视频时，请使用 `.mp4` 后缀，避免误覆盖轨迹。

同一输出目录下的工作台共享已保存的表单。不同窗口分别编辑仿真和训练设置时，两份设置都会保留。若同时改动同一表单，以最后保存的整张表单为准。仿真页重新打开时会展开已填写的高级选项，请留意本地场景 YAML 会优先于示例场景。

配置文件中重复的 YAML 键会报告所在行。训练步数请填写在 `train.steps`，仿真步数直接用 `steps`。自定义场景、渲染及训练配置请只填写支持的参数，避免拼写错误导致实际运行和预期不符。

任务历史默认显示最近 30 条，可点击“加载更早的任务”继续查看。工作台意外退出后，历史中的进度表示最后一次上报的步数，实际保存进度以断点为准。新任务在断点旁保存 `checkpoint-info.json` 用于显示断点步数，旧断点仍可续训。下载 `checkpoint.pt` 时工作台先在系统临时目录建立一份副本，下载结束后自动清理，浏览器暂停下载时训练仍可继续保存。

填写本地场景 YAML 路径后，工作台会暂停示例选择。点击“清空路径并切回示例”即可使用上次选择的示例。切换任务时，日志会随所选任务更新。

导出视频时，默认生成的未压缩 NPZ 轨迹会分块校验，再通过内存映射读取顶点。外部提供的压缩 NPZ 在导出完整视频时仍需解压。自定义扭转场景使用录制文件中的时间戳播放人体动作，扭转时长由圈数和角速度决定，也可显式指定仿真步数。

## 训练器

有断点步数记录的任务只推荐同一步的推理权重。若记录与断点不符，或对应权重缺失，工作台会说明原因。独立运行训练脚本时，每个输出目录同时只允许一个训练进程写入。`.nedo-train.lock` 由系统管理，退出后文件可以保留，无需删除。

训练器可导入本地 HOOD、ContourCraft、VTO 和 SMPL ZIP，也支持直接填写现有资源目录。VTO ZIP 须包含 `dress/simulations/dress_shape01_*.pkl`。用“官方 SMPL v1.1 下载”登录领取 `SMPL_python_v.1.1.0.zip`，再用“导入 SMPL ZIP”加载。用“检查训练数据”查看已找到的模型、缓存数量和缺件。点“准备数据”生成缓存，再以短程参数验证运行和保存。准备数据只处理来自可信来源的原始 pickle。已有兼容缓存时可直接选择训练 YAML。[上游训练说明](https://github.com/zhojyu/nedo#training) · [SMPL 官方下载](https://download.is.tue.mpg.de/download.php?domain=smpl&sfile=SMPL_python_v.1.1.0.zip)

训练运行时可选择“保存并停止”。从任务历史点“从此断点续训”，输入大于断点步数的目标总步数。新断点会记录服装缓存、动作和 SMPL 模型的校验和，并在恢复时核对。选“使用此权重试跑”可把最新推理权重带入仿真页。训练完成后也可把 `weights_*.pt` 复制到独立的 ComfyUI 节点。工作台、`prepare_data.py` 和 `train.py` 共同使用整合包内的 `train.yaml` 作为默认训练配置。

完整的 VTO 公开训练动作有 56 段。导入 VTO 仓库 ZIP 时，训练器会读取 55 段连衣裙动作，并从 T 恤目录补齐 `104_17` 的人体姿态和平移。若使用已解包的数据，将 VTO 路径设为仓库的 `dress` 目录，并保留同级的 `tshirt` 目录。[VTO 官方动作清单](https://github.com/isantesteban/vto-dataset/tree/2386902f7686599f01c31dbdd8377a8cfe4e04ca#sequences)

若遇到 CUDA Graph 执行错误，先结束失败的任务，从历史中选择最近的完整断点，在“续训、缓存与高级配置”下将训练执行方式切换为“兼容模式”。此模式会关闭训练批次和优化器的 CUDA Graph，并跳过 Torch 编译，速度通常较慢。仍需使用 NVIDIA CUDA 显卡。切换执行方式后可以沿用相同配方和数据的断点。

重新准备动作后，目录里的 `nedo-motions.json` 记录本次生成的文件。原来的其他文件会保留，训练器只读取清单内的动作。旧版无清单的目录沿用原有规则。手动更换服装缓存目录时，动作默认读取该目录下的 `motions`，也可单独填写动作缓存路径。

导入 ZIP 和准备数据会先在目标目录旁暂存新文件。请预留足够空间，等待工作台提示结束再关闭程序。正常取消或替换文件失败时会尝试还原原文件。若文件持续被其他程序占用导致还原失败，日志会列出保留的备份路径。迁移已有训练任务时，直接复制原缓存及清单能保留旧断点记录的文件哈希。

命令行新建训练时，请用 `--output` 指定新的训练目录。沿用原目录续训时，`--resume` 应指向其中的 `checkpoint.pt`，目标步数须高于断点。若目录里已有更新的权重，请另选输出目录以保留两次结果。工作台每次提交任务会自动创建新目录。

若程序中断前的日志进度超过了最后一个断点，原目录续训会把原始日志完整备份为 `train.before-resume-*.jsonl`，并从 `train.jsonl` 中保留不超过断点步数的有效记录。续训按断点中的材料抽样顺序执行，重新排序 YAML 参数不会改变该顺序。检查到断点中的网格、迭代状态或优化器损坏时，请选择其他完整断点。

## 独立的 ComfyUI 原生推理发行物

见独立节点包里的 `README.md`。节点包包含推理核心、配置、场景构造代码与示例工作流，推理在 ComfyUI 进程内完成。

## 源码打包

```powershell
.\.runtime\Scripts\python.exe tools\build_releases.py node dist\ComfyUI-NeDO
.\.runtime\Scripts\python.exe tools\build_releases.py portable dist\NeDO-Windows
.\.runtime\Scripts\python.exe tools\build_releases.py update dist\NeDO-Windows-update.zip
```

便携包默认复制当前虚拟环境的程序库。若开发环境还安装了 ComfyUI 等测试依赖，可在第二条命令末尾加 `--runtime-from "已有整合包目录"`，复用核验过的运行库及其锁定清单。为自己的本地运行复制已取得的研究资源时，可加 `--local-assets`。受限研究资源的再分发单独核对对应条款。

[B 站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
