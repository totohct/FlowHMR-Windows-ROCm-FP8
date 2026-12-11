# FlowHMR-Windows-ROCm-FP8

> **致谢与分支说明**：本项目基于并完整致谢原作者维护的 **[xiaoerofficial021-collab/FlowHMR-Windows](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows)**（Windows 桌面工作流与便携版）以及上游 **[flowhmr/flowhmr](https://github.com/flowhmr/flowhmr)**（Zhanke Wang 等人）。本分支在完全保留原版功能、界面与默认兼容性的前提下，补充了面向 **AMD RDNA4（ROCm 7.14 / `gfx1201`）的原生 FP8 + 纯 HIP 加速与 WDDM 显存溢出实时监控**。

**简体中文** · [繁體中文](docs/readme/zh-TW.md) · [English](docs/readme/en.md) · [日本語](docs/readme/ja.md) · [한국어](docs/readme/ko.md) · [Русский](docs/readme/ru.md) · [Français](docs/readme/fr.md)

**FlowHMR-Windows** 是一款在本机运行的视频动捕软件。导入普通视频后，可以选取一个或多个人物，重建他们的 3D 人体动作，同步预览并导出。动作重建采用 [FlowHMR](https://github.com/flowhmr/flowhmr) 上游模型；原仓库独立维护 Windows 便携版、模型与运行环境管理，以及从选人到导出的桌面工作流。

**[原版下载与发布说明（xiaoerofficial021-collab/FlowHMR-Windows）](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/releases/latest)** · **[本分支加速版 Release](https://github.com/totohct/FlowHMR-Windows-ROCm-FP8/releases/latest)** · [FlowHMR 论文](https://arxiv.org/abs/2610.03691)

## 本分支新增：AMD RDNA4 原生 FP8 + 纯 HIP 加速与显存溢出监控

- **原生 RDNA4 FP8（`float8_e4m3fn`）与纯 HIP 内核（`flowhmr/hip_kernels/`）**：通过 ROCm `hiprtc0714.dll` + `amdhip64_7.dll` 进程内即时编译并缓存 `.hsaco`，为 SAM 3D Body 的 DINOv3 主干提供 Wave32 RDNA4 WMMA FlashAttention-2、Wave32 持久化 LayerNorm/SwiGLU、零除法转置、向量化 RoPE、乒乓 `absmax`、无 FP64 的 OpenCV 位精确 GPU 仿射裁剪，以及纯 HIP 稀疏 MHR 运动学与蒙皮（LBS）核。
- **管线与批处理优化**：优先使用 `h264_amf` 硬件转码、融合 FP16 YOLOX-L 检测、BF16 MMDiT ODE 缓存、VGGT 零磁盘跳帧读取、固定锁页内存（pinned RAM）异步 H2D 传输，并修复 16 GB 内存主机上自适应批处理回落到 `batch=1` 的问题及 `sam_hand_stride=2/4` 合并手部批处理。
- **WDDM 显存溢出实时测量（`vram_monitor.py` / `windows_memory.py`）**：新增 DXGI WDDM 适配器预算查询、25 ms 后台轮询统计本地显存超预算溢出（`local_overflow`）与共享内存溢出（`shared_spill`），并在 CLI（`[vram:...]`）与 Web UI 进度条中实时展示。
- **实测参考（RX 9070 XT / `gfx1201`，ROCm 7.14 Windows，`example.mp4` 151 帧，`sam_chunk_size=16`，固定机位）**：热启动总耗时 **`45.76 s` → `10.93 s`**（约 **4.19×**），SAM 特征提取 **`36.50 s` (`4.14 fps`) → `10.39 s` (`14.54 fps`)**，`0 MiB` 显存溢出；精度对比原版基线 `cos_body = 0.999917`、`cos_hand = 0.987967`、`MPJPE_22 = 4.613 mm`。
- **兼容回退开关**：可随时通过环境变量 `FLOWHMR_FP8=0`（关闭 FP8）、`FLOWHMR_FLASH_ATTN=0`（回退 PyTorch SDPA）或 `FLOWHMR_HIP_KERNELS=0`（关闭自定义 HIP 内核）回退原版行为。

### 本分支安装指南

**方式 A：基于原版 Windows 便携包使用（推荐，免配置 Python/C++ 环境）**

1. 从原作者页面下载并完整解压 [FlowHMR-Windows.zip](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/releases/latest/download/FlowHMR-Windows.zip)。
2. 克隆本仓库或下载本分支 [Release 源码包](https://github.com/totohct/FlowHMR-Windows-ROCm-FP8/releases/latest)，将本分支中的 `flowhmr/` 与 `tools/` 文件夹覆盖到已解压的 `FlowHMR` 根目录（无需重新编译 `hipcc` 或安装额外依赖）。
3. 双击 `FlowHMR.exe`，在右上角 **运行环境** 中下载并启用 **ROCm 7.14（如 RX 9070 XT 对应的 `rocm714-gfx1201`）**，在 **模型** 中完成模型下载后即可运行；首次推理会自动编译并缓存 `.hsaco` 内核到 `.cache/hip-kernels/`。
4. 注意：当前本分支仅发布源码，暂勿在覆盖后的目录中使用内置「检查更新」自动覆盖更新，以免被原版文件替换。

**方式 B：从源码运行 Web / CLI（开发者模式）**

```powershell
git clone https://github.com/totohct/FlowHMR-Windows-ROCm-FP8.git
cd FlowHMR-Windows-ROCm-FP8
# 若已有便携版 runtime/，可直接使用自带解释器；否则需自行准备 Python 3.10 + ROCm 7.14 PyTorch 环境
.\runtime\python.exe tools/web/server.py
```

如需关闭加速进行对比或排查：`set FLOWHMR_FP8=0`（CMD）或 `$env:FLOWHMR_FP8='0'`（PowerShell）。

## v0.4.3 更新

- **手指校正预览。** 切换到另一根已绑定的手指关节后，蒙皮和骨架仍显示之前的调整。
- **便携版升级。** 修复了旧版更新器下载后在暂存阶段报错的问题。
- **多人任务的磁盘占用。** 开启人物交叉优化（SAM 2.1）时，拆分成员和重跑任务会优先通过硬链接共享掩码缓存。跨盘或文件系统不支持硬链接时自动复制。

[完整更新说明](docs/release-windows.md) · [上一版 v0.4.2](docs/release-windows-v0.4.2.md)

## MMD 动作导出与可选 Blender 插件

**直接导出 VMD**：动作生成后，在导出菜单选择 **MMD VMD**。可以导出通用 MMD 骨架的动作，也可以按当前预览的 PMX 角色导出。直接导出无需安装 Blender 插件。[VMD 导出说明](docs/retarget-export.md)

**在 Blender 中重定向 FBX**：如果已经用 MMR 为角色生成了控制骨架，可按需下载旧版 **FlowHMR 2 MMR v1.3.1**。支持 Blender 3.6 及以上版本，在偏好设置中安装并启用 ZIP 后，从 3D 视图的 N 面板打开插件。[下载 Blender 重定向插件（ZIP）](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/releases/download/windows-v0.2.0/FlowHMR_2_MMR_v1.3.1.zip)

## 最低配置与支持设备

| 项目 | 最低配置 | 推荐配置 |
| --- | --- | --- |
| 系统 | 64 位 Windows 10 / 11 | 64 位 Windows 11（ROCm 和 Intel XPU 需要） |
| 内存 | 16 GB | 32 GB 或以上 |
| 纯 CPU 模式 | Intel / AMD x64，无需显卡或显存 | 32 GB 或以上系统内存 |
| 独显显存（CUDA / ROCm） | 6 GB（已验证可运行） | 8 GB 或以上 |

| 设备 | 运行环境 | 验证状态 |
| --- | --- | --- |
| NVIDIA GeForce RTX 50 系列 | CUDA 12.8 | 已验证 |
| NVIDIA GeForce RTX 30 / 40 系列 | CUDA 12.1 | 已验证 |
| NVIDIA GeForce RTX 20 系列 | CUDA 12.1 | 实验中 |
| NVIDIA GeForce GTX 10 系列 | CUDA 12.1 | 实验中 |
| AMD Radeon RX 9000 / 7000 系列 | [ROCm](docs/amd-rocm.md) | 已验证 |
| AMD Radeon RX 6000 系列 | [ROCm](docs/amd-rocm.md) | 实验中 |
| AMD Radeon RX 5000 系列 | [ROCm](docs/amd-rocm.md) | 实验中 |
| AMD Radeon 核显（含 740M / 760M / 780M 及部分 800M） | [ROCm](docs/amd-rocm.md) | 实验中（9950X 核显已验证；建议固定机位） |
| Intel Arc A / B 系列、部分 Core Ultra Arc 核显 | [Intel XPU](docs/windows.md) | 实验中（GPU 仅负责 SAM 图像编码） |
| Intel / AMD x64 处理器 | [纯 CPU](docs/windows.md) | 已验证（AMD Ryzen 9 9950X）；Intel 实验中 |

纯 CPU 和 Intel XPU 暂不支持 HaMeR 手指精修，SAM 自带的手部估计仍会执行。纯 CPU 或核显建议配备至少 32 GB 系统内存并先用短片试跑。

## Windows 桌面版

- **导入视频，在一个窗口完成动捕。** 选择要处理的人物和帧范围，生成后并排看原视频和 3D 动作。时间轴可同步播放、拖动和循环，可播放原声，也可以切换蒙皮和骨架显示。
- **按人物接续和对齐场景（实验性）。** 选择「按人物接续片段」，一次勾选同一人的镜头并确认，再选择下一位。生成后可通过「对齐场景」合并预览并导出。旧任务可从带缩略图的历史里继续查看。
- **原片机位（实验性）。** 动作生成后，在右侧属性栏打开「相机反求」，选择生成或重算相机。可同步看原片机位，再导出相机或动作与相机的配对包。
- **按素材调整动作。** 可调动作滤波、脚部接触修正和地面高度；需要更细的手指动作时，可开启 HaMeR 手指精修。相机默认用固定机位，镜头明显转向、俯仰或滚转时再用运动相机。
- **在本机运行。** 程序按需安装推理环境和模型，开始生成时才加载模型；装好后可离线处理。支持简体中文、繁體中文、English、日本語、한국어、Русский 和 Français，重开程序会记住上次选的语言。
- **动作导出。** 支持 FlowHMR、Mixamo、MetaHuman、Maya AdvancedSkeleton FBX、MMD VMD、VRM Animation（VRMA）和 NPZ。普通自定义 FBX 可按角色原骨架和已保存的动作校正导出，可选蒙皮。自定义映射的 VRM 仍可导出带蒙皮的动画 GLB。FlowHMR 和通用 Mixamo FBX 可选蒙皮与第 **−1 帧**的 T Pose / A Pose。[导出与重定向](docs/retarget-export.md)
- **自定义角色。** 支持 PMX、VRM 0.x / 1.0 和带蒙皮的 Mixamo / MetaHuman FBX。每个人可分配不同角色。可为新骨架映射关节、指定 IK 控制骨并调整旋转和平移，也可载入和管理已有预设。

## 示例视频

点击缩略图打开 MP4。四段均使用中性 SMPL-H 体型，以 30 FPS 的正交正视图展示，保留选定区间内同步的原声。

| 运球与舞步 | 舞蹈 |
| --- | --- |
| [![运球与舞步](assets/demos/01-ikun-thumb.png)](assets/demos/01-ikun-front.mp4) | [![舞蹈](assets/demos/02-selei-thumb.png)](assets/demos/02-selei-front.mp4) |
| **舞台角色动作** | **手势与步伐** |
| [![舞台角色动作](assets/demos/03-test2-thumb.png)](assets/demos/03-test2-front.mp4) | [![手势与步伐](assets/demos/04-test3-thumb.png)](assets/demos/04-test3-front.mp4) |

想自己试跑，可以用仓库里的 [示例素材](assets/example/example.mp4)。

## 快速开始

1. 在 64 位 Windows 10 / 11 上完整解压 `FlowHMR-Windows.zip`，进入解包后的 `FlowHMR` 文件夹，双击 `FlowHMR.exe`。基础包自带 Python、界面组件和 FBX 导出组件。
2. 点右上角 **运行环境**，按上表下载并启用匹配的 CUDA、ROCm 或 Intel XPU 环境；也可选择 **CPU**。使用 GPU 时先安装兼容的显卡驱动。已经安装的 CUDA 12.6 / 12.9 环境可以继续使用。
3. 打开 **模型**，点 **下载全部公开模型**，也可以逐项下载。公开模型会校验后放到 `models/`；SAM 3D Body 和 VGGT-Omega 由魔搭提供。不需要手指精修时，可以跳过 HaMeR。需要登录的官方模型按下表取得。
4. 把视频拖进软件，选择要处理的人物和帧范围，再开始生成。完成后可先预览，再从菜单导出 FBX、VMD、VRMA 或 NPZ。

已安装的便携版会在后台检查版本。也可以点击语言菜单旁的 **检查更新**，查看发布说明、手动导入更新包或选择历史版本。网络连不上 GitHub 时仍可正常使用本机版本。

需要人物交叉优化或躯干动作优化时，在「模型」中逐项下载 **SAM 2.1** 或 **FlowHMR 躯干模型（base）**。检查原片地面倾角时，可下载 **GeoCalib · 图像重力** 后重算相机。

### 官方模型该下载哪个？

先登录 [MANO 官网下载页](https://mano.is.tue.mpg.de/download.php)。**在上一步安装的公开模型之外，基础动捕只需下表任意一个官方包。已有 `mano_v1_2.zip` 就不必再下中性包。** 如果两种都装了，默认优先使用中性体型。

| 用途 | 官网下载项 | 手动解压到 |
| --- | --- | --- |
| 可用于基础动捕的中性体型 | **Extended SMPL+H model**（AMASS），`smplh.tar.xz` | `models/body_models/smplh/` |
| 可用于基础动捕的男性、女性体型；也包含手指精修所需的 MANO 文件 | **Models & Code**，`mano_v1_2.zip` | `models/` |

下载后，点击 **模型 → 导入模型压缩包…**，直接选择 `mano_v1_2.zip` 或 `smplh.tar.xz`。软件会自动解压、识别模型并安装到正确位置，保留原压缩包；模型面板会显示哪些模型组已就绪、哪些仍缺文件。如果已经解压过，也可以点击 **导入已解压文件夹…**，选择解压后的文件夹。

使用手指精修时，需同时安装 `mano_v1_2.zip` 中的 MANO 文件和公开的 **HaMeR** 模型；HaMeR 可从对应一行下载，也包含在 **下载全部公开模型** 中。

手动安装的完整目录结构、下载来源和模型用途见 [模型文件说明](models/README.md)。

## 帮助与项目来源

- [Windows 使用、升级和源码构建说明](docs/windows.md) · [报告问题](https://github.com/xiaoerofficial021-collab/FlowHMR-Windows/issues/new)
- [维护界面语言](docs/localization.md)
- [MCP 服务使用说明](docs/mcp.md)
- [FlowHMR 官方项目页](https://flowhmr.github.io/) · [上游推理与训练资料](https://github.com/flowhmr/flowhmr#readme) · [上游论文引用格式](https://github.com/flowhmr/flowhmr#citation)

动作重建基于 Zhanke Wang 等人的 **FlowHMR: Physically Plausible Motion Capture from Video**。用于研究时请引用[原论文](https://arxiv.org/abs/2610.03691)。FlowHMR 源码采用 [Apache-2.0](LICENSE)；第三方组件和模型按各自的许可分发，详见发行包内的 `THIRD_PARTY_NOTICES.md` 和[上游模型卡](https://huggingface.co/fafsaf1/flowhmr-0.46B)。
