# MiniMax-H3 (Pruned GGUF) + ComfyUI on Kaggle (2 × Tesla T4)

在 Kaggle 免费算力（2 × Tesla T4，每周 30 小时）上一键部署 **MiniMax-H3 剪枝量化版（GGUF）+ ComfyUI**，支持**原生视频 + 立体声音频同步生成**，并通过 Cloudflare Tunnel 提供外网访问链接。

> One-click Kaggle notebook to run **MiniMax-H3 Pruned GGUF** with **ComfyUI** on free 2 × Tesla T4 GPUs, complete with `aria2c` multi-threaded resumable downloads, low-VRAM optimization, and a Cloudflare Tunnel web UI.

---

## 亮点 / Features

- **避开 Kaggle `/kaggle/working` 19.5 GB 限制**：ComfyUI 与全部权重安装到 `/tmp/ComfyUI`（实测可用空间充裕），输出目录软链接回 `/kaggle/working/comfy_output` 便于右侧 **Output** 面板下载。
- **16 线程 `aria2c` 断点续传 + 大小校验**：自动跳过已下载文件，避免 Hugging Face 未登录限速假死或损坏文件。
- **端口就绪检测 + Cloudflare Tunnel**：等待 `127.0.0.1:8188` 真正可访问后再输出临时 HTTPS 链接，减少刚点开就遇到 `502` 的情况。
- **适配 T4（`CC 7.5`）低显存模式**：自动以 `--lowvram --reserve-vram 1.0 --dont-upcast-attention` 启动，预装 `ComfyUI-GGUF`、`ComfyUI-MultiGPU`（支持双 T4 分模块放卡）与 `ComfyUI-Manager`。

---

## 模型清单（合计约 `28.6 GiB`）

| 组件 | 仓库 | 默认文件 | 实测大小 |
| :--- | :--- | :--- | :--- |
| 主模型 (UNet / GGUF) | `Abiray/MiniMax-H3-Pruned-GGUF` | `MiniMax-H3-FL2VA-Pruned-Q4_K_M.gguf` | `10.77 GiB` |
| 文本编码器 | `Comfy-Org/MiniMax-H3` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `14.61 GiB` |
| 视频 VAE | `Comfy-Org/MiniMax-H3` | `minimax_h3_video_vae_int8_convrot.safetensors` | `2.62 GiB` |
| 音频 VAE | `Comfy-Org/MiniMax-H3` | `minimax_h3_audio_vae_fp32.safetensors` | `0.56 GiB` |

> 在 Cell 3 中可将 `QUANT` 切换为 `Q3_K_M`（约 `8.9 GB`）以进一步降低内存/显存占用，或将 `VARIANT` 切换为 `Ref2VA`。

---

## 快速开始 / Quick Start

1. 在 [Kaggle](https://www.kaggle.com/code) 新建一个 Notebook，菜单 **File → Import Notebook** 上传本仓库的 `minimax_h3_comfyui_kaggle_t4.ipynb`。
2. 右侧 **Session options**：
   - **Accelerator**：`GPU T4 x2`
   - **Internet**：`On`
3. 点击 **Run All**，等待 Cell 1–4 完成环境安装与模型校验。
4. 在 **Cell 5** 输出中找到 `https://xxxx.trycloudflare.com` 链接并打开（**首次通过免费隧道加载前端资源需等待约 15–20 秒**；期间保持 Cell 5 运行不要停止）。
5. 进入 ComfyUI 网页后：
   - 打开 **Templates → MiniMax H3: Text to Video**（`video_minimax_h3_t2v`）；
   - 进入 `Text to Video (MiniMax H3)` 子图，添加 **`Unet Loader (GGUF)`**，选中 `MiniMax-H3-FL2VA-Pruned-Q4_K_M.gguf`，将其 `MODEL` 输出接到 **`If/Else Switch (Model)`** 的 `on_false` 输入；
   - 核对以下 3 个加载器均已指向已下载文件：
     - `Load CLIP`（`type = "minimax"`）：`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
     - `Load VAE`（视频）：`minimax_h3_video_vae_int8_convrot.safetensors`
     - `Load VAE`（音频）：`minimax_h3_audio_vae_fp32.safetensors`
   - 选中并 Bypass（`Ctrl+B`）以下 4 个未使用的可选节点：`Load Diffusion Model`、`Load LoRA`、`Load Latent Upscale Model`、`MiniMax H3 Latent Upscale With Model`（保持 `turbo_mode = false`、`enable_latent_upscale = false`）；
   - 建议先用 **16:9 / `0.30MP`（`736×416`）、`2.0s`、`10` 步（`res_multistep` / `simple`）** 测试跑通。

---

## T4 实测基准 / Verified Benchmark

在 Kaggle 免费 **Tesla T4**（单卡运行，`LOW_VRAM` + `DynamicVRAM`）上端到端实测通过：

| 参数 | 实测配置 |
| :--- | :--- |
| 分辨率 | `16:9` / `0.30MP`（`736×416`，32 的倍数） |
| 时长 / 帧率 | `2.0s` @ `24fps` |
| 采样器 / 步数 | `res_multistep` + `simple` / `10` steps（`denoise = 1.00`） |
| 端到端耗时 | **`872.89s`（约 14.5 分钟）**，输出 `MiniMax_H3_00001_.mp4` |

---

## 双卡 T4 分模块配置 / Dual-GPU Split (`ComfyUI-MultiGPU`)

默认情况下 ComfyUI 只使用 `cuda:0`（单张 T4），另一张 `cuda:1` 空闲。本笔记本已预装 [`ComfyUI-MultiGPU`](https://github.com/pollockjj/ComfyUI-MultiGPU)（支持 **DisTorch2**），推荐按以下方式拆分：

| 模块 | 推荐加载节点 | `device` | 占用估算 |
| :--- | :--- | :--- | :--- |
| 主模型 (GGUF) | `Unet Loader (GGUF)`（保持默认） | `cuda:0` | ~`10.77 GiB` |
| 文本编码器 | `CLIPLoaderMultiGPU`（或 `DisTorch2` 版） | `cuda:1` | ~`14.61 GiB`（略紧时用 DisTorch2 溢出少许层到内存） |
| 视频 / 音频 VAE | `VAELoaderMultiGPU`（或 `VAELoaderDisTorch2MultiGPU`） | `cuda:1` | ~`2.62 GiB` + `0.56 GiB` |

> **效果说明**：分卡后可大幅减少单卡反复卸载/重加载权重，显著降低 OOM 风险；两张卡是**接力干活**（文本编码阶段 `cuda:1` 工作，采样阶段 `cuda:0` 工作），并非算力直接 ×2。

---

## 注意事项 / Notes

- **磁盘与会话**：模型在 `/tmp` 下，会话结束后会自动清空；成品请及时从 `/kaggle/working/comfy_output` 下载。
- **算力配额**：Kaggle 免费账号每周有 30 小时 GPU 配额，不用时请及时关闭会话。

---

## 免责声明与致谢 / Credits

- 模型权重版权归各原始作者/机构所有，本仓库仅提供部署 Notebook 与说明，**不包含任何模型权重**：
  - [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
  - [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)
  - [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)
  - [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
  - [Abiray/MiniMax-H3-Pruned-GGUF](https://huggingface.co/Abiray/MiniMax-H3-Pruned-GGUF)
- 本项目脚本采用 [MIT License](LICENSE) 开源。
