# 360°-JEPA Minimal PyTorch Reproduction & 14-Slide 1:1 Editable Group-Meeting PPTX

<p align="center">
  <img src="assets/social_preview.png" alt="360°-JEPA Minimal PyTorch Reproduction" width="860" />
</p>

> 📺 **配套 B 站 2 分半零公式直觉视频（`@nn思嗒嘀`）**：[AI看360°全景为何一抬头就瞎？2分半零公式看懂360°-JEPA球心破局！(BV17VSFzMEgZ)](https://www.bilibili.com/video/BV17VSFzMEgZ/)  
> 📄 **原论文**：*360°-JEPA: Latent Prediction Is All You Need* (`arXiv:2612.22573v2`)  
> 💡 **开源说明**：截至本仓库发布时，原论文官方训练代码暂未释出。本仓库将视频全部三维直觉画面与正片省略的底层数学公式（Section 4.1–4.4 Equations 1–6）、超参数（Section 5.1）完整整理为 **14 页 1:1 原生可编辑组会汇报 PPTX + ~90 行核心逻辑的 PyTorch 公式级极简参考复现 + 单卡 GPU 实跑全流程数据**。

---

## 🎁 本仓库包含的核心资料

| 序号 | 文件路径 | 用途说明 |
|---|---|---|
| **1️⃣ 14页 1:1 原生可编辑组会 PPTX（主力推荐）** | [`slides/360_JEPA_1to1_Editable_GroupMeeting.pptx`](slides/360_JEPA_1to1_Editable_GroupMeeting.pptx) | **14 页 1:1 视频同款原生可编辑组会 PPTX**（所有卡片、进度条、16 档纬度权重柱状图、单卡环形仪表盘、公式代码速查表均为原生 PowerPoint 矢量形状与可编辑文本框，含完整逐页演讲者备注，直接拿去组会讲；另保留 6 页速览版 [`slides/360_JEPA_6Page_GroupMeeting.pptx`](slides/360_JEPA_6Page_GroupMeeting.pptx)） |
| **2️⃣ 极简复现源码** | [`minimal_360_jepa.py`](minimal_360_jepa.py) | **~90 行核心 PyTorch 公式级复现**（不改一行标准 `ViT` 结构，完整实现球心射线对齐、经度循环双线性采样、立体角加权损失与零开销推理） |
| **3️⃣ 交互式 Notebook & 单卡实跑数据** | [`360_jepa_interactive_demo.ipynb`](360_jepa_interactive_demo.ipynb)<br>[`run_single_gpu_benchmark.py`](run_single_gpu_benchmark.py)<br>[`single_gpu_run_data.json`](single_gpu_run_data.json) | 一键运行验证双路非对称输入、方向重合度 `0.254 → 1.000`、16 档纬度权重 `10.15 : 1` 与单卡 `4.23 GB` 峰值显存实跑数据 |

---

## 🧠 从视频三维直觉到底层数学公式与代码的一一对照

视频里我们用**零公式三维直觉**讲透了三个训练巧思；如果你想深抠底层数学细节，对照下表 1 分钟就能把全部公式与代码串起来：

| 视频里的三维直觉 | 论文公式 (`Eq. 1–6`) | 对应 [`minimal_360_jepa.py`](minimal_360_jepa.py) 实现 |
|---|---|---|
| **巧思 ① · 坐进球心转椅正对看**<br>相机原地转动时球心不变、零遮挡、无需深度，直接找回正立视角对应方向 | $u_i^T = R_T^{-1} R_S u_i \in \mathbb{S}^2$ | `u_t = torch.einsum("bij,nj->bni", r_rel, u_student)` |
| **巧思 ① · 左右边缘首尾接成环**<br>全景图最左列 (`-180°`) 与最右列 (`+180°`) 在脑后紧挨，左右各补 1 列消除接缝断层 | $\pm\pi$ 经度循环补列 + 双线性插值 + `LayerNorm` | `z_pad = torch.cat([z_teacher[..., -1:], z_teacher, z_teacher[..., :1]], dim=-1)`<br>`F.grid_sample(z_pad, sample_grid, mode="bilinear")` |
| **巧思 ② · 给头顶极区挤掉 10 倍假面积泡沫**<br>拒绝 `.mean()` 一人一票吃大锅饭，按球面真实面积 $\cos\phi$ 打折计分（赤道 `1.00` vs 头顶 `0.10`） | $w_i = \cos\phi_i$<br>$D(S) = \frac{\sum_{i\in S} w_i \ell_i}{\sum_{i\in S} w_i}$ | `w = torch.cos(phi)`<br>`d_s = (w_s * ell_s).sum(dim=-1) / w_s.sum(dim=-1)` |
| **巧思 ③ · 遮挡填空 + 歪脖子脑内纠偏双特训**<br>不仅猜被挡住的块 $M$，连没遮住但被拉成“面条”的可见块 $C$ 也必须掰正对齐（单靠纠偏极区分数 `33.0 → 46.1`） | $\mathcal{L} = D(M) + 0.5\,D(C)$ | `loss = (d_masked + 0.5 * d_visible).mean()` |

<p align="center">
  <img src="assets/fig01_swivel_chair_and_ring.png" width="49%" />
  <img src="assets/fig02_dual_training_exams.png" width="49%" />
</p>

---

## ⚡ 单卡 GPU 实跑 4 站数据流核验（[`single_gpu_run_data.json`](single_gpu_run_data.json)）

<p align="center">
  <img src="assets/fig03_single_gpu_4stations.png" alt="Single-GPU 4-Station Real Run Data" width="860" />
</p>

| 流水线站点 | 输入 / 配置 | 实跑输出形状 / 核心指标 | 工程意义 |
|---|---|---|---|
| **第 1 站 · 双路喂图省算力** | 歪头学生路 `512×256`（50% 遮挡）<br>正立老师路 `768×384`（左右各补 1 列） | 学生仅编码 `[B, 256, 1024]`<br>老师切出 `[B, 1024, 24, 50]`（1152 块） | 学生路省下一半编码算力与显存；老师路提供高密无缝参考 |
| **第 2 站 · 球心视线一一配对** | `60°` 与 `85°` 大倾角俯仰旋转 | 平面硬对齐余弦 `0.2539` → **球心对齐 `1.0000`** | 彻底消除大倾角“拉面条”错位与跨接缝跳变 |
| **第 3 站 · 16 档纬度权重挤泡沫** | 16 行纬度带立体角权重 | 赤道行 `0.9952` / 极区第 0 行 `0.0980`（**`10.15 : 1`**） | 自动压低极区拉伸泡沫选票，防止梯度被极区带偏 |
| **第 4 站 · 单卡硬件账单 & 零开销上线** | 24 层 `ViT-L` + 12 层 `Predictor` (`bf16`, `batch=2`) | **峰值显存 `4.23 GiB` (`4,327.82 MiB`)**<br>**裸 `ViT` 推理耗时 `50.69 ms`（`+0` 新增参数）** | `< 10 GB` 消费级单卡轻松跑通；训完拆掉老师与预测器脚手架，上线零额外负担 |

<p align="center">
  <img src="assets/fig04_zero_overhead_results.png" alt="Zero-Overhead Results" width="860" />
</p>

---

## 🚀 快速运行

```bash
pip install torch
python run_single_gpu_benchmark.py
```

或者直接用 Jupyter 打开 [`360_jepa_interactive_demo.ipynb`](360_jepa_interactive_demo.ipynb) 逐单元格交互验证！如果这套可视化、PPTX 与极简复现帮你省下了啃论文的时间，欢迎点个 **Star ⭐** 支持持续更新！
