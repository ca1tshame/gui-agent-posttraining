<div align="center">

# GUI Agent Post-Training

**面向 Qwen3-VL 多模态 GUI Agent 的策略后训练（SFT / RFT / PPO-Clip 在线 RLOO）、过程验证与算子加速**

[**English**](README.md) · [**简体中文**](README_CN.md)

<p>
  <a href="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml"><img src="https://github.com/ca1tshame/gui-agent-posttraining/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Backbone-Qwen3--VL--8B-blue" alt="Qwen3-VL-8B" />
  <img src="https://img.shields.io/badge/Dev--19_V7@35-15%2F19_(78.9%25)-2563eb" alt="OpenApps Dev-19 V7@35 15/19" />
  <img src="https://img.shields.io/badge/OpenApps_Heldout-7%2F12_(p%3D0.016)-indigo" alt="OpenApps Heldout 7/12" />
  <img src="https://img.shields.io/badge/fastPE-5.75x_Train_%7C_50.8x_Infer-teal" alt="fastPE Speedup" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="Apache-2.0" />
</p>

<p>
  <a href="#图表总览">图表总览</a> •
  <a href="#核心技术亮点">核心亮点</a> •
  <a href="#系统架构">系统架构</a> •
  <a href="#核心实验结果">核心结果</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="#文档导航">文档导航</a>
</p>

</div>

**视航 Compass · 笔记本上的持续学习** · [方法与失败案例](docs/local_compass.md) · [复算](eval/local_routing.py) · [脱敏记录](results/compass/) · [跨应用复算](eval/commute.py)

48 个新科研请求中，相同预览机制下扩充历史，正确交付从 **23 增至 37**，而简单 CPU 基线达 **36** 且更快。隔离试验里刻意盲批，46 次写入中仍有 9 次错误，不能无人值守。[对照与边界](docs/local_compass.md#fresh-cross-app-requests)。

Chrome 实际选读 130 组新题，每组四篇。旧 2B 选对 87 组，新 2B 选对 92 组，GUI-Owl 4B 选对 100 组。追加的记忆路由在**同一批题**选对 104 组，中位延迟比 4B 低，尾延迟反而更高。尚不能证明蒸馏本身带来稳定收益。另测了从全库查出处、手册导航和跨应用交付，不把四选一的分数当作任务成功率。

**本地科研助手实验（RTX 4070 Laptop，8 GB）** · [方法、边界与实测](docs/local_research.md) · [离线代码](researchdesk/) · [逐题复算与汇总校验](eval/local_research.py)

在书架名规则无法唯一判断的 570 篇论文中，更新分类器后从 271 篇提高到 294 篇，近邻检索也对了 294 篇。[两届论文复验](docs/local_research.md#when-two-retrieval-methods-disagree)中，128 个检索分歧难例上近邻答对 63 个，更新后的分类器答对 46 个。新视觉适配器没有超过原版。会议主题只是偏好代理，并非个人使用收益。

**[文献初筛与难例对照](docs/local_screening.md)** · 安装 `desk` 依赖后运行 `python -m researchdesk.screen --demo`。在 12 个新综述的历史决定回放中，阅读预算为 10% 时，加入摘要使宏平均找回率从 58.41% 提高到 65.56%。排除强规则优先找到的论文后，分类器未超过规则融合。

**[跨批次初筛](docs/local_screening.md#does-this-transfer-to-newer-publications)** · 用 `--previous` 只沿用明确判断。留出较新年份的论文评估，更新后的分类器平均查准率为 17.77%，规则融合为 17.50%。在各规则优先推荐的清单之外，未见可靠增益。

---

围绕 **`Qwen3-VL-8B-Instruct`** 打造的多模态桌面 GUI Agent 后训练、状态转移验证与视觉算子加速工程体系 *（原仓库名：`GUI-Transition-Verifier`）*。

> **姊妹仓库：** [**MiniMind-O Action**](https://github.com/ca1tshame/minimind-o-action) —— 探索互补的端侧轻量级路线：从零预训练 **63.9M 语言主干**（`3.61B` tokens）+ 冻结 SigLIP2（`5/6-Tile` 局部高清融合）。

---

## 图表总览

<p align="center">
  <img src="assets/benchmark_overview.png" alt="策略 SFT、安全验证与 fastPE 加速核心实验汇总" width="96%" />
</p>

> *上图汇总了 [`results/`](results/) 中的独立评测结果（不同实验配置分列，非实时交互录像）。当从集群 OpenApps Dev 评测采集到脱敏轨迹帧后，可通过 [`tools/record_openapps_gif.py`](tools/record_openapps_gif.py) 直接生成带动作标注的真实执行 GIF。*

---

## 核心技术亮点

* **闭环策略 SFT 与语义树分叉 RFT（`rl/`、`policy/`）**：构建 `4,534` 条防泄漏多应用轨迹（`M3 SFT`：`Dev 0/19 → 10/19 [52.63%]`，`Heldout-12 0/12 → 7/12 [58.33%, p=0.016]`）。V6（`v0.3.0`）实现多进程 SQLite 隔离并行采样（峰值显存 `17.87–18.32 GiB`）与动作语义树剪枝，剪除 **`69.14%`（`112/162`）** 单语义冗余节点并挽救 **`18/64`** 分叉轨迹；**`V6-RFT Ep2`** 将 Dev-19 提升至 **`12/19（63.16%）`**（`25` 步）与 **`14/19（73.68%）`**（`35` 步），并将一次性盲测 `Fresh-Holdout-14` 从 `4/14` 提升至 **`5/14（35.71%）`**。
* **技能补齐 SFT、`Pass@4` 预筛与 PPO-Clip 在线 RLOO（`rl/`、`v0.4.0`）**：汇集 `7,172` 条多重防泄漏训练样本（`1,154` 条 V6 Pass 1+2 自采正样本 + `2,944` 条仅 Train 缺口专家轨迹 + `3,074` 条干净 `M3` 回放），验证从 `M3 Ep2` 重训 2 轮优于从 `V6-RFT Ep2` 续训 1 轮（Dev-19 `@35` **`15/19 [78.95%]`**、`46/55 [83.64%]` vs `11/19`、4 次循环熔断；原生删除子任务率 **`31.25% → 62.50%`**）。随后以 **`Pass@4`** 从 36 题中筛出 **`18` 道高方差题池**，通过双 LoRA **PPO-Clip 在线 RLOO（`ε=0.2`、`K3` KL `β=0.04`、跳过全通纯效率组）** 在 Dev-19 保持 `15/19` 并实现 `0` 重复滞留，并在程序化盲测 `v7_procedural_blind_20`（`n=20`）相对 `V7-SFT` **净收回 `+10.0 pp`（`2W/0L`）与最高子任务完成率 `31/61（50.82%，+16.39 pp）`**；同时如实保留 RLOO Round 1 `45.7×` KL 漂移（`0.00901 → 0.41157`）与 V6 小样本 `Tree-DPO` 回退分析。
* **状态安全验证与过程奖励**：针对类别失衡提出样本级加权与无交叉项 `Adapter Soup` 融合，五分类安全测试 Macro-F1 由 `47.09%` 升至 **`68.77%`**（良性误报 **`0/265`**）；训练四分类 PRM（Macro-F1 **`81.04%`**），并将过程验证迁移至 OpenApps 实现有效进展步骤误报率 **`0.14%`**。
* **单底座双 LoRA 路由与反馈控制**：在同一 `Qwen3-VL-8B` 底座上动态切换策略与验证适配器，结合 7 状态防误重试控制器实现受控多步任务 **`24/24`** 通过。
* **`fastPE` 视觉算子重写与级联推理**：将非重叠 `Conv3d` Patch Embedding 重写为代数等价的 `F.linear`，分别在训练微批实现 **`5.75×`** 加速、在安全推理 P50 实现 **`50.8×`** 加速（置信度 BF16 级联回退达 **`24.12×`** 且高危劫持零漏报）。

---

## 系统架构

```mermaid
flowchart LR
    A["数据治理与防泄漏防火墙"] --> B["Qwen3-VL 策略 LoRA SFT (M3 / V7)"]
    B --> C["动态微批并发 GUI 采样"]
    C --> D["语义树分叉与 Pass@4 难易筛题"]
    D --> E["双 LoRA PPO-Clip 在线 RLOO 与过程验证"]
    B --> E
    E --> F["统计检验与评测审计"]

    G["视觉 Patch 算子重写<br/>Conv3d → F.linear (fastPE)"] -.->|"训练 5.75x / 推理 50.8x"| B
    G -.->|"2.6s 动态微批"| C
```

---

## 核心实验结果

| 评测任务 / 模块 | 基线 | 本仓库方案 | 评测范围与必要限定说明 |
| --- | --- | --- | --- |
| **OpenApps Dev（`n=19, @25`）** | `10/19`（`M3 SFT`，子任务 `37/55`） | **`12/19`（`63.16%`，`V6-RFT Ep2`）** | 官方子任务 `40/55`，vs `M3` `2W/0L`（`p=0.5`）；V6 `RLOO R1` 子任务 `42/55`（`11/19`，`389` 步）；`M0` 为 `0/19` |
| **OpenApps Dev（`n=19, @35`）** | `14/19`（`V6-RFT Ep2`，`41/55`） | **`15/19`（`78.95%`，`V7 PPO-RLOO R0`）** | 子任务 **`46/55`（`83.64%`）**，`0` 重复滞留，vs `V6-RFT` `1W/0L`（`p=1.0`，未达显著）；原生删除子任务 `31.25% → 62.50%`（Dev 锚点） |
| **OpenApps Heldout-12（`n=12, @25`）** | `0/12`（`0.00%`，`M0`） | **`7/12`（`58.33%`，`M3 SFT`）** | V5 一次性冻结评测（零调参），vs `M0` `p=0.016` |
| **OpenApps Fresh-Holdout-14（`n=14, @25`）** | `4/14`（`28.57%`，`M3 SFT`） | **`5/14`（`35.71%`，`V6-RFT Ep2`）** | V6 一次性新盲测（`seed=919`），`1W/0L`（`p=1.0`，未达统计显著）；仅公开聚合统计 |
| **Procedural Blind-20（`n=20, @35`）** | `5/20`（`V6-RFT`，`28/61`）/ `3/20`（`V7-SFT`，`21/61`） | **`5/20`（`25.00%`，`V7 PPO-RLOO R0`）** | 子任务最高 **`31/61（50.82%）`**；vs `V7-SFT` `+10.0 pp`（`2W/0L`，`p=0.5`）；解耦程序化 OOD（`seed=923`，非显著） |
| **语义树分叉去重（`n=162` 探测）** | 朴素同控件抖动分叉占 `73.3%` | **剪枝 `69.14%`（`112/162`）** | `50` 节点真分叉并挽救 `18/64` 轨迹；收益来自 `RFT+回放` 联合训练（`Tree-DPO` 回退，见 [局限说明](docs/LIMITATIONS.md)） |
| **RSWT 五分类安全测试（`n=966`）** | `47.09%` Macro-F1 | **`68.77%` Macro-F1** | 无交叉项 `Adapter Soup` 融合；良性误报 **`0/265`** |
| **OpenApps 过程验证（`n=936`）** | 零样本 `66%–90%` 误报 | **`0.14%` 有效进展误报** | 仅指有效进展步骤误报率；语义错类召回偏低（`7.5%`）且在线三臂未提点（见 [局限说明](docs/LIMITATIONS.md)） |
| **`fastPE`（`Conv3d → F.linear`）** | 训练 `32.91s` / 推理 P50 `7,524.8 ms` | **训练 `5.75×` / 推理 `50.8×`** | 分别测于策略训练（梯度余弦 `0.9768`）与安全推理配置；级联回退 `24.12×` |

---

## 快速开始

仓库内置全部 CPU 单元测试与统计复算脚本，无需 GPU 或模型权重即可在 5 秒内运行验证：

```bash
git clone https://github.com/ca1tshame/gui-agent-posttraining.git
cd gui-agent-posttraining
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -B tools/audit_repo.py                  # 隐私与防泄漏合规检查
python -B -m pytest -p no:cacheprovider -v     # 运行 CPU 单元测试套件
python -B -m eval.v5_recompute                 # 从 results/ 复算 V5 全部置信区间、McNemar p 与 F1
python -B -m eval.v6_recompute                 # 复算 V6 RL、语义树分叉与 Fresh-Holdout-14 指标
python -B -m eval.v7_recompute                 # 复算 V7 SFT、Pass@4 筛题、PPO-RLOO 与 Blind-20 指标
```

> 完整 GPU 训练、双 LoRA 服务与在线 OpenApps 评测依赖本地 `Qwen/Qwen3-VL-8B-Instruct` 权重（`pip install ".[all]"`）及外部 Playwright + BrowserGym + OpenApps 环境，详细命令见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。

---

## 文档导航

- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)：完整 V5/V6/V7 轮次与算法消融表（SFT、语义树分叉 RFT/DPO、`Pass@4` 筛题与 PPO-Clip 在线 RLOO）、`Fresh-Holdout-14` 与 `Blind-20` 对照、Dev-936 混淆矩阵、`fastPE` 数值对齐与 GPU 启动命令。
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)：V7 累计轮次过拟合与 Round 1 KL 漂移排障、长度归一化 DPO 共享前缀梯度残差机制审计、`batch=1` 类别权重抵消、在线 Verifier 未涨点与小样本 Wilson 区间。
- [`results/`](results/)：由 [`eval/v5_recompute.py`](eval/v5_recompute.py)、[`eval/v6_recompute.py`](eval/v6_recompute.py) 与 [`eval/v7_recompute.py`](eval/v7_recompute.py) 直接校验的匿名化实验结果 JSON。

**开源协议：** 代码采用 Apache-2.0（[`LICENSE`](LICENSE)），权重与界面截图不随仓分发；OpenApps 环境遵循 CC BY-NC 4.0。
