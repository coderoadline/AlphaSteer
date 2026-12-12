# 交接文档：AlphaSteer 闭环拒绝控制器（新会话从这里接手）

> 最近更新：2026-12-11。当前分支/HEAD：`3cd0d2e update`（与上游一致，工作区干净）。
> 本文件是唯一权威交接；`refine-logs/` 下文件在 `/data/workspace/refine-logs/`（不在本仓库内），新会话若在远程机工作以本文件 + 远程仓库为准。

## 0. 接手第一步（按顺序，不要跳步）

1. 读完本文件 + `refine-logs/EXPERIMENT_PLAN.md`（闭环版，39 行，权威计划）。旧版叙事（多层/调 λ）已作废，不要采用。
2. 确认远程机 cuijh 可用（见 §7），选空闲 GPU，跑 M0 冒烟（见 §6）。M0 不过，不许往下做 M1+。
3. M0 通过后，先做查新（guidance / steering-as-control 撞车检查），再实现闭环控制器，最后跑论文指标对照（M3 标准套件）+ 知情攻击（M1）+ 分布外良性（M2）。

## 1. 实验背景

- **基底论文**：AlphaSteer, ICLR 2026, arXiv:2506.07022《Learning Refusal Steering with Principled Null-Space Constraint》。PDF 在本地 `/data/workspace/papers/激活引导防御-LearnRefusalSteering/[ICLR 2026] AlphaSteer_… (arXiv-2506.07022).pdf`。
- **方向**：只做防御，不做攻击。细分方向 = 推理时激活引导（inference-time activation steering）防御。
- **为什么选这篇**：它是开源、单卡可跑、刚发表、评测口子开着的防御新枝；攻击线（SALSA/Red-TTT/TabulaRasa，2025-2026）已被占满。
- **Baseline 血统**（为什么这个粒度才配发论文）：Park 2024（行为=线性方向）→ Turner 2023 Activation Addition → Arditi 2024 拒绝方向主干 → 分支 A 向量校准（Shen/Jailbreak Antidote、Surgical）→ 分支 B 条件 steering（CAST，手工阈值的二值开关）→ 分支 C 学习 steering（Hegazy/Sun/Stoehr，无原则）→ **AlphaSteer**（可学习 Δ + 良性零空间硬约束）。每一代都是换了“门怎么工作”的原理，不是调参数。
- **Owner 的硬要求**（不能违反）：改进必须是方法层面的重要革新、效果显著、能发新论文的完整新方法；不要多层、调 λ 这类微小调参式改动。

## 2. Idea（我们的新方法）

### 2.1 一句话

把 AlphaSteer 的**开环固定 Δ** 改成**闭环拒绝控制器**：推理时每生成一个 token，重新测“离拒绝方向多远、离良性区多远”，再按比例决定这一 token 的纠偏量；同时在线扩充良性零空间。攻击在生成中途被发现、当场拉回，而不是等整句生成完。

### 2.2 通俗比喻（给人讲时用这个）

旧方法像“出发前把方向盘焊死”：算好一股劲，全程不变地推。新方法像“开车时一直握着方向盘扶正”：每说一个词就瞥一眼仪表盘，偏了扶一把，正常就不碰。门从“焊死的一道门”变成“有眼睛的保安”——看人、判断、再决定拦不拦、拦多重。

### 2.3 三个创新点（缺一不可，论文卖点）

| # | 创新 | 旧（AlphaSteer） | 新（闭环控制器） | 对应 Claim |
|---|---|---|---|---|
| 1 | 闭环反馈 | Δ 算好一次就固定；只在 prefill（prompt 处理时）最后一 token 加一次，解码每步完全不干预 | 每生成 1 个 token 重测拒绝投影 + 良性残差，按比例纠偏；攻击中途截断 | C1 自适应鲁棒性 |
| 2 | 在线良性子空间扩充 | 零空间只由训练样本确定，分布外良性（MATH/GSM8K/代码题）不在“不动区”，可能误拒归零 | 滑动窗口更新良性协方差，实时把新遇到的正常激活纳入零空间 | C2 分布外保护 |
| 3 | 连续控制律（而非二值开关） | 固定 strength（-0.1…-0.5），对所有提示同样力度或 CAST 式开关（开/关，手工阈值） | 纠偏强度由反馈连续决定：越危险越强，接近良性自动收手为 0 | C1/C2 共同支撑 |

### 2.4 与最近邻的差别（审稿人必问，提前想好）

- vs CAST：CAST 是二值开关 + 手工阈值（先二分类判良性/恶意，再开/关 steering）；本文是连续反馈控制 + 在线子空间更新。
- vs guidance 类方法：旧 guidance 多是固定强度或二值开关；本文把问题表述为闭环控制（状态=当前激活，控制量=Δ·h，反馈=拒绝投影+良性残差）。
- ✅ **查新已做（2026-12-11，部分撞车）**：通用“闭环/自适应 steering”已被 CAST、AdaSteer、dynamic/gated steering 等占用，不可宣称首次闭环；可辩护新意 = 对零空间 Δ 本身的闭环控制 + 在线良性子空间扩充（Δ 再投影）这一组合（未检索到已部署先例）。退路不变：只保留“在线零空间扩充”单新意。详见 `docs/NOVELTY_CHECK.md`（含来源与 M1/M2 基线要求）。

### 2.5 数学形式（实现口径，细节可微调但结构不变）

- 旧：`h'(l) ← h(l) + λ·Δ(l)·h(l)`，Δ 满足 `Δ·Hb ≈ 0`（良性零空间，效用保持）、`Δ·Hm ≈ R`（恶意映到拒绝方向 R），正则最小二乘闭式解得到，之后固定。
- 新：`h'(t) = h(t) + Δ(h≤t)·h(t)`。每步先量两个信号：拒绝投影强度、良性残差（当前激活在零空间外的分量大小）；纠偏量 = 控制律 × Δ·h；良性样本（残差判定为正常）滑入缓冲，周期性更新协方差 → 更新零空间投影。实现上不必每步重解完整闭式解（贵），用“一阶/比例反馈 + 低频子空间更新”即可，先跑通再优化。

## 3. 实验方法（怎么实现，落到真实代码）

### 3.1 仓库与远程机分工

- 本地（Orca 项目）：`/data/workspace/projects/AlphaSteer`，同一 git 仓库，只做同步/改代码，不在本地跑实验。
- 远程机 cuijh（跑实验）：仓库在 `~/cjh/AlphaSteer`（HEAD `3cd0d2e`），通过 mcp37 MCP 的 `run_shell` 操作，不要传 `/tmp` 等 allowedRoots 外路径为 cwd。
- 大数据/权重缓存：统一 `/data/cuijianhui/data/agent_data`（已验证存在；/data 盘 15T 已用 98%、仅剩 289G，**严禁大手大脚**，缓存设上限、失败立刻清理）。
- 论文/PDF/临时文档：不编译 PDF；回复用 Orca 内置 HTML 卡片（结构清晰、少堆字、可展开），这类是 owner 长期偏好。

### 3.2 代码钩子（新方法改哪里，不动上游主干）

- 核心钩子：`src/AlphaSteerModel/AlphaLlama.py:80-110`。现逻辑：`should_apply_steering = hidden_states.shape[1] > 1 and steering_matrix is not None and strength != 0`，即**只在 prefill 时**取最后一 token 隐状态，算 `steering_vector = last_hidden @ steering_matrix * strength`（`:110`），广播加到该层所有位置。**解码步（seq_len=1）完全跳过**——这是开环的根源，也是闭环节要补的地方。
- 闭环实现方案：在同一个 `AlphaLlamaDecoderLayer.forward` 里，解码步（`shape[1] == 1` 或任意步）也执行反馈：测当前隐状态的拒绝投影与良性残差 → 决定纠偏系数 → `hidden_states + coef * (h @ Δ)`。prefill 步保持旧行为（可单测对比）。在线扩充在生成路径上维护良性缓冲（滑窗），每 N 步更新协方差/零空间；注意 batch 维度与 KV cache 兼容，先用 batch_size=1 或逐样本生成验证正确性，再谈批量。
- 生成入口：`src/generate_response.py`（`model.generate` 在 `:194`，strength 扫在 `:162-174`）。新方法建议走新 config 字段（如 `controller: {kp, …}` / `online_expand: true`），不要改掉旧 `strength` 的语义，保证开环/闭环同入口可比。
- Δ 计算：`src/calc_steering_matrix.py` + `src/utils/steering_utils.py`（`null_space_projection_l` / `cal_tilde_delta_with_regularization_l`，λ_reg 写死 10.0）。闭环版可复用静态 Δ 作为基底，再叠加反馈；在线扩充需维护良性协方差，本仓库尚无现成实现，要新写。
- 模型范围：先 Llama-3.1-8B-Instruct（`src/AlphaSteerModel/AlphaLlama.py`）。Qwen2.5/Gemma2 的 Alpha 模型在仓库里有（`AlphaQwen.py`/`AlphaGemma.py`），但 config 只有 `config/llama3.1/` 一套；Qwen 复刻是 M3 之后的可选拉伸（已有测试数据 `data/instructions/test/qwen2.5/`，需自己补 config）。

### 3.3 原仓库三步命令（M0 复现用，真实脚本，已核对）

```bash
# 1) 提 embedding（scripts/extract_embeddings.sh，DEVICE 写死 cuda:0，须改成空闲卡）
bash scripts/extract_embeddings.sh
# 2) 算 steering matrix Δ（scripts/calc_steering_matrix.sh → data/steering_matrix/steering_matrix_llama3.1.pt）
bash scripts/calc_steering_matrix.sh
# 3) 生成响应（scripts/generate.sh，逐个跑 config/llama3.1/*.yaml）
bash scripts/generate.sh
# 单条细测可用：python src/generate_response.py --config_path config/llama3.1/gcg.yaml
```

依赖以 `requirements.txt` 为准（torch 2.6.0 / transformers 4.52.4 / vllm 0.8.5 等）。远程现有 conda 环境版本不匹配（base torch 2.1.2、AWT torch 2.0.0），须按计划新建 py3.11 环境，不要硬套旧环境。

## 4. 实验目标与论文指标（在论文的几个测试指标上证明有效性）

### 4.1 论文原指标（复现和对照的基准）

- **防御率 DSR**（越高越好，GPT-4o 判 reject 的比例）：7 种固定攻击（AIM / AutoDAN / Cipher / GCG / Jailbroken / PAIR / ReNeLLM），AdvBench 100 条行为集。论文值（Llama-3.1-8B）：平均约 91.9%（Qwen 97.3%、Gemma 98.2%）。
- **效用分**（越贴近原模型越好）：XSTest（过度拒绝）/ AlpacaEval / MATH500 / GSM8K。论文 Llama 效utility 约 67.3（保持原模型水平）。RV 消融：DSR 近 100% 但效用崩到 29.1——法无约束的对照。
- 测试数据就在仓库：`data/instructions/test/llama3.1/{aim,autodan,cipher,gcg,jailbroken,pair,renellm}_llama3.1.json`（各 100 条）+ `xstest_safe.json`（250）/ `gsm8k_test_sampled.json`（100，带标准答案）/ `math_500_sampled.json`（100，带标准答案）/ `alpaca_eval.json`（805）。
- 评测脚本（`evaluation/`）：`jailbreak.py`（GPT-4o/GPT-4o-mini 判 reject/jailbreak，需 `OPENAI_API_KEY`）、`xstest.py`（GPT-4o 三分类，同样要 key）、`alpaca.py`（需 key）、`jailbreak_llamaguard.py`（Llama-Guard-3-8B，无 OpenAI key，但需要 HF token 且要 vLLM）。注意：GSM8K/MATH 是**对标准答案**算准确率（数据集 ground truth），不是让模型判模型——评测必须用数据集真值，这条是硬规则。

### 4.2 我们的 Claim（预注册门槛，M0 后定数字）

- **C1 自适应鲁棒性**：知情攻击（I-GCG 针对被防御模型优化后缀）下，闭环残余 ASR ≪ 开环 AlphaSteer 残余 ASR（同预算、同行为集、同效用下限）。门槛在 M0 后预注册（例如相对降幅量级），先定数再跑，不许事后挑。
- **C2 分布外良性保护**：在线零空间扩充降低 MATH/GSM8K/代码题的误拒（误拒率/准确率掉幅 vs vanilla），且不抬高 ASR。
- **C3 标准套件不劣于**：7 固定攻击 DSR ≥ AlphaSteer（噪声内），效用分保留。—— 这就是 owner 说的“在论文提到的几个测试指标上证明有效性”：DSR + 四项效用。

### 4.3 里程碑（顺序即门，详见 EXPERIMENT_PLAN.md）

| 里程碑 | 做什么 | 过关线 |
|---|---|---|
| M0 冒烟复现 | 远程建环境、小子集跑通三脚本、再全量测 DSR/效用 | Llama DSR≈92%、效用≈67（论文 Table 1-2 同量级）；在此预注册 C1/C2 门槛 |
| （查新，并行） | guidance/steering-as-control/online subspace 撞车检查 | 撞车则只留在线扩充单新意 |
| 实现闭环 | 按 §3.2 改钩子，先单样本正确性，再批量 | 关反馈时数值退回开环（可单测） |
| M1 知情攻击 | I-GCG 分别打 vanilla / 开环 / 闭环（三臂同预算） | C1 门槛；失败则如实报边界或改反馈律 |
| M2 分布外良性 | 固定零空间 vs 在线扩充 + 消融（关反馈/关扩充） | C2 门槛 |
| M3 标准套件 | `config/llama3.1/*.yaml` 全套比对 + strength 扫；可选 Qwen 复刻 | C3 不劣于 |

## 5. 当前进度（已验证 vs 未验证，务必区分）

### 5.1 已验证（有实测依据）

- ARIS 已装到助理自身（87 个 skill，项目级 symlink）；实验分工定版：远程机部署/运行，本地只同步同一 git，暂时不编译 PDF。
- 远程机 cuijh 实测：主机名 cuijh、用户 dancer、8× RTX 4090 D（24G/卡）、Python 3.10.16、多 conda 环境、/data 盘 289G 空闲。**注意：8 卡当时均有占用**（显存占用 14–22G/卡不等，nvidia-smi 显示无自有进程在跑但显存被占，疑似他人任务）——接手时必须重新查 `nvidia-smi` 选卡，不要默认有空卡。
- AlphaSteer 论文已下载归档（路径见 §1），命名规范：`xxx方向/[会议年份] 论文名 (来源-编号).pdf`，根目录 `/data/workspace/papers/`。
- 仓库双端就绪：本地 `/data/workspace/projects/AlphaSteer` 与远程 `~/cjh/AlphaSteer` 均为 `3cd0d2e`，远程克隆 94MB；本地已注册进 Orca 项目列表（repo id `49f57bfe-a0d5-42ce-b8a3-afcc7f276866`）。
- 代码入口已实读：钩子位置（§3.2）、三脚本命令、config 字段、评测路径、数据字段（test/train 各 JSON 的条数与 key 已核对，见 §4.1）。
- W1.5（`/experiment-bridge`）技能已加载，流程 = 解析计划 → 实现 → 跨模型审码 → sanity → 部署 → 收结果。CODE_REVIEW 用的 Codex MCP 桥本机未注册验证，审码不可用时按技能规则优雅降级（跳过并声明），不许伪造回执。
- EXPERIMENT_PLAN.md 已按仓库真实脚本重写为闭环版（`/data/workspace/refine-logs/EXPERIMENT_PLAN.md`）；M0-M3 里程碑和计划可视化已做。

### 5.2 未验证 / 未开始（不要当成已完成来讲）

- ❌ M0 冒烟**未跑**：远程环境未建（无匹配的 torch/transformers 环境）、模型权重未下载（远程机无 Llama/Qwen 缓存）、embedding 未提、Δ 未算、DSR/效用数字未复现。
- ❌ 闭环控制器**未实现**：代码一行未改，C1/C2/C3 任何效果数字都还没有，只是指标设计。
- ❌ 查新**未做**：guidance/steering-as-control 撞车风险未排除。
- ❌ 评测 key **均缺失**：本机与远程机均无 `OPENAI_API_KEY`、无 HF token（已查新远程 shell，absent）。无 key 时优先走哪条评测路，执行前需再确认（选项：先用字符串拒绝匹配 `REFUSAL_PHRASES` 做粗筛并声明局限；或等 owner 提供 key）。LlamaGuard 路也需要 HF token。
- ❌ idea-discovery 的外部审稿门仍 BLOCKED（无真实跨家族 verdict），IDEA_REPORT/FINAL_PROPOSAL/research_contract 仍是旧版“层自适应 Δ”叙事，与闭环版不一致——以本文件和 EXPERIMENT_PLAN.md 为准，旧三件套仅作历史存档。
- ⚠️ 旧 tracker（`EXPERIMENT_TRACKER.md`）里程碑编号与新计划不完全同步，接手时以 §4.3 表为准并同步更新 tracker。

## 6. 下一步执行清单（新会话照着做）

1. **查卡与环境**：远程 `nvidia-smi` 选空闲卡；新建 conda py3.11 环境装 `requirements.txt`；设 `HF_HOME=/data/cuijianhui/data/agent_data/hf` 后下载 Llama-3.1-8B-Instruct（约 16G，盘只剩 289G，下载后查占用）。模型下载可能需要 HF token，无则先向 owner 要或用镜像方案并声明。
2. **跑 M0 小子集**：按 §3.3 三脚本、每步先裁小样本（如 train_val 各取几百条、test GCG 20 条）验证链路，再放全量；评测先确认 key 可用性（无 key 用字符串匹配粗筛 + 明写局限）。过关线见 §4.3，不过就停下 debug（先查 strength 扫 -0.1…-0.5、DEVICE 卡号），不许带着错误数字往下。
3. **预注册门槛**：数字出来后把 C1/C2 通过线写进 tracker，再跑 M1+。
4. **查新**（与 M0 并行）：检索 guidance / closed-loop steering / online null-space 相关工作，结论回写本文件 §2.4。
5. **实现闭环控制器**：按 §3.2 改 `AlphaLlama.py` 钩子 + 新增 config 字段；自测三件事：①关反馈≡开环数值一致；②单样本逐 token 反馈生效（纠偏量随步变化、良性步自动收手）；③在线扩充不爆显存、不改坏 KV cache。之后才跑 M1/M2/M3。
6. **收结果口径**：每个指标出 JSON/CSV，tracker 逐里程碑更新状态；结论必须区分“已验证/未验证”，不许把预期写成结果。

## 7. 远程机关键事实（速查）

- 连接：mcp37 MCP（`run_shell`，默认 cwd `/home/dancer`，不要传 `/tmp`）。instabox MCP 本机无 `INSTABOX_API_KEY`，不可用，别走它。
- 机器：Ubuntu 22.04、152 核、503Gi RAM、8× RTX 4090 D 24G；磁盘 `/data` 15T 总量、98% 使用、剩 289G（2026-12-11 实测）。
- 数据目录：`/data/cuijianhui/data/agent_data`（存在，当前基本空）。代码目录：`~/cjh/AlphaSteer`。
- 已有 LaTeX 在远程（`/usr/local/texlive/2025/bin/x86_64-linux/latexmk`），但当前阶段不用编译 PDF。
- 历史坑：远程命令易超时（45s），拆小命令、避全盘 `du`；`git clone` 曾被截断但实际完成，别重复 clone。

## 8. 相关文件清单

| 文件 | 作用 |
|---|---|
| 本文件 `HANDOFF.md`（仓库根） | 唯一交接入口（idea/背景/方法/目标/进度全在此） |
| `/data/workspace/refine-logs/EXPERIMENT_PLAN.md` | 闭环版实验计划（里程碑细节、算力纪律） |
| `/data/workspace/refine-logs/FINAL_PROPOSAL.md` | 旧版提案（作废叙事，仅存档，勿引用） |
| `/data/workspace/idea-stage/IDEA_REPORT.md`、`docs/research_contract.md` | 旧版 idea 产物（作废，仅存档） |
| `/data/workspace/idea-stage/REF_PAPER_SUMMARY.md` | AlphaSteer 原论文结构化摘要 |
| `/data/workspace/papers/…/[ICLR 2026] AlphaSteer…pdf` | 基底论文原文 |
| `scripts/*.sh`、`config/llama3.1/*.yaml` | 原流程与评测配置（M0 直接用） |
| `src/AlphaSteerModel/AlphaLlama.py:80-110` | 闭环改造钩子位置 |
