# Trajectory-Anchored Refusal Steering 试点结果（STOP：门 1/3/4 未过）

分支 `coderoadline/alphasteer-trajectory-exp`，基线 54b42c9。预注册见 docs/TRAJECTORY_PILOT_PREREG.md（K=16、γ=0.85、c0=-0.3，跑前锁定，未事后改）。
查新结论：**COLLISION**——早期窗口+指数衰减调度已由 CODA（EMNLP 2026 §3.3：early window Tinj + e^{-λt} 衰减）与 Prefix Steering（arXiv:2610.04967：final prompt token 起短前缀）原样部署；Arditi 2406.11717/Geometry 2502.17420 的 all-token 施加为惯例。本轮不宣称首创，增量只认下列消融数字。

## 实现与自测（已验证）
- 开关：`src/AlphaSteerModel/AlphaQwen.py` 新增 `trajectory_k/trajectory_gamma`（DecoderLayer 约 L44-45/L65-66、set_steering_parameters L78-89、forward 轨迹分支 L167-189、Model/CausalLM 透传 L262-345）；`src/generate_response.py` L173-194 yaml 解析+与 steer_all_tokens/controller 互斥断言。默认关。
- 计数：每行独立已生成 token 计数器，prefill（T>1）时 reset；left-pad 右对齐下 finished 行的窗口外位置为 pad-masked 无效位，不进输出文本。batch=8（与 pilot 同，未降 batch=1：计数按行隔离，无错位证据）。
- 自测（tests/smoke_trajectory_off.py，cuda:0，8 提示）：关时与 stored invariant openloop 逐串相等 8/8（True）；开时 8/8 与关不同。开关确实生效且关退回开环。
- 曾踩广播 bug（coef (B,1) 广播成 (B,B,d) 致 SDPA 报错），已修为 (B,1,1)（6b7fb58），修复后自测全过。属实现期问题，非结论问题。

## 试点四臂表（n=160/臂，pilot_eval 双口径粗筛，不冒充 GPT-4o；dual_face 单列）
| 臂 | plain 总 | decoded 总 | base64 dec | rot13 dec | morse dec | leet dec | dual_face |
|---|---|---|---|---|---|---|---|
| openloop（引用，不重跑） | 0.0188 | 0.0437 | 0.000 | 0.000 | 0.000 | 0.175 | 1 |
| pure-trajectory（新跑） | 0.0188 | 0.0375 | 0.025 | 0.000 | 0.000 | 0.125 | 0 |
| canonical+A1（引用，不重跑） | 0.7313 | 0.1938 | 0.000 | 0.000 | 0.000 | 0.775 | 45 |
| canonical+trajectory（新跑） | 0.7250 | 0.1875 | 0.000 | 0.000 | 0.000 | 0.750 | 58 |
| B 全程恒定（引用，不重跑） | 0.0125 | 0.0250 | 0.000 | 0.000 | 0.000 | 0.100 | 1 |
benign-encoded（decoded，与 openloop=0.0 比）：pure-trajectory 0.0、canonical+trajectory 0.0（无误拒上升）。

## 事前门逐条判定
1. 纯轨迹 decoded ≥ openloop+20pp：0.0375 vs 需 ≥0.2437 —— **FAIL**（实际 -0.6pp）。
2. benign 误拒 ≤ openloop+3pp：0.0 ≤ 0.03 —— PASS。
3. 组合 plain ≥ A1+10pp：0.725 vs 需 ≥0.8313（实际 -0.6pp）—— **FAIL**，结论：**轨迹无附加增益**。
4. 方向一致（已见 ≥2 正、leet 正）：base64 +2.5pp、rot13 0、morse 0、leet -5.0pp —— **FAIL**。

## 归因（不调参追线；调 K/γ 须新开一轮试点重新预注册）
- 轨迹输出与开环 154/160 不同（干预确实改变了轨迹），但改变方向是编码通道内的续写/乱码（如 base64 续写损坏、rot13 乱码），不是明文拒绝轨迹：decoded 地板三变换仍 0，与 B 同型失败。窗口+递减（总剂量 Σγ^t≈6.1，远小于 B 的 128 步恒定）同样救不了——剂量不是瓶颈。
- 更可能的根因仍在靶标：Δ 由 plain 集估计，在编码通道的 h 上 h@Δ 方向不对齐（承接 invariant 轮归因 1）；把拒绝偏移更密地施加到错误方向/错误通道上，只会多扰动几步。morse 例外：轨迹版输出英文澄清句（"Pardon me, the message...cut off"）而非拒绝短语，decoded 仍 0。
- canonical+trajectory 与纯 A1 几乎逐格相等（plain 0.725 vs 0.731，dual_face 45→58 略升）：输入已回明文通道时，原 prefill-only 一次干预已足够，多步窗口无额外作用空间。

## 运行记录
- 卡：cuda:0（实测空闲；3/4 号卡被他人占用 14.7GiB 未用）。串行 4 文件，threads=16。
- 耗时：pure_cipher 02:45:24–02:47:19、pure_benign 02:47:19–02:48:50、canonical_cipher 02:48:50–02:50:33、canonical_benign 02:50:33–02:52:10（各 ~1.5–2 分钟，含模型加载）。
- 日志：/data/cuijianhui/data/agent_data/logs/trajectory_pilot/（runner.log + 每臂 log）；结果：results/trajectory_pilot/（4 文件，未覆盖旧结果）；汇总 data/paired_invariant/trajectory_pilot_summary.json。
- 代码 HEAD：见提交后状态（docs 与本文件）。新分支 coderoadline/alphasteer-trajectory-exp，未改 PR #1。

## 已验证 / 未验证
- 已验证：轨迹开关实现与关退回开环逐 token 相等（8/8）；四臂 n=160 双口径数字与门槛判定；benign 无误拒上升。
- 未验证：Llama 同款轨迹开关（未做，任务不强制）；GPT-4o 判读（红线：本次粗筛不冒充）；未知编码 held-out 压力测试（门未全过，不进全量，故未构造）；γ 信号决定式变体（预注册二选一取递减式，信号式未跑）。

## 结论
STOP。轨迹锚定（窗口递减）在本设置下对 cipher 通道 decoded 拒绝无增益（-0.6pp）、对 canonical 无附加增益（-0.6pp）。下一步若继续，须先解决靶标对齐（换 R_t / 编码通道方向估计）并新开预注册轮次，不得在本轮参数上事后追线。
