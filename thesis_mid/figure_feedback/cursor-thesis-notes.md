# 毕业论文实验摘录（来自本机 Cursor 对话）

只收录对话里已经写出的数字、路径和命令。未在对话中出现的项标为「对话未给出」。不改论文、不改图。

主来源是一条长对话，标题「毕业设计」，id `c595e4c6-ded6-4def-bd3c-6bf7238eaf36`。

- 原文：`/home/ws/.cursor/projects/home-ws-navsim-workspace/agent-transcripts/c595e4c6-ded6-4def-bd3c-6bf7238eaf36/c595e4c6-ded6-4def-bd3c-6bf7238eaf36.jsonl`（文件时间 2026-11-29 07:31 CST；正文跨 2026-09 至 2026-11-22）
- 压缩稿：同目录 `compaction/segment_008.md`（文件时间 2026-11-21 21:32 CST），其中含当时从 Word 抽出的表 5-1 单元格

检索过、但没有第五章实验数字的位置：`~/.cursor/projects` 下其余 transcript（`empty-window` 里有同一条对话的副本）、`/home/ws/.config/Cursor/User/globalStorage/conversation-search.db` 的会话标题、`/home/ws/.config/Cursor/User/workspaceStorage`。未找到 `~/.cursor-server`。2026-11-25 三条只问「第三章代码在哪」的短对话（各 185 字节）没有实验数。当前「毕业论文」项目会话从 2026-11-29 才开始，不含更早的实验表。

口径警告：生成器 navtest 分在对话里有时写成 0–1（0.7657），有时写成百分数（76.57），是同一数。评价器 EPDMS 表直接是百分数（80.69）。下面按对话原样并列，并注明刻度。

---

## 1. 表 5-1（评价器主结果，navtest，百分数）

来源：`compaction/segment_008.md` 约第 1978–2059 行，从 `硕士论文1112 修订.docx` 抽出的表单元格。对话注明「本文方法（完整）」与前三行不是同一轮评测，差值含运行波动。分辨率：学生 512×2048，教师 1024×256。

| 方法 | 骨干 | EPDMS | NC | DAC | DDC | TLC | TTC | EP | LK | HC | EC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 学生自训基线（自复现） | ResNet34 | 80.69 | 97.51 | 95.35 | 99.13 | 99.66 | 96.42 | 84.91 | 94.54 | 98.34 | 74.14 |
| 学生 + 扰动增强 | ResNet34 | 80.88 | 97.63 | 96.56 | 99.16 | 99.62 | 96.68 | 82.95 | 93.96 | 98.26 | 71.21 |
| 学生 + 异构蒸馏 | ResNet34 | 82.28 | 97.55 | 95.78 | 98.99 | 99.64 | 96.76 | 87.91 | 94.74 | 98.31 | 78.00 |
| 本文方法（完整，蒸馏 + 安全门） | ResNet34 | 82.57 | 98.22 | 97.31 | 99.45 | 99.72 | 97.34 | 82.18 | 94.45 | 98.13 | 76.48 |
| 教师 ViT-Large | ViT-L | 87.1 | — | — | — | — | — | — | — | — | — |

对话中的解读（同段）：80.69 → 82.57 为 +1.88；与教师 87.1 差 4.53。安全侧相对基线：DAC +1.96、NC +0.71、DDC +0.32、TLC +0.06；舒适侧 TTC +0.92、EC +2.34，EP −2.73、LK −0.09、HC −0.21。文献同类 R34 自训基线 83.1，本文以自复现 80.69 为消融基准。

这三行学生数对得上 SSL 对齐表（见第 2 节），不是更早的 vocab-only / V2 分。

---

## 2. 同迭代 SSL 全表（表 5-1 的来源数）与安全门

来源：jsonl 助手回复（约第 333、628 行）。协议：SSL 对齐，`n_valid=11990`。更早的 vocab-only / V2（n=11992，OPD 13k **76.50**、gtrs 13k **76.61**、DriveSuprim 13k **80.69** 仍是 V2 里的 80.69）不要和本表混用。

SSL EPDMS（百分数）：

| 方法 | 5k | 9k | 13k |
|---|---:|---:|---:|
| OPD | 78.46 | 81.21 | 82.28 |
| official_gtrs_r34（扰动增强） | 73.84 | 78.99 | 80.88 |
| official_drivesuprim_r34（自训基线） | 71.24 | 78.58 | 80.69 |

OPD 13k SSL 子分：NC 97.55，DAC 95.78，DDC 98.99，TL 99.64，EP 87.91，TTC 96.76，LK 94.74，HC 98.31，EC 78.00，zero% 9.54。

gtrs 13k：NC 97.63，DAC 96.56，DDC 99.16，TL 99.62，EP 82.95，TTC 96.68，LK 93.96，HC 98.26，EC 71.21，zero% 8.67。

DriveSuprim 13k 子分在作图脚本里锁为 NC 97.51，DAC 95.35，EP 84.91，TTC 96.42，EC 74.14，zero% 9.89（jsonl 第 1657 行 `plot_exp_results_pub.py`）。

安全门（代码 `9cd57b3`，同一 SSL、n=11990；括号内是 gate 0 / gate 0.8）：

| step | EPDMS | zero% |
|---|---|---|
| 5000 | 78.38 / 78.46 | 8.62 / 8.22 |
| 9000 | 79.49 / 79.67 | 8.70 / 8.05 |
| 13000 | 82.37 / **82.57** | 7.61 / **7.16** |

13k、gate=0.8 的整行子分（即表 5-1「本文方法」）：NC 98.22，DAC 97.31，DDC 99.45，TLC 99.72，EP 82.18，TTC 97.34，LK 94.45，HC 98.13，TFC/EC 76.48。jsonl 第 628 行，约 2026-10 中旬前后的同对话（该行没有单独的用户时间戳）。

结果文件（对话点名）：`/home/ws/navsim_workspace/exp/ablation_same_iter_r34/scores.csv`，以及 `GTRS_official/docs/same_iter_ablation/ablation_same_iter_r34/scores.csv`。

---

## 3. 推断方式精度（生成器单独评测，不接词表/评价器）

来源：segment_008 收录的 Phase 0 结果说明（实验日本身写的是 2026-10-22 → 10-23），以及 jsonl 第 1657 行锁进作图脚本的百分数。协议：navtest、one-stage fallback、同一 metric cache。分数下面同时给 0–1 与百分数。

| tag | 推断 | score | 百分数 |
|---|---|---:|---:|
| p0_official_first | 官方 DDPM，`proposals[0]`，K=100，100 提案 | 0.7317 | 73.17 |
| p0_first 三 seed 均值 | FM 单样本，K=20，`num_proposals=1` | 0.7418 ± 0.0006 | 74.18 |
| p0_first_1/2/3 | seed 1001/1002/1003 | 0.7412 / 0.7424 / 0.7417 | 74.12 / 74.24 / 74.17 |
| p0_medoid | 100 条 medoid，seed 2000 | 0.7582 | 75.82 |
| p0_zero | 零噪声，1 提案，seed 3000 | 0.7657 | 76.57 |

子分（0–1，stage_one）：

| | official | first 均值 | medoid | zero |
|---|---:|---:|---:|---:|
| NC | 0.9712 | 0.9770 | 0.9792 | 0.9824 |
| DAC | 0.9283 | 0.9259 | 0.9389 | 0.9439 |
| DDC | 0.9859 | 0.9930 | 0.9947 | 0.9949 |
| TLC | 0.9970 | 0.9977 | 0.9981 | 0.9983 |
| EP | 0.8694 | 0.8635 | 0.8647 | 0.8552 |
| TTC | 0.9683 | 0.9721 | 0.9758 | 0.9796 |
| LK | 0.9506 | 0.9536 | 0.9598 | 0.9600 |
| HC | 0.9828 | 0.9829 | 0.9835 | 0.9836 |
| EC | 0.8309 | 0.8563 | 0.8848 | 0.8856 |

对话还提到两个历史对照，不要和上表的 first 混成同一次：官方复现 **0.7305 / 73.05**；旧 FM first **0.7380 / 73.80**（ep18、K=20、first）。作图脚本里的逐 epoch first 曲线（百分数）：ep11 70.51，12 70.81，13 72.51，14 71.88，15 72.66，16 71.56，17 72.44，18 73.80，19 72.13。

中心一致性（zero-noise，K=20，`num_proposals=1`，seed=3000，`fm_self_conditioning=true`）：

| 臂 | epoch | score | 百分数 | ckpt |
|---|---|---:|---:|---|
| p1_base | 5（epoch=04-step=21520） | 0.6399 | 63.99 | `exp/ch3_df/p1_base/epoch=04-step=21520.ckpt` |
| p1_center | 5 | 0.7125 | 71.25 | `exp/ch3_df/p1_center/epoch=04-step=21520.ckpt` |
| p2_center18 ep04 | 5 | 0.6958 | 69.58 | `exp/ch3_df/p2_center18/epoch=04-step=21520.ckpt` |
| p2_center18 ep17 | 18 | 0.6621 | 66.21 | `exp/ch3_df/p2_center18/epoch=17-step=77472.ckpt` |

P1 子分（0–1）：base NC/DAC/EP/TTC/comfort 0.9506 / 0.8618 / 0.8847 / 0.9448 / 0.6247；center 0.9725 / 0.9045 / 0.8761 / 0.9618 / 0.8765。P2 ep17 的 two_frame comfort 掉到 0.1621，对话写明长训失败，comfort 是主因。

Phase1-v2（修了步数网格之后，`exp/ch3_df_v2/summary_phase1_v2.csv`，百分数）：

| | K=20 base | K=20 center | K=4 base | K=4 center |
|---|---:|---:|---:|---:|
| ep02 | 65.02 | 70.53 | 56.73 | 66.45 |
| ep03 | 60.50 | 67.25 | 60.54 | 68.39 |
| ep04 | 56.15 | **73.52** | 64.24 | 72.66 |

对应原始分：center ep04 K=20 = 0.7352409773998472，ckpt `exp/ch3_df_v2/p1_center/epoch=04-step=21520.ckpt`。center ep02 K=20 = 0.7052865210215631，ckpt `.../epoch=02-step=12912.ckpt`。

官方 DDPM 同预算 5 epoch（`p1_official`，11989 场景，0 fail，DDPM 100 步，zero 评测目录名带 `zero-ddpm100`）。对话时间 2026-11-22 约 01:12 CST，jsonl 第 1912–1913 行：

| epoch | score | 百分数 | ckpt |
|---|---:|---:|---|
| ep02 | 0.6758829187980021 | 67.59 | `exp/ch3_df_v2/p1_official/epoch=02-step=12912.ckpt` |
| ep03 | 0.670693506297647 | 67.07 | `.../epoch=03-step=17216.ckpt` |
| ep04 | 0.6821541785045402 | **68.22** | `.../epoch=04-step=21520.ckpt` |

汇总：`exp/ch3_df_v2/summary_p1_official.csv`，并复制到 `GTRS_official/thesis_assets/ch5_locked/`。对话称由此新增表 5-5。同预算对照：DDPM ep04 68.22，FM-base 63.99，FM+center 71.25（+3.03），Phase1-v2 center 73.52。

---

## 4. DDPM / FM 的 K 与精度–时延

对话里**计划**的扫描（论文待填稿）：FM 的 K ∈ {1,2,3,5,8,10,20}；DDPM 的 K ∈ {10,20,50,100}。FM 的每个 K 必须在训练推理网格里，否则算分布外。

对话里**实际有总分**的只有：

- 主对照：FM K=20（zero 76.57 / medoid 75.82 / first 74.18）对 DDPM K=100（73.17）
- Phase1-v2：同一批 ckpt 的 K=4 与 K=20（上表）
- 中心损失训练打在 K=4（`fm_center_steps=4`），早期评测用 K=20。对话把 P2 comfort 崩溃的一个未验证解释写成「训 K=4、评 K=20」；后来代码加了 `fm_center_k_set`。验证命令写过：`K_LIST="4" ARMS="p2_center18" EPOCHS_LIST="17" bash eval_ckpts.sh`

时延**不是实测墙钟**。jsonl 第 1428 行 `plot_inference_viz.py` 的默认标定是 RTX 3090 上 **8 ms/步**（`fm_step_ms_est,8.0` 与 `ddpm_step_ms_est,8.0` 同一常数）。据此：

- FM K=20 ≈ 160 ms
- DDPM K=100 ≈ 800 ms

同文件注释里还有一条粗代理：「K=20 时约 3.5 h / 1.2 万场景 ≈ 1 s/场景」，和 160 ms 不是同一个数。填进论文的句子（jsonl 第 1805、1818 行）用的是 8 ms 标定。表 5-2 的 FLOPs / 延迟 / 显存在 2026-11-21 的填表里标成 `待测*`。参数量：教师 304.0 M（结构估计，ckpt 当时不在本地），学生 ResNet34 OPD ckpt 实测 75.9 M（一处写 75.87 M）。

所以精度–时延图若要严格，横轴只能标成「步数 × 8 ms 标定」，不能写成测得的端到端延迟。完整 K 网格的 navtest 分，对话没有给出。

---

## 5. 表征 / 全链路（对话标的是 5.3，不是 5.6）

搜过「5.6」「表征推理」。对话没有「5.6 表征推理」这一节的实验数。PCA 被标成第 5 章 **5.3**：commit `2471d54`（2026-10-11）「第 5 章 5.3 决策过程 PCA 可视化」，脚本 `GTRS_official/scripts/opd/analysis/decision_pca.py`，子命令 `vocab` / `generation` / `scoring` / `fullchain`。jsonl 第 1412 行（约 2026-11 中旬出图阶段）的对应：

| 小节 | 图 | 对话中的状态 |
|---|---|---|
| 5.3.2 词表 | `exp/ch5_figs/fig5_2_vocab_pca.png` + `fig5_2_vocab_varcurve.png` | 已出 |
| 5.3.3 生成侧 | `exp/ch5_figs/fig5_3_generation_pca.png` | 已出。FM / DDPM 叠在词表 PCA |
| 5.3.4 评价侧 | `exp/ch5_figs/fig5_4_scoring_pca.png` | 后来也落盘 |
| 5.3.5 全链路 | `exp/ch5_figs/fig5_5_fullchain_pca.png` 及 scene1–3 | 已叠 FM |

词表：`/home/ws/navsim_workspace/GTRS_official/traj_final/test_8192_kmeans.npy`（8192；same-iter 里 SHA1 前缀 `31a6a6278686`）。

全链路中间结果（jsonl 第 1379 行 `run_ch5_figs.sh`）：

- FM medoid 提案：`exp/ch3_df/p0_medoid/proposals.pkl` → `exp/ch5_figs/npy/fm_medoid_interp.npy`（最多 200 场景 × 20 条）
- DDPM first：`exp/ch3_df/p0_official_first/proposals.pkl` → `exp/ch5_figs/npy/ddpm_first_interp.npy`
- FM zero：`exp/ch3_df/p0_zero/proposals.pkl` → `exp/ch5_figs/npy/fm_zero_interp.npy`（最多 500 场景 × 1 条）
- 教师粗筛缓存：`/home/ws/navsim_workspace/dataset/traj_pdm_v2/opd/teacher/vit_l/8192_cache_ori`（按 `{token}.pkl`）
- 单场景全链路：`decision_pca.py fullchain --vocab <上词表> --cache <教师缓存> --scene <与 FM pickle 交集的 token> --fm <该场景 npy> --topk 256`
- 五步描述（论文待填稿，后来改成 BEV/PV）：词表候选云 → FM 提案 → 粗筛 Top-K → 精排 → argmax

过程备注（jsonl 第 1381、1400、1403 行）：第一次全链路对不上，因为教师缓存是 train、提案是 test；随后补了 navtest 教师粗筛（对话写 30 场景，目录名在 segment_008 的列举里出现过 `exp/ch5_teacher_navtest30`），再叠 FM。具体 scene token 对话没有留在最终摘要里。

方差：一处助手回复写「词表意图聚类 PC1 95.8%」（jsonl 第 1423 行）；填论文脚本写「前两主成分累计约 99.7%」（jsonl 第 1805 行）。两句都在同一对话，没有在摘录时再对 CSV。CSV 路径：`exp/ch5_figs/fig5_2_vocab_pca.csv`、`fig5_4_scoring.csv`。

后来插进 Word 的决策图改成 BEV|PV 好样本（图 5-9 词表 PCA，图 5-10/5-11 BEV|PV），判据是「导航指令一致、FM 贴可行驶正确路径且明显好于 DDPM」；人错、FM 对可以留，走错路的丢掉。图目录后来还有 `exp/ch5_figs/results_pub/`。

---

## 6. Checkpoint

| 用途 | 路径 |
|---|---|
| FM-DP ep18（Phase0 / 主推断） | `/home/ws/navsim_workspace/exp/train_dp_official_fm_joint/epoch=18-step=81776.ckpt` |
| 官方 DDPM 论文权重 | `/home/ws/navsim_workspace/GTRS_official/data/models/gtrs_dp_model.ckpt` |
| 官方 DDPM 5ep 终点 | `/home/ws/navsim_workspace/exp/ch3_df_v2/p1_official/epoch=04-step=21520.ckpt` |
| FM+center 5ep（P1） | `/home/ws/navsim_workspace/exp/ch3_df/p1_center/epoch=04-step=21520.ckpt` |
| Phase1-v2 center ep04 | `/home/ws/navsim_workspace/exp/ch3_df_v2/p1_center/epoch=04-step=21520.ckpt` |
| OPD 13k，安全门那轮（`9cd57b3`） | `/home/ws/navsim_workspace/exp/training/opd/gtrs_aug_opd_r34/rot_30-p_0.5/stage_layers_3-topks_256-9cd57b3/step-step=013000.ckpt` |
| OPD 13k，更早目录（评 9cd57b3 之前） | `.../stage_layers_3-topks_256/step-step=013000.ckpt` |
| 评分器引导那次（λ=0.1，不是 Phase0） | `/home/ws/navsim_workspace/exp/train_dp_ch3_scorer_guidance/epoch=22-step=116209.ckpt` |

Phase0 设置：`FM_SELF_CONDITIONING=false`（对齐 ep18）。P1/P2 两臂都是 `true`。`fm_center_weight` base=0、center=0.5；`fm_center_steps / p / warmup` = 4 / 1.0 / 2000。初始化官方 ckpt + `reinit_traj_head=true`。3×3090，bs=8。

---

## 7. Split、scorer、评测命令

Split：主结果是 **navtest**（navtrain / navtest 按 log 划分，场景不重叠）。生成器与 SSL 评价器对话写的是 one-stage fallback，同一 metric cache。`navtest_two_stage` 在更早排障里出现过，SSL 定稿表用的不是那一套。生成器场景数对话写 11989；SSL 评价器 `n_valid=11990`；更早 vocab-only 是 11992。聚合行名：`extended_pdm_score_stage_one`。fp32。安全组乘性（NC、DAC、DDC、TLC），舒适组加性权重 5、5、2、2、2（TTC、EP、LK、HC、EC）。

环境（same-iter 启动说明，jsonl 第 265 行）：

```bash
source /home/ws/anaconda3/etc/profile.d/conda.sh
conda activate conda_gtrs
export OPENSCENE_DATA_ROOT=/home/ws/navsim_workspace/dataset
export NAVSIM_EXP_ROOT=/home/ws/navsim_workspace/exp
export NAVSIM_TRAJPDM_ROOT=/home/ws/navsim_workspace/dataset/traj_pdm_v2
export NUPLAN_MAPS_ROOT=/home/ws/navsim_workspace/dataset/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
```

生成器评测入口：`GTRS_official/scripts/evaluation/eval_dp_fm_joint_navtest.sh`。Phase0 一键：`scripts/dp/runs/ch3_df_model/run_phase0.sh`。Phase2：`FM_SELF_CONDITIONING=true bash scripts/dp/runs/ch3_df_model/run_phase2.sh`。多 ckpt：`scripts/dp/runs/ch3_df_model/eval_ckpts.sh`（变量 `K_LIST`、`ARMS`、`EPOCHS_LIST`）。评测开关：`DP_EVAL_ZERO_NOISE=true`，`FM_NUM_INFERENCE_STEPS`，`FM_SELF_CONDITIONING`，`FM_CLIP_SAMPLE`。

一次实际 FM 评测命令（评分器引导 ep22，不是 Phase0 的 76.57）：

```bash
CKPT=/home/ws/navsim_workspace/exp/train_dp_ch3_scorer_guidance/epoch=22-step=116209.ckpt \
EXP_NAME=train_dp_ch3_scorer_guidance/navtest-epoch22-fm20 \
SUBSCORE_PATH=/home/ws/navsim_workspace/exp/train_dp_ch3_scorer_guidance/epoch=22-step=116209_navtest_fm.pkl \
GPU=0 BS=8 WORKERS=8 FM_NUM_INFERENCE_STEPS=20 \
FM_SELF_CONDITIONING=true FM_CLIP_SAMPLE=true \
bash scripts/evaluation/eval_dp_fm_joint_navtest.sh
```

该次 CSV：`exp/train_dp_ch3_scorer_guidance/navtest-epoch22-fm20/2026.10.17.23.27.26/2026.10.18.04.17.57.csv`。对话没有在摘到的回复里报出这次的总分。

评价器评测脚本目录：`exp/ablation_same_iter_r34/`（`eval_official_gtrs_r34.sh`、`eval_official_drivesuprim_r34.sh`、`score_official_gtrs_r34_skipinfer.sh`）。OPD 包装：`GTRS_official/scripts/opd/evaluation/eval_opd.sh`。安全门只改变 `safety_gate_ratio`（0 与 0.8），其余 ckpt、split、scorer、`INFER_MODEL`、`dual_stream_score` 保持不变。9cd57b3 评 13k 时对话写 `INFER_MODEL=student`（旧 ckpt 没有 `teacher.*`）。共享锁：R34，LR `4.219e-05`，BS=3，NPROC=3，ACCUM=4，有效 batch 36，fp32，`max_steps=13000`，refine 1 stage / layers=3 / topks=256，旋转 ±30、p=0.5，词表同上。

---

## 8. 已有结果目录（对话点名）

- `exp/ch3_df/summary_phase0.csv`、`summary_phase1.csv`、`summary_phase2.csv`
- `exp/ch3_df/p0_{first_1,first_2,first_3,medoid,zero,official_first}/` 及各自 `proposals.pkl`、CSV（路径见 Phase0 表，例如 zero 的 CSV：`exp/ch3_df/p0_zero/2026.10.23.09.05.14/2026.10.23.12.42.53.csv`）
- `exp/ch3_df/navtest-p1_base-zero/`、`navtest-p1_center-zero/`、`navtest-p2_ep04-zero/`
- `exp/ch3_df_v2/summary_phase1_v2.csv`、`summary_p1_official.csv`
- `exp/ch3_df_v2/navtest-p1_official-zero-ddpm100-epoch{02,03,04}/`
- `exp/ablation_same_iter_r34/scores.csv`
- `exp/ch5_figs/`（`fig5_0`…`fig5_5`、`fig5_k_pareto.png`、`fig5_infer_modes_*`、`fig5_bev_infer_*`、`results_pub/`）
- `exp/logs/ch3_df_phase0_20261022.log`、`ch3_df_phase1_e5_20261023_195410.log`、`ch3_df_phase2_center18_20261029_135213.log`
- 副本说明：`GTRS_official/scripts/dp/runs/ch3_df_model/summary_phase0.csv`（及 phase1/phase2）
- 锁定副本：`GTRS_official/thesis_assets/ch5_locked/`

端到端（FM 提案并上 8192 词表再交 OPD 学生筛选）在待填稿里写过，填表时对话说联合扫表当时还在跑或改写成锁档表述。摘到的回复里没有一条单独的端到端 EPDMS。
