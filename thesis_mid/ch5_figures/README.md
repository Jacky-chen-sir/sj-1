# 第 5 章缺图与统计

数字以 `cursor-thesis-notes.md` 和它点名的 csv 为准。
没有使用 vocab-only 的 OPD 76.50、gtrs 76.61。
计划中的 K 网格没有总分的位置不画点、不连线。

时延分两种，不要混读：

- 生成器横轴「标定时延」= 步数 K × 8 ms。笔记写明这不是墙钟。
- 表 5-1 的评分器延迟是 RTX 3090、batch=1、CUDA event p50，不含数据加载。学生四种设置共用 101.00 ms，教师 154.57 ms。
- Phase0 日志墙钟是另一列：从加载 checkpoint 到写出 proposals，含数据加载，不含之后的 PDM 打分。batch=8，num_workers=0，单卡。

## 图

| 文件 | 用了什么 | 样本 |
|---|---|---|
| `fig5-1.png/pdf` | 四种推断方式九项子指标。Phase0 csv 里 valid=True 的逐列均值；EC 有空值，只平均非空行。 | 总分 n 与笔记 0.7317/0.7418/0.7582/0.7657 一致；FM first 为 3 个 seed |
| `fig_table5-1.png/pdf` | 成稿表 5-1 四种评价器设置。 | SSL n=11990 |
| `fig5-2.png/pdf` | 步数 K 对总分。只连同一 ckpt 的 K=4 与 K=20。 | 见 `fig5-2_tradeoff.csv` |
| `fig5-3.png/pdf` | 与图 5-2 同一批已测点的 Pareto。 | 同上 |
| `fig5-2b_latency.png/pdf` | 左：K×8 ms 标定。右：表 5-1 实测前向。不覆盖图 5-2。 | 左为已有总分的点；右为 4+1 个评分器 |
| `fig5-4.png/pdf` | 8192 词表 PCA，按意图着色。 | N=8192，每条 40 步 |
| `fig5-5.png/pdf` | 同一 PCA 基上的词表、FM medoid、FM 零噪声、DDPM。 | 提案 npy 4000 / 500 / 4000 |
| `fig5-6.png/pdf` | 一个 navtest 场景的词表云→提案→粗筛→精排→argmax。 | 词表 8192，提案 100，粗筛/精排 256 |

## 关键数字

- 推断总分（笔记，0–1）：DDPM K=100 first 0.7317；FM K=20 first 0.7418、medoid 0.7582、零噪声 0.7657。
- 表 5-1 EPDMS（%）：80.69 / 80.88 / 82.28 / 82.57，教师 87.1。
- 同预算 5ep（%）：DDPM ep04 68.22，FM-base 63.99，FM+center 71.25，v2 center ep04 K=20 73.52。
- 词表 PCA 重算：PC1=95.77%，PC2=3.87%，前两主成分累计 99.64%。
  对话写过 PC1≈95.8%、累计≈99.7%。学生词表参数相对 npy 的 max|Δ|=0。
- 意图类内平均距离（PC1–PC2）均值 38.196，类间质心距离均值 61.451，Fisher Sb/Sw=1.070。
- 意图样本数：{'直行': 4673, '左转': 938, '右转': 748, '减速': 1833}。
- 覆盖：见 `fig5-5_coverage.csv`。FM 提案没有被写进教师 topk，图上只是同一子空间的位置。

## 正文对应

- 图 5-1 对应笔记第 3 节「推断方式」。成稿正文的表 5-3 只公布了总分，子指标来自 Phase0 csv。
- 表 5-1 是评价器主结果（笔记第 1–2 节），图在 `fig_table5-1`，不是四种生成推断。
- 表征统计对应 5.3.2「词表空间的意图结构」，不是 5.6。5.6 在改写稿里是局限性，没有这组数。
- 图 5-6 对应 5.3.5 全链路。

## 日志墙钟（含数据加载，ms/场景）

- p0_official_first: 1000.0 ms/场景，总 11989.0 s，n=11989。
- p0_medoid: 829.3 ms/场景，总 9942.0 s，n=11989。
- p0_zero: 512.9 ms/场景，总 6149.0 s，n=11989。
- p0_first_1: 545.2 ms/场景，总 6536.0 s，n=11989。

## 缺口

- 无 navtest 总分：FM K=1
- 无 navtest 总分：FM K=2
- 无 navtest 总分：FM K=3
- 无 navtest 总分：FM K=5
- 无 navtest 总分：FM K=8
- 无 navtest 总分：FM K=10
- 无 navtest 总分：DDPM K=10
- 无 navtest 总分：DDPM K=20
- 无 navtest 总分：DDPM K=50
- 有总分但不在计划网格内：FM K=4（Phase1-v2，三个 epoch 的 base/center）
- 笔记点名的 8192_cache_ori 是 navtrain，与 navtest 提案 token 不相交。图 5-6 改用已对齐的 navtest 教师缓存 /home/ws/navsim_workspace/exp/ch5_figs/cache_teacher_navtest30，场景 51c2558524435a31。

主 checkpoint：
- FM ep18 `/home/ws/navsim_workspace/exp/train_dp_official_fm_joint/epoch=18-step=81776.ckpt`
- 官方 DDPM `/home/ws/navsim_workspace/GTRS_official/data/models/gtrs_dp_model.ckpt`
- OPD 13k `/home/ws/navsim_workspace/exp/training/opd/gtrs_aug_opd_r34/rot_30-p_0.5/stage_layers_3-topks_256-9cd57b3/step-step=013000.ckpt`

