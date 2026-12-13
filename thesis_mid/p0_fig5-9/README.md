# P0 Fig. 5-9 per-scene CSVs

Copied as-is (no re-eval, no P1 K-sweep, no P2/P3). Asia/Shanghai 2026-12-14.

All five files **found**. Relative paths under this folder match `evals/...` as in `exp/ablation_same_iter_r34/`.

Each CSV: **11990 data rows** (11989 scene rows + 1 trailing `average_all_frames`) + header. Columns: unnamed index, **`token`**, `valid`, **9 EPDMS subscores**, `score`.

Nine subscores: `no_at_fault_collisions`, `drivable_area_compliance`, `driving_direction_compliance`, `traffic_light_compliance`, `ego_progress`, `time_to_collision_within_bound`, `lane_keeping`, `history_comfort`, `two_frame_extended_comfort`.

| Rel path | EPDMS (mean `score`×100; last row `average_all_frames`) | Rows | token | 9 subscores | bytes | md5 | Source |
|---|---|---|---|---|---|---|---|
| `evals/official_drivesuprim_r34/step13000.csv` | 80.69 | 11990 | yes | yes | 1020412 | `6a0f3f31565bd3d8266ed0c9cfa28c87` | `/home/ws/navsim_workspace/exp/ablation_same_iter_r34/evals/official_drivesuprim_r34/step13000.csv` |
| `evals/official_gtrs_r34/step13000.csv` | 80.88 | 11990 | yes | yes | 1026557 | `7823279d05b4bd47dad7eec6c827a5c9` | `/home/ws/navsim_workspace/exp/ablation_same_iter_r34/evals/official_gtrs_r34/step13000.csv` |
| `evals/opd/step13000.csv` | 82.28 | 11990 | yes | yes | 1009241 | `e6137598d4890ecdf3a81e32ad67dd7b` | `/home/ws/navsim_workspace/exp/ablation_same_iter_r34/evals/opd/step13000.csv` |
| `evals/opd_9cd57b3/step13000_gate0.csv` | 82.37 | 11990 | yes | yes | 1033985 | `4647a4d13fa69bcb3626a854883fc965` | `/home/ws/navsim_workspace/exp/ablation_same_iter_r34/evals/opd_9cd57b3/step13000_gate0.csv` |
| `evals/opd_9cd57b3/step13000_gate08.csv` | 82.57 | 11990 | yes | yes | 1035207 | `59673e1067580d91c4387cf2af1b6e50` | `/home/ws/navsim_workspace/exp/ablation_same_iter_r34/evals/opd_9cd57b3/step13000_gate08.csv` |

Missing: none.

ZIP (ws): `/home/ws/navsim_workspace/exp/result/p0_fig5-9_csvs.zip`  
Store: `/home/ws/.local/state/cursor/agent-stores/cursor_agent_stores/bc-bbbde7c0-b08d-4a20-8b27-764e058ac081/files/docs/p0_fig5-9_csvs.zip`  
Windows `C:\Users\Public\thesis_mid\p0_fig5-9_csvs.zip`: not copied (this host is Linux).

Raw five CSVs ≈ 5.0 MiB; zip is smaller than the ~30 MiB estimate because these per-scene files are ~1 MiB each.
