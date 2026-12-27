# PixelLift V9 · P5 / P6 / P6.1 进展归档

- **P5 试训（4 路 11 组，Colab T4）**：完成基线校验；`new-item` `tune`（`step 128`）`family_mae 9.7519 → 9.5459`、`mae 8.8210 → 8.5008`（`+304/-207`）；`gt5-block` / `gt5-item` 小样本短步微调退步；发现 `tile` 验证集 4/5 为纯色混凝土。
- **P6 细腻度损失重配（Colab T4，全 6 组）**：提高 `detail`（`0.05 → 0.11`）、`edge`（`0.12 → 0.16`），降低 `anti_dot`（`0.12 → 0.05`，容差 `0.025`），扩展 31 张带纹理平铺方块验证集 `tex_tile`。
  - `new-item_strict`（`blend=0`）：`fam 9.7519 → 9.5045`，`mae 8.8210 → 8.4618`，`+301/-194`，额外颜色 `0.00`
  - `new-item_blend`（`blend=0.35`）：`edge 10.9162 → 10.3742`，`detail 24.0069 → 22.9420`，苹果/靴子/合金锭/花生酱罐明显更顺滑
  - `new-block_wrap`（`blend=0`）：`fam 7.6889 → 7.6328`，`tex_tile 7.7512 → 7.4305`
  - `new-block_wrap_blend`（`blend=0.25`）：`mae 7.7914 → 7.7534`，`edge 7.8491 → 7.5605`，`+331/-184`，A/B 两组同步超越冻结 V8.1
- **P6.1 同形状不同材料一致性（Colab T4）**：增加 `pair_consistency_loss`（权重 `0.10`），修复了 `alumite_battlesign_handle` 断柄并统一 6 把匠魂斧头排布；`T4–T9` 重型合金锭夹层撕裂减少，但等距铆钉内部纹理仍不足（根因：训练集仅 4 张 `ingot`）。
- **全量跨形态初配对表**：`reports/v9/material_series.csv`（2,160 条路径：`gt_iconset` 700 / `gt_custom` 594 / `named` 866）。待清洗去重、区分灰度/彩图、剔除 P0 隔离项后投入 P6.2 训练。

## 代码与报告索引

- `code/v9/p6.json`、`code/v9/p6_train.py`、`code/v9/p61_series.py`
- `reports/v9/p5/summary.json`、`reports/v9/p6/summary.json`、`reports/v9/p61/summary.json`
- `reports/v9/material_series.csv`
