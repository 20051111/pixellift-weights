# PixelLift V9 · P7.9 Split v2 与 P7.10 结构守卫/路由汇总

> 基于 `a0d8b90` 在本地 CPU 完成，**原始 `reports/v9/p2/` 清单完全保留**，**`ingot`（`l3=2082`/`10285`）保持保守隔离**，**零原图/零 PNG**。

## 一、P7.9 `split_v2` 独立清单（`reports/v9/p79/split_v2/`）

- 生成脚本：[`code/v9/p79_build_split_v2.py`](../code/v9/p79_build_split_v2.py)
- 汇总指标：[`reports/v9/p79/split_v2/summary.json`](../reports/v9/p79/split_v2/summary.json)

| 路由 | 旧 P2 训练 | 安全回收 | **`train_v2`** | 增幅 | 跨折泄漏 `{uf, l3, lr, hr, p2_lock}` |
|---|---:|---:|---:|---:|---|
| `new-item` | 4,438 | +582 | **5,020** | +13.1% | `0 / 0 / 0 / 0 / 0` |
| `gt5-item` | 434 | +901 | **1,335** | **+208% (3.08×)** | `0 / 0 / 0 / 0 / 0` |
| `new-block` | 4,170 | +646 | **4,816** | +15.5% | `0 / 0 / 0 / 0 / 0` |
| `gt5-block` | 161 | +154 | **315** | **+95.7% (1.96×)** | `0 / 0 / 0 / 0 / 0` |
| **合计** | **9,203** | **+2,283** | **11,486** | **+24.8%** | 全部为 **0** |

- `validation_v2.csv.gz`（1,152）与 `test_v2.csv.gz`（1,150）与旧 P2 **完全一致**，便于历史基线公平对照。
- 回收样本中 **`1,811` 条**已通过 `item/block-families.csv.gz` 哈希零重叠校验；其余 **`472` 条**显式标记 `requires_pixel_verify=1`，进入 GPU 训练前必须在归档/Colab 端完成像素级隔离复核。
- 五折分折采用 Union-Find 合并 `{p2_orig_lock, l3, lr, hr}`，修复了首轮检查发现的 `gt5-item` 跨 `rec_l3` 共享 `lr/hr` 哈希问题（5/2 → **0/0**）。
- `ingot` 所在的 `l3=2082`/`10285`（共 88 条）**0 条**进入 `train_v2`。

## 二、P7.10 四类结构守卫与边缘感知路由（本地单测通过）

- [`code/v9/p710_series_guard.py`](../code/v9/p710_series_guard.py)（单测 [`code/v9/test_p710_guard.py`](../code/v9/test_p710_guard.py) 通过）：
  - 纯 LR 特征（外轮廓/内腐蚀 IoU、Sobel 梯度幅值与**方向余弦**、高光/阴影分区 IoU、RGB 相同比例、内部差异连通域数量与最大块占比）。
  - 将配对分为 **A（完整换色）** / **B（共用主体 + 局部装饰）** / **C（仅外轮廓相同，如 `carton` vs `kitShovel`，禁止整模板换色）** / **D（独立生成）**。
- [`code/v9/p710_series_router.py`](../code/v9/p710_series_router.py)（单测 [`code/v9/test_p710_router.py`](../code/v9/test_p710_router.py) 通过）：
  - `fuse_palette_probs`：对 `(M, 9, 32, 32)` 调色板后验做置信加权融合，并在边缘近乎平票时抑制中心像素 `4` 回退。
  - `select_series_route`：仅依据纯 LR 结构分类与模型自置信/循环误差，在 `v81_single_index`、`p72_single_index`、`dual_prob_fusion_index`、`multi_lr_prob_template`、`silhouette_only_independent_interior`、`independent_fallback` 间路由。
  - `render_single_index_template`：封装 `K=1` 索引直通模板（用于 Colab 精确复现 `V8.1` 单图索引模板 `9.5384`）。

## 三、待在原始纹理包 / Colab GPU 上执行的下一步
1. 对 `requires_pixel_verify=1` 的 **472 条**候选执行像素级 SHA/掩码/相似度复核。
2. 在真实 515 张 `validation` 集上运行 `p710_series_guard` + `p710_series_router`（验证 `carton.png`/`kitShovel.png` 正确判为 C 类并恢复误差，复现 `V8.1` 单图索引直通模板 `9.5384`）。
3. 使用 `oof_5fold_lock_<route>.csv` / `oof_5fold_v2_<route>.csv` 重新生成无泄漏五折 OOF 标签并重训选择器。
4. 在 `split_v2` 上进行 `gt5-item`（`3.08×` 扩充）与 `new-item` 短周期消融，并输出 6 列真实贴图可视化对比。
