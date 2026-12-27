# PixelLift V9 · P7.9 数据集重新审计与五折 OOF 隔离复核

> 本轮全程在本地 CPU 上基于归档基线 `a0d8b90`（`reports/v9/p2/`、`reports/v9/material_series_clean.csv`、`code/v9/p2_match.py`、`code/v9/p2_dataset.py`）完成只读审计，**未修改原始 P2 清单**，**未解封旧测试集/验证集**，**无原图/无 PNG 写入**。

---

## 一、五折 OOF 数据隔离复核（确认泄漏并已修复清单）

按 `code/v9/p77_selector.py:family_kfold_indices`（默认种子 `41093`）对 `reports/v9/p2/train.csv.gz` 复核 `l3` 分折 vs `lock` 分折：

| 路由 | 训练样本 | `l3` 数 | `lock` 数 | 按 `l3` 分折跨折 `lock` 组 | 涉及图像数 | 按 `lock` 分折跨折 `{lock, l3, lr, hr}` | 新清单 |
|---|---:|---:|---:|---:|---:|---:|---|
| `new-item` | 4,438 | 2,241 | 1,869 | **150** | **2,045** | **0 / 0 / 0 / 0** | `reports/v9/p79/oof_5fold_lock_new-item.csv` |
| `gt5-item` | 434 | 203 | 152 | **26** | **167** | **0 / 0 / 0 / 0** | `reports/v9/p79/oof_5fold_lock_gt5-item.csv` |
| `new-block` | 4,170 | 2,939 | 2,500 | **127** | **1,159** | **0 / 0 / 0 / 0** | `reports/v9/p79/oof_5fold_lock_new-block.csv` |
| `gt5-block` | 161 | 112 | 89 | **14** | **66** | **0 / 0 / 0 / 0** | `reports/v9/p79/oof_5fold_lock_gt5-block.csv` |

- **结论**：旧 P7.7 选择器的五折 OOF 分折确实存在显著跨折 `lock` 泄漏（`new-item` 4,438 条中 150 组 / 2,045 张跨折；对应 4,421 加载子集即用户复核的 148 组 / 1,959 张）。
- **已核实主划分本身干净**：P2 的 `train` / `validation` / `test` 三集合之间在 `{lock, l3, lr, hr, path}` 上交集全部为 **0**。
- **下一步动作**：重新生成 OOF 标签并重训选择器时，一律改用上述 `oof_5fold_lock_<route>.csv` 清单。

---

## 二、P0 关联隔离过度扩张根因定位

逐行核查 `code/v9/p2_match.py` 与 `code/v9/p2_dataset.py`，定位到四个叠加的过度扩张源：

1. **单链 Union-Find（single-linkage）滚雪球**：`l1/l2/l3` 采用类似完全链的严格分组，但 `lock.merge(a, b)` 对所有 `edge`（包括 `l3` 近似边：`iou >= 0.86, l >= 0.77, h >= 0.70`）做了无条件单链合并，形成 `A ~ B ~ C ~ ...` 跨形状链条。
2. **角色过滤前合并**：`lock.merge` 发生在 `roles[i] == roles[j]` 过滤之前，导致 `*_OVERLAY.png` 等覆盖层把互不相干的材质iconset 桥接在一起。
3. **高相似 LR 边追加桥接**：`low >= 0.93 & u >= 0.96` 再次执行单链合并。
4. **整分量连坐封禁**：`p2_dataset.py:decisions()` 将包含任一 `p0_match==1`、`near_p0==1` 或 `reserved` 节点的**整个 `lock` 分量**全部标记为 `p0_holdout`。

### 量化结果（`p0_holdout = 4,305` 条）
- 直接命中 `p0_match == 1`：**`225`** 条
- 标记 `near_p0 == 1`：**`527`** 条
- 既非直接命中也非近似（**纯传递连坐**）：**`3,629`** 条（**`84.3%`**）
- 其中 72 个 `lock` 分量（`936` 张图）**完全不含**任何 `p0_match` 或 `near_p0`。
- 最大单一连通分量 **`lock=1292`** 吞没了 **`1,787` 张物品贴图（524 个不同 `l3` 家族）**：
  - 仅 **18** 张 `p0_match == 1`（`CobaltumIngot`、`MagnesiumIngot`、`itemIngotBronze/Silver/Tin`、`copper_ingot` 及 12 个 `ingot_OVERLAY`）
  - **176** 张 `near_p0 == 1`
  - **1,611** 张纯传递连坐
  - 其中 **`gregtech` 占 1,293 张（72.4%）**，并锁死了 `material_series_clean.csv` 里 **395 条干净材料记录**。

---

## 三、严格安全边界下的可回收池（`p79_p0_transitive_candidates.csv`）

在同时满足以下**全部硬条件**的前提下，从 `p0_holdout` 中筛出候选回收池（**暂未合入 P2**）：
1. `reason == "p0_holdout"`（通过 P2 全部质量筛查，无 `alpha/color/layout/multiple_targets/weak_signal` 标记）
2. 所在 `l3` 家族**不含任何** `p0_match == 1`
3. 所在 `l3` 家族**不含任何** `near_p0 == 1`
4. 所在 `l3` 家族与旧 P2 `validation` / `test` 交集为 **0**

| 路由 | 旧 P2 训练集 | 安全候选回收 | 投影增量 |
|---|---:|---:|---:|
| `gt5-item` | 434 | **+901** | **+208% (3.08×)** |
| `gt5-block` | 161 | **+154** | **+95.7% (1.96×)** |
| `new-block` | 4,170 | **+646** | +15.5% |
| `new-item` | 4,438 | **+582** | +13.1% |
| **合计** | **9,203** | **+2,283** | **+24.8%** |

### 对跨形态材料配对（`material_series_clean.csv`）的影响

| 统计项 | 当前 P2 训练集 | 安全候选回收 | 投影合计 | 变化 |
|---|---:|---:|---:|---:|
| 干净记录数 | 159 | +463 | **622** | **3.9×** |
| 不同材料数 | 126 | +206 | **324** | **2.6×** |
| `≥2` 形态材料 | 9 | +28 | **37** | **4.1×** |
| `≥3` 形态材料 | 2 | +25 | **27** | **13.5×** |
| `≥4` 形态材料 | 1 | +24 | **24** | **24.0×** |
| `stick` / `dust` / `nugget` / `plate` / `screw` | 9 / 1 / 9 / 8 / 1 | +24 / +8 / +9 / +6 / +11 | **33 / 9 / 18 / 14 / 12** | 显著扩充 |
| `ingot` | 2 | +1 | 3 | 多数锭位于含 P0 命中的 `l3=2082/10285`，保守保留隔离 |

### GregTech `materialicons` 灰度模板审计
- P1/P2 全量 **`5,782`** 条中，仅 **`55`** 条进入当前训练集（`0.95%`）
- `p0_holdout`：**`1,940`** 条（其中 **`1,291`** 条被 `lock=1292` 连坐；**`870`** 条属于上述安全候选回收池，可令训练侧灰度模板扩充 **`16.8×`**）
- `excluded (lr_only)`：**`2,400`** 条；`excluded (hr_only)`：**`850`** 条（需在拿到原始 GTNH / Faithful GTNH 资源后核查命名/大小写/目录差异与运行时染色未覆盖部分）

---

## 四、产出文件清单
- 审计与分折脚本：[`code/v9/p79_audit_and_oof.py`](../code/v9/p79_audit_and_oof.py)
- 汇总报告：[`reports/v9/p79/p79_audit_report.json`](../reports/v9/p79/p79_audit_report.json)
- 安全回收候选清单：[`reports/v9/p79/p79_p0_transitive_candidates.csv`](../reports/v9/p79/p79_p0_transitive_candidates.csv)
- 零泄漏五折清单：`reports/v9/p79/oof_5fold_lock_{new-item,gt5-item,new-block,gt5-block}.csv`

---

## 五、下一步需确认的关键决策
1. **是否批准建立 `P7.9 split v2`**：保留旧 P2 清单作为历史对照，将 `p0_match`/`near_p0` 及其 `l3` 家族、以及旧 `validation`/`test` 继续严格冻结；对上述 **`2,283` 条**候选样本在像素级重新校验（LR/HR 摘要、掩码 IoU、感知相似度 vs P0 及旧 val/test）通过后，构建独立的 `v2` 训练/验证/测试清单并在新划分上重评基线。
2. **关于 `ingot` 样本**：多数干净锭仍处于含 direct P0 的 `l3=2082`/`10285` 中；是否维持保守隔离（优先从 `gt5-item` + 非锭形态扩充），还是在 `P7.9` 第二轮单独审查 `l3=2082` 内部与 P0 无直接/近似关系的子簇？
3. **GitHub 推送**：本轮读取期间 GitHub 插件 OAuth refresh token 已过期，如需将 P7.9 产物提交至 `20051111/pixellift-weights`，请在插件管理器重新授权 GitHub 后告知我。
