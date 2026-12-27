# PixelLift V9 · P7.4 阶段总结与干净归档

> 本阶段严格基于独立复核提交 `a255a6f` 调整研发方向：彻底恢复 P2 数据隔离、四路线独立训练评估、多维质量验收、预乘混色 bug 修复、推理侧未知系列模板复用与解耦式规则网格保留门控。  
> 所有 Colab 会话（`p7` T4、`p7vis` CPU、`p71eval` CPU、`p72` T4、`p73eval` CPU）均已执行完毕并及时释放。

---

## 一、最终干净路线选型与关键指标

| 导出路线 | 推荐权重 | 训练集 / 验证集 | Frozen V8.1 | P7.x 干净成果 | 状态 |
|---|---|---:|---:|---:|---|
| **`new-item`** | `weights/v9/new-item-p72-clean.pt` | `4,421` / `515` | `mae 8.8210` / `rgb 15.7000` | 神经 `mae 8.5556` / `rgb 15.1881`；完整管线（P7.2 Full）**`mae 8.4156`**（**−4.60%**） | **干净胜出** |
| **`new-block`** | `weights/v9/new-block-p7-clean.pt` | `4,170` / `519` | `mae 7.7914` / `tex_tile 7.7512` | **`mae 7.7749`** / **`tex_tile 7.5200`（−2.98%, `+16/-11`）** | **干净胜出** |
| **`gt5-item`** | `weights/v8.1/gt5-item.pt` | `434` / `94` | **`fam 10.5299`** | 微调 `10.5487`（未超越） | 保持 **Frozen V8.1** |
| **`gt5-block`** | `weights/v8.1/gt5-block.pt` | `161` / `23` | **`fam 10.2373`** | 微调 `10.5273`（未超越） | 保持 **Frozen V8.1** |

### 核心专项突破（零硬编码文件名、零 HR 目标泄漏）
1. **数据隔离修复**：`code/v9/p7_clean_data.py` 与 `p7_train_clean.py` 完全遵循 `p4_data.manifests()`（剔除了此前 `p62.clean_material_csv` 泄漏的 568 张图及 17 张非 `model` 旁路图）。
2. **未知系列模板复用（T4–T9）**：
   - `alpha_shapes`: `6`（V8.1 / P7）→ **`1`**（与 Faithful 一致）
   - `varying_outside_band`: `135`（V8.1）/ `106`（P7）→ **`6`**（**−95.6%**）
   - `heavy6` MAE: `11.2191`（P7）→ **`10.8022`**（P7.2 Full，T5/T8 直接超越 V8.1）
3. **预乘混色修复**：修复 `p63_polish.py` 重复乘 `alpha` 缺陷后，半透明 29 张 MAE 由旧版 `10.0144` 降至 **`9.8321`**（优于 V8.1 `9.9801` 与 NN `9.8840`）。
4. **解耦式规则网格投票门控（P7.4）**：`p71_grid_gate.py` 新增独立 `cluster_lr_for_grid_gate(corr_threshold=0.72)`，彻底解除与严格模板门控（`corr=0.85, fixed_frac=0.55, max_roles=24`）的耦合，同时保住 `15/15` 雷达网格清晰（`2.4394`）与 `without_radar (500)` 收紧（`8.5686`）。

---

## 二、本批归档清单（遵守无原图/无 PNG 规范）
- 代码：`code/v9/p7_train_clean.py`、`code/v9/p71_series_template.py`、`code/v9/p71_grid_gate.py`、`code/v9/test_p71.py`
- 报告：`reports/v9/p7/summary.json`、`reports/v9/p7/ablation_summary.json`、`reports/v9/p71/summary.json`、`reports/v9/p72/summary.json`、`reports/v9/p73/summary.json`
- 文档：`docs/PixelLift-V9-P7-Results.md`、`docs/PixelLift-V9-P7.2-Results.md`、`docs/PixelLift-V9-P7.4-Summary.md`
- 干净权重（已记录至 `weights/SHA256SUMS.txt`）：
  - `weights/v9/new-item-p7-clean.pt` — `c238211e91ca75db242723f8a5cf343de309c57dea05c6c9f9950125b5de2250`
  - `weights/v9/new-block-p7-clean.pt` — `18454de99fc55ab330e2448f133a345639a1eee233e2c3a63c55bb61dbb60aae`
  - `weights/v9/new-item-p72-clean.pt` — `2bff701440e4811c4d94241dfe91357d1994c3b2b58026b6fb7c35d25cbaffdd`
