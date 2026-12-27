# PixelLift Model Weights (Private Archive)

> ⚠️ **私有仓库（Private）**：仅限已授权的私人、非商业学习与交流归档使用。不包含原始游戏贴图、素材包或训练数据集。

存档了 PixelLift（Minecraft 1.7.10 / GTNH + Modernity 29x 的 $16\times 16 \to 32\times 32$ 像素画超分辨率项目）从 V2 到 V8.1 的关键里程碑训练权重、配套推理/导出代码、评估指标与复盘文档。

## 目录结构

```text
pixellift-weights/
├── weights/
│   ├── v8.1/                  # 最新训练权重（双路洗数据 + 3×3 离散选色 + 修复负 Loss）
│   │   ├── gt5-block.pt       # 11.49 MB (run c54c2ca01d2188ba, transfer, step 512)
│   │   ├── gt5-item.pt        # 11.49 MB (run c54c2ca01d2188ba, transfer, step 512)
│   │   ├── new-block.pt       # 11.49 MB (run c54c2ca01d2188ba, transfer, step 1024)
│   │   └── new-item.pt        # 11.49 MB (run c54c2ca01d2188ba, transfer, step 1024)
│   ├── v6/
│   │   └── routes.pt          # 54.39 MB（V5 gt5-block + V6-A gt5-item + V6-C new-block/new-item；V7/V7.1 同源复用）
│   ├── v4/
│   │   ├── gtnh.pt            # 18.07 MB（首次引入轮廓/局部选色/同底板换色，V5 父模型）
│   │   └── java.pt            # 17.88 MB
│   ├── v3/
│   │   ├── gtnh.pt            #  8.94 MB（首个 GTNH 专项微调模型）
│   │   └── java.pt            # 27.23 MB
│   ├── v2/
│   │   ├── replica_best.pt    #  8.94 MB（原版 Java 基线集成成员）
│   │   └── w80_nearest_detail_best.pt  # 8.94 MB
│   └── SHA256SUMS.txt         # 全部权重文件 SHA-256 校验值
├── code/
│   ├── v8.1/                  # V8.1 训练、清洗、评估与导出源码
│   ├── v8.1-hybrid/           # V8.1 + V7.1 混搭导出脚本
│   └── v7/                    # V7 模型结构与导出源码
├── reports/
│   ├── v8.1/                  # V8.1 汇总指标、选模记录、评估 JSON（不含 PNG 贴图）
│   ├── v7/                    # V7 报告 JSON
│   ├── v6/                    # V6 报告 JSON 与来源清单
│   ├── v4/                    # V4 指标与划分元信息
│   ├── v3/                    # V3 指标与选模元信息
│   └── v2/                    # V2 指标与选模元信息
└── docs/
    ├── pixellift.md           # V5 → V8.1 实战经验总结
    ├── PixelLift-Training-Review.txt  # V1 → V5 复盘
    └── PixelLift-Handoff.md   # V5 项目交接文档
```

## 为什么选择这些权重（以及排除了什么）

### 已收录
- **`weights/v8.1/*.pt`**：最新、综合指标最好的权重（在 `1,374` 张测试集上加权 MAE 降至 **9.001**，额外颜色降至 **2.50**）。虽然自动验收门禁因 `animation_drift` / 单项波动未自动切换，但混搭方案中静态物品组已采用 V8.1。
- **`weights/v6/routes.pt`**：最关键的基线与混搭权重，内部按路线包含 `gt5-block=V5`、`gt5-item=V6-A`、`new-block=V6-C`、`new-item=V6-C`。**经 SHA-256 核对，V7 的 `routes.pt` 与 V6 完全字节一致**（`e568ec41...`），V7.1 也只是在此权重上叠加推理期后处理，因此只存一份避免冗余。
- **`weights/v4/`、`v3/`、`v2/`**：保留各代核心里程碑，便于历史回溯、对照实验与作为迁移训练父权重。

### 已排除（未上传）
- 原始输入贴图包：`PixelLift-GTNH-input.zip`（153.87 MB）
- V6 中间候选权重包：`V6-candidates-d17f7a96764b.zip`（203.21 MB，24 个未入选中间 checkpoint）
- V8.1 中重复打包的 `baseline.pt`（54.40 MB，仅 PyTorch 二次保存，基准对应 `weights/v6/routes.pt`）
- 早期未修复负 Loss 的 V8 报告/审计：`V8-report-1ee161c6c6259caf.zip`、`V8-data-audit-1ee161c6c6259caf.zip`
- 下载目录中的 `(1)` 重复副本与早期未成型的 V1 测试包（`paired_zip-*.zip`）

## 核心指标对比（V8.1 测试集 `n = 1,374`）

| 方案 | 加权 MAE ↓ | 边缘误差 ↓ | 2×2 落点误差 ↓ | 孤立点 ↓ | 疑似断线 ↓ | 额外颜色 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V6 (`routes.pt`) | 9.158 | 9.645 | 10.409 | 1.782 | 31.453 | 94.46 |
| V7.1（V6 + 后处理） | 9.566 | 9.851 | 10.638 | **0.980** | 34.297 | **2.24** |
| **V8.1（`v8.1/*.pt`）** | **9.001** | **9.357** | **10.018** | 1.060 | **29.115** | 2.50 |

> 详见 [`reports/v8.1/summary.json`](reports/v8.1/summary.json) 与 [`docs/pixellift.md`](docs/pixellift.md)。
