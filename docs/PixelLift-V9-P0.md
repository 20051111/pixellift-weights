# P0 历史基准核查（成品基准已冻结）

## P0 验收结论

历史成品作为 V9 对照，输入、输出和 96 个回归案例已锁定。完成的是成品核查与盲测准备。未重跑旧模型，也未进行 V9 盲评或游戏实测。

- **全包**　75,402 个条目全部对应。67,324 条 PNG 扩展名路径中，39,636 条来自 Modernity，27,688 条由 GTNH 补缺。其余 8,078 个条目与对应源文件逐字节一致。
- **尺寸与保护**　65,238 张尺寸为输入的两倍。2,085 张按保护策略原样保留。另有一张 blockPixieDust.png 实为 JPEG，导出器原样保留，未入选。2,808 张 UI、符号及辅助图与最近邻逐像素一致。
- **路径冲突**　[24,241 个同名输入](../reports/v9/p0/overlap.json)中，仅 2,103 个解码 RGBA 与附属元数据都一致。其余 22,138 个存在尺寸、像素或元数据差异。仅按路径从 GTNH 取图会把部分版本差异算作模型误差。
- **固定样本**　[96 个案例](../reports/v9/p0/cases.csv)，每种来源 48 个。六个主类各 12 个，另取金属锭、叠加层、UI 与符号、动画各 6 个。[分组统计](../reports/v9/p0/cases.json)显示，82 个输出与最近邻有像素差异。6 个 UI 与符号均与最近邻一致。
- **同形换色**　P0-073/074 为 GalaxySpace 钴、镁锭，P0-076 至 078 为 IC2 青铜、锡、银锭。每组的输入像素颜色分区与透明度相同，成品分别出现 2 和 3 种分区或透明度组合。后续可直接比较共享模板能否提高同系列一致性。分区不同本身不代表视觉退步。

### 跨形态配色初查

[输入侧统计](../reports/v9/p0/material-probe.json)按目录聚合同一图标集中的锭、板、杆（stick）、粉，限于 16×16 静态模型输入，无叠加层。GregTech 有 54 个四形态齐全的图标目录，其中 45 个四种底图都为纯灰度。SHINY 四者共用全部 6 个可见灰阶。目录可能是多个材质共用的图标样式，不能把 54 个目录当成 54 种独立金属。灰度图只说明存储的色阶，不能据此断言运行时的最终颜色。

另抽查 IC2 的青铜、铜、锡三组锭、板、粉。按透明度大于零的像素统计 RGB 集合，三种形态分别共享 4、2、2 个精确色值。可试验共享材质主色、按形态独立映射明暗和高光。灰度类另核对材质注册色、叠加层和游戏渲染。该观察只用于提出假设，未训练配色模型。已冻结的案例及其关联家族不用于拟合，后续另留独立材料验证泛化。

### 输入与成品的对应关系

三个包均校验 SHA-256 与 ZIP 条目 CRC。完整摘要见 [全包核查结果](../reports/v9/p0/baseline.json)。

| 用途 | 版本及下载 |
|---|---|
| 历史输出 | [私有成品 c54c2ca0](https://github.com/20051111/pixellift-weights/releases/tag/hybrid-v8.1-v7.1-c54c2ca0) |
| 优先输入 | [Modernity 29x 官方历史发布](https://github.com/ModernityGTNH/Modernity-GTNH/releases/tag/weekly-29x-2026-12-25) 中的 Modernity-29x-2d265ed.zip，与交接记录文件名、摘要前缀和条目数相符 |
| 补缺输入 | [GTNH 输入归档 v1](https://github.com/20051111/pixellift-weights/releases/tag/gtnh-input-v1) |

按 [历史导出逻辑](../code/v8.1-hybrid/export8.py) 重建路径表。主包优先，补缺只接受 GTNH 的 assets 下 PNG 及其关联元数据。区分大小写，保留原路径，不做单复数归一。原始导出覆盖报告未随成品提供，因此来源和分流按导出规则重建。已经核对包内路径集合、PNG 顺序、非 PNG 字节、保护项、放大尺寸和最近邻规则。无法从成品倒推出逐图最终候选模型或原始运行环境。

重名路径不可直接用 GTNH 同名文件冒充历史输入。比较新旧版本时，按 cases.csv 的 source 取原图，并验证 input_sha256 和 side_sha256。若改用新版素材，必须先核对输入和元数据，源图已变的案例另列为视觉参考。历史成品只作对照，不能当作人工高清真值或 V9 训练目标。

### 固定样本使用规则

1. [样本表](../reports/v9/p0/cases.csv) 锁定输入文件、元数据及旧输出的 SHA-256。input_rgba 是解码后 RGBA 字节摘要。route 与 inferred 为路径分组及预计分流，不代表模型逐图日志。changed 和 alpha_delta 分别统计相对最近邻的 RGBA 变化像素数和透明度变化像素数。变化多寡不表示画质高低。
2. 样本仅依据输入筛选。先用目录与名称识别类别，以固定前缀和路径的 SHA-256 排序，优先覆盖不同模组，按来源分层。主类尽量各取 6 张 GTNH 和 6 张 Modernity，补缺候选不足时以主包凑足。金属锭刻意保留换色变体。所有分组的解码输入互不重复。
3. family 对 16×16 静态模型输入按颜色首次出现顺序编号，并保留透明度。它能识别部分换色底板，不能证明所有结构相似图都已隔离。P2 在切分前排除固定样本和同族变体，另做近似结构复核。缺少历史训练成员证据时，不标为历史模型未见样本。
4. 只在验证集调参。P8 隐去候选名称、打乱左右顺序、分别记录胜平负。检查方块 3×3 平铺、边框断线、同族金属高光、透明层、动画帧序和 UI 硬边。另做游戏内检查。仅对有可靠人工参考图的独立配对集报告目标误差。
5. 任何输入包、抽样规则或样本变更须另建版本，保留本次清单。全量索引由脚本本地生成，仓库记录其摘要与固定样本，未提交素材本体。

### 从归档复核本次冻结

在 Linux 仓库根目录运行，三个原名 ZIP 置于同一目录。此次使用 Python 3.12、Pillow 13.0、NumPy 2.3.5、PyTorch 2.16.0 CPU。导入历史代码需要 PyTorch，核查无需 GPU 或模型权重。

```bash
python code/v9/freeze_p0.py /path/to/archives /tmp/p0-check
python code/v9/check_overlap.py /path/to/archives /tmp/p0-check
python code/v9/material_probe.py /path/to/archives /tmp/p0-check
python code/v9/select_p0.py /tmp/p0-check /path/to/archives
for name in baseline.json cases.csv cases.json overlap.json material-probe.json; do
    cmp "reports/v9/p0/$name" "/tmp/p0-check/$name" || exit 1
done
```

## 历史核查记录

归档快照 [870a1c3](https://github.com/20051111/pixellift-weights/tree/870a1c384e62e0633f9fc4c5f646cb5f06e38066)。已核对 [仓库说明](../README.md)、[权重清单](../weights/SHA256SUMS.txt) 与 [评估汇总](../reports/v8.1/summary.json)。本次核对结果见下文。未运行混搭推理。

## 两种结果分开记录

历史实验 c54c2ca01d2188ba 清洗前 6,849 对，剔除 551 对，剩余 6,298 对。历史测试集 1,374 张。下表仅供回溯。

| 报告项 | 加权 MAE | 额外颜色 |
|---|---:|---:|
| V6 | 9.158 | 94.456 |
| V71 | 9.566 | 2.239 |
| V8-trial | 9.001 | 2.497 |
| Selected | 9.158 | 94.456 |

自动选择 Selected 四组均为 V6。V9 对照采用历史混搭成品，已单独冻结固定样本。V8-trial 的成绩不能代替混搭实测。

| 内容 | 历史处理方式 |
|---|---|
| 静态物品 | V8.1 的 gt5-item 与 new-item |
| 静态方块 | V7.1，按规则选用 V6 基线、V7 方块候选及局部调色板后处理 |
| 动画与原版 | V6 routes |
| UI 与符号 | 最近邻 2× |

V8.1 两个方块权重保留作对照。以下为归档声明的 SHA-256，复现前需核验文件本体。

```text
e568ec41b8d95a199702081681c25bd8b59ed5ec4de84058649ba57b5f698d1d     54.39 MB  weights/v6/routes.pt
01287548e83c5a7957313427d6b0363a2400285ee2d4ee89d636ae4c1fd3a33e     11.49 MB  weights/v8.1/gt5-block.pt
b1f4400d2a51a0a42e6cfec2f1a47c267de7011fda9fb3292538abca067fb6c5     11.49 MB  weights/v8.1/gt5-item.pt
e753c043c2ccdd0d361c96caea9300df2a0947eae3fa28611ecd6522f2cb5fff     11.49 MB  weights/v8.1/new-block.pt
e6f78ac26a7dfc33c7c7dd209b2750ab04c83ac72f19cd502e270ee5d9691b78     11.49 MB  weights/v8.1/new-item.pt
```

## 固定盲测准备

| 分组 | 观察重点 |
|---|---|
| 工业机器外壳 | 边角与高光 |
| 面板边框 | 线宽与闭合 |
| 管道线缆 | 连通与接口对齐 |
| 砖块方格 | 3×3 平铺接缝 |
| 矿石金属 | 矿物边界、同模板换色一致性 |
| 植物与自然纹理 | 轮廓、透明边缘与纹理 |

另测 UI、动画和叠加层。逐样本记录来源版本、路径、输入摘要、模板家族、类别、参考图可用性、实际路由和输出摘要。无参考图的样本只参与视觉与结构检查。未核实历史训练成员关系前，不标为历史模型未见。

## 第二批 · GTNH 历史输入检查

[私有 Release gtnh-input-v1](https://github.com/20051111/pixellift-weights/releases/tag/gtnh-input-v1) 中的 PixelLift-GTNH-input.zip 为 161,341,940 字节。SHA-256 与发布记录一致，55,077 个条目的 CRC 均通过，无同名条目。仅读取数据，未执行包内的 v6.py。

| 检查项 | 结果 |
|---|---:|
| PNG 与来源表逐路径一致，全部解码成功 | 51,929 |
| 16×16 PNG，含透明及特殊用途贴图 | 39,239 |
| 排除全透明、带 animation 键、元数据解析失败的 16×16 图 | 39,033 |
| 其中方块目录 / 物品目录 / 其他路径 | 20,041 / 17,813 / 1,179 |
| 上述 39,033 张按原始 RGBA 像素精确去重 | 34,386 |
| PNG 附属元数据 / 找不到对应 PNG | 3,146 / 0 |
| 可解析且含 animation 键 / 严格 JSON 对象检查失败 | 2,929 / 65 |

这批数据只反映历史低分辨率输入。精确去重仍包含换色、重复底板及隐藏 RGB 差异。尚无 Faithful 配对数、独立结构数或盲测成绩。

### 需要保留的异常记录

- sources.json 记录了 258 个输入 JAR、43 条重复来源记录和 8 条原始采集错误。已入包 PNG 全部可解码，无法由此推断原始素材全部收齐。
- 65 份元数据未通过 UTF-8 JSON 对象检查，保留原样。详单中的 invalid_metadata 为对应 PNG 路径，追加 .mcmeta 即可定位。未对其余元数据做帧序或游戏兼容性验收。
- V8.1 的四份 *-test.txt 各列 10 个样例。直接匹配命中 0 条。仅在比较时将 textures/blocks 和 textures/items 统一为单数，40 条均各有一个候选。未改写文件，也未确认其内容或版本一致。这 40 条不能代表完整的 1,374 张历史测试集。

### 权重与复现依赖

11 份权重逐文件 SHA-256 与清单一致。在 PyTorch 2.16.0+cpu 上用归档导出器的加载函数验证了 V6 六条路线及 V8.1 两个物品模型，均能构建。未生成推理结果。

**更正**　V7 自动选模归档与 V6 共享 routes.pt。完整 [混搭导出器](../code/v8.1-hybrid/hybrid_export.py) 还加载 gt5-block 和 new-block 各自的 transfer、scratch 两份 best.pt。已将 [V7 验证记录](../reports/v7/validation.json) 的四个摘要与归档权重比对，均未命中。不能用 routes.pt 代替这四份候选。

**可选复现**　已找到 Modernity 历史原包。重新运行旧版混搭推理仍缺 V7-candidates-3bb7a90925197c86.zip。按成品对照方案，此项不影响 P0 验收。

### 复核方法

在仓库根目录执行以下命令。依赖 Python 3.10+ 与 Pillow，本次使用 Python 3.12、Pillow 13.0。脚本校验指定版本的输入包、归档权重摘要和示例路径，并生成 [JSON 明细](../reports/v9/p0/gtnh-input-v1.json)。模型构建检查另行执行。

```bash
python code/v9/audit_gtnh.py /path/to/PixelLift-GTNH-input.zip > /tmp/p0-audit.json
diff -u reports/v9/p0/gtnh-input-v1.json /tmp/p0-audit.json
```
