# P0 历史基准核查（输入检查完成，混搭复现待办）

归档快照 [870a1c3](https://github.com/20051111/pixellift-weights/tree/870a1c384e62e0633f9fc4c5f646cb5f06e38066)。已核对 [仓库说明](../README.md)、[权重清单](../weights/SHA256SUMS.txt) 与 [评估汇总](../reports/v8.1/summary.json)。本次核对结果见下文。未运行混搭推理。

## 两种结果分开记录

历史实验 c54c2ca01d2188ba 清洗前 6,849 对，剔除 551 对，剩余 6,298 对。历史测试集 1,374 张。下表仅供回溯。

| 报告项 | 加权 MAE | 额外颜色 |
|---|---:|---:|
| V6 | 9.158 | 94.456 |
| V71 | 9.566 | 2.239 |
| V8-trial | 9.001 | 2.497 |
| Selected | 9.158 | 94.456 |

自动选择 Selected 四组均为 V6。V9 对照采用历史混搭成品，需在固定样本上另行测量。V8-trial 的成绩不能代替混搭实测。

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

**暂停项**　保留 V7-candidates-3bb7a90925197c86.zip 及当时的 16× Modernity 29x 主包为待补依赖。历史导出以 Modernity 为主，GTNH 只补缺失路径。待补齐后核实实际使用的模式配置、冻结混合输入样本并复现基准。当前只完成历史输入检查，不标记 P0 整体通过。

### 复核方法

在仓库根目录执行以下命令。依赖 Python 3.10+ 与 Pillow，本次使用 Python 3.12、Pillow 13.0。脚本校验指定版本的输入包、归档权重摘要和示例路径，并生成 [JSON 明细](../reports/v9/p0/gtnh-input-v1.json)。模型构建检查另行执行。

```bash
python code/v9/audit_gtnh.py /path/to/PixelLift-GTNH-input.zip > /tmp/p0-audit.json
diff -u reports/v9/p0/gtnh-input-v1.json /tmp/p0-audit.json
```
