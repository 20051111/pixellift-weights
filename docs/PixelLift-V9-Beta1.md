# PixelLift V9 Beta 1 · 私有试用版

本阶段只做推理。底包按 P0 清单冻结，Modernity 29x 优先，GTNH 缺失路径由输入归档补齐。历史混搭成品提供动画、GUI、特殊尺寸和保护资源。保留 pack_format 1 及 myctmlib 设置。复制 ZIP 到对应 GTNH 实例的 resourcepacks 文件夹，在资源包页面选用。请先停用同路径覆盖包，保留旧包以便切回。

## 本地复现

使用 Python 3.12、NumPy、Pillow、SciPy 和 CPU PyTorch。在仓库外设置 SRC、WORK、OUT 三个不同目录。将 reports/v9/p0/baseline.json 中列出的三个原始归档放在 SRC。不要在 Git 内保存素材、缓存、测试反馈或导出文件。

```sh
python code/v9/freeze_p0.py "$SRC" "$SRC/audit"
python code/v9/p80_render.py "$SRC" "$WORK"
python code/v9/p80_pack.py "$SRC" "$WORK" "$OUT"
python code/v9/p80_verify.py "$SRC" "$OUT/Modernity-GTNH-PixelLift-V9-Beta1-2x.zip" "$WORK/routes.csv.gz" "$WORK/qa.json"
```

推理使用 P7.13 四路选型，Java 归入 new。静态 16×16 按输入像素、路线和透明轮廓权限复用计算。物品使用 P7.2，方块用 P7，两个 GT5 分支保留 V8.1。高风险结构、透明轮廓、接缝、管道多孔布局按规则回退至原混搭结果或最近邻。规则用于减少明显结构破坏，不能证明观感提升。保护项保留原有文件，包括 55 个元数据异常项目及 blockPixieDust.png。后者扩展名与实际编码不一致。

routes.csv.gz 每行对应一个 PNG 路径。input_sha256 为输入文件摘要，output_sha256 指历史包，result_sha 为 Beta1。method 区分 model、nearest、legacy 和 carry。anchor 是复用预测的首个路径，chosen 对应实际选择。drift、edge_delta、delta_px 描述候选预测，发生回退时不能当作最终成品的指标。family 是 P0 的精确布局签名，不能代替训练隔离组。

## ProjectRed 计时门崩溃回归

依据玩家提供的旧版 Timer 崩溃记录，integration/surface 下 120 张和 fabrication/surface 下 90 张编号遮罩改用原始 32×32 文件。method 为 original。这 210 张是逻辑输入，不能随材质包放大。无编号的 base、wirematte 等普通图层不在此规则中。校验要求所有编号图与 GTNH 输入逐字节一致，包括两组 TIME 各三张。安装后需要彻底退出游戏再启动，分别检查计时门、其他集成门、芯片及渲染恢复情况。离线检查不能代替上述实机回归。

## 反馈

下载同一预发布下的离线页面与 ZIP。页面内置 80 组对照，加载 ZIP 可逐张查看其余成品。使用与复核流程见[反馈说明](../feedback/README.md)。

附加 Java 检查使用 OpenJDK 21 的 ZipFile 与 ImageIO。以 GTNH 输入目录为准逐张读取编号遮罩并比较文件内容，防止导出漏项。

```sh
java -Djava.awt.headless=true code/v9/CheckProjectRed.java "$ZIP" "$SRC/PixelLift-GTNH-input.zip"
```
