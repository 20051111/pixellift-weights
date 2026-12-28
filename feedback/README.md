# Beta1 反馈与人工复核

下载同一预发布下的 HTML。内置 80 组原始、历史和 Beta1 图像，搜索其他路径时在页面底部加载 Beta1 ZIP。使用新版 Chrome 或 Edge，点击保存并继续。记录留在浏览器本地，导出 JSON 后由本人提交到私有仓库 Issue 或交给维护者。CSV 仅供阅读。没有自动上传。游戏内截图请隐藏玩家名和服务器地址。没有仓库权限时可直接把 JSON 发给维护者。

## 本地维护

```sh
python code/v9/p81_review.py "$SRC" "$ZIP" "$WORK/routes.csv.gz" reports/v9/p80/summary.json "$OUT/PixelLift-V9-Beta1-Feedback.html"
python code/v9/p81_feedback.py "$SRC" "$ZIP" "$WORK/routes.csv.gz" "$INBOX"
```

SRC、WORK 与 ZIP 见 [导出文档](../docs/PixelLift-V9-Beta1.md)。INBOX 必须在仓库外。首次运行创建目录。把收到的 JSON 放进 raw 后重新运行，检查 queue.json 和 rejected/invalid.json。按原始记录指纹去重，统计报告次数，计数不等于独立用户数。拒绝错误版本、路径、摘要与异常字段。审核记录需要单独管理，按同一来源只保留最新授权。撤回授权时移走原始记录和相关审核文件并重新生成。

- A 类为人工修正的 32×32 PNG，放到 corrections/记录ID.png。检查版权、风格、图层、透明轮廓、输入对应关系以及是否确为人工修改。
- B 类为同一输入在旧包和 Beta1 间的明确偏好。像素相同、平局、偏好原始输入、都不好等不能作为胜负对。保留实际渲染来源。
- C 类用于查错和回归，如崩溃、截图、未授权或无法确认隔离的反馈。D 类为无问题且高分的保留观察项。两类均不作目标图。
- 训练候选仅限明确同意、原 P2 训练输入文件完全匹配、对应 OOF 路由相符且通过 P0/历史验证与测试路径、哈希、lock、L3、布局筛查的项目。数据不足时可以为空。其他新输入必须另行复核，严禁直接补入。

维护者复核后，新建 reviewed/记录ID.json，填入 id、class（A 或 B）、approved 和 rights_verified（两项均为布尔值 true）。A 还要填写 target_sha256。重新运行生成 accepted/candidates.json。相互冲突的同类标签暂不进入候选。preferences/pairs.json 仅列出已审批的 B。不得把候选清单直接当成训练集。

待真实样本足够后，按 lock、L3、同源像素和模板族联合分组，独立留出反馈验证组。历史 OOF 折只作参考。检查更正目标及低清输入与 P0、历史验证、测试的近重复与像素交集，复核无冲突后才生成独立训练包、验证清单和文件摘要。没有真实反馈时不创建空训练包，也不启动 GPU。

regression.csv 只保留去标识的实际故障。旧版 ProjectRed Timer 报告属于兼容性回归，不计入偏好或人工修正。
