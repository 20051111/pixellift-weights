# 本地材质包部署与 CTM 连接纹理修复说明

## 1. 客户端本地材质包目录

- **GTNH 客户端 `resourcepacks` 目录**：
  `C:\Users\Danil\AppData\Roaming\PrismLauncher\instances\GTNH_2.9.3_ExtraNerf_Stargate\.minecraft\resourcepacks`
- **仓库导出包**：
  `exports/Modernity-GTNH-PixelLift-V11.2-2x-PRFix.zip`
- **展开材质包 GitHub 仓库**：
  `https://github.com/20051111/Modernity-GTNH-PixelLift`

> 后续每次更新本地材质包后，将新包同步至上述客户端 `resourcepacks` 目录，游戏内按 `F3+T`（或重新加载材质包）即可生效。

## 2. CTM 连接纹理问题根因

- `code/v10_decoupled/render_modernity_gtnh_v112_colab.py` 原逻辑仅渲染 `w == 16` 且 `h % 16 == 0` 的贴图，导致包内 **1,157 张** `*_ctm.png` / `*-ctm.png`（其中 `64×64` 占 943 张，其余为 `64×128`、`64×1024`、`128×128` 等）全部被标为 `non16_model` 跳过。
- `code/v10_decoupled/assemble_local_pack_v112.py` 对未进入 `v112_set` 的贴图全部回退至 `nn2_png_bytes`（2× 最近邻放大），导致所有连接贴图残留 `16×` 原始像素，与已走 V11.2 的 `32×` 基础贴图明显割裂。
- 实测验证：`MACHINE_BRONZEPLATEDBRICKS_ctm.png`（`64×64`）为 `0 / 1024` 非 NN2 块（100% 纯 NN2），而 `MACHINE_BRONZEPLATEDBRICKS.png`（`32×32`）为 `198 / 256` 非 NN2 块（已走 V11.2）。随机抽检 30 张 `*_ctm.png` 结果为 **30 / 30 纯 NN2**。

## 3. Colab GPU 补丁渲染 + 本地合入流程

1. **Colab GPU 运行**（需先挂载/拉取权重 `weights/v10_decoupled/stage1_blueprint_v4.pt` 和 `stage2_v111_patchgan.pt`）：
   ```bash
   python code/v10_decoupled/render_ctm_patch_colab.py --work-dir /content/v112_ctm_patch
   ```
   产出：`/content/v112_ctm_patch/v112_ctm_patch.zip`（按 `16×16` 独立网格切片渲染全部 `*_ctm.png` / `*-ctm.png`，避免跨象限串边）。

2. **本地零 GPU 合入与校验**（替换导出包并复核 `remaining_nn2`）：
   ```powershell
   python code/v10_decoupled/merge_ctm_patch_local.py `
     --patch-zip exports/v112_ctm_patch.zip `
     --pack-zip exports/Modernity-GTNH-PixelLift-V11.2-2x-PRFix.zip
   ```
   随后同步更新到客户端 `resourcepacks` 目录：
   `C:\Users\Danil\AppData\Roaming\PrismLauncher\instances\GTNH_2.9.3_ExtraNerf_Stargate\.minecraft\resourcepacks`

3. **推送至 `20051111/Modernity-GTNH-PixelLift`**：
   将更新后的 `*_ctm.png` / `*-ctm.png` 同步至展开仓库并提交推送，按需打 `v*` tag 触发 `.github/workflows/release.yml` 自动打包 Release。
