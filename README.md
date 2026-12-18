# 面-两期山体形变

基准期与目标期机载点云，按 RoI 裁剪后：默认取 classification=2 的地面点，再抽稀、去噪，然后稳定区配准，M3C2 沿法线测距。正值向外/向上（暖色），负值向内/向下（冷色）。色相和深浅只表示位移米数，默认色尺 ±1 m。没过该点检测限的点发灰，不涂白。每期都用同一次首飞做 `--base`，米数才是相对首期的累计值。

## 环境

```bash
conda env create -f environment.yml
conda activate deform
```

## 运行

```bash
python -m deform --base 基准.las --target 目标.las --roi data/mountain_roi.json --out output
```

| 参数         | 作用                                                                       |
| ---------- | ------------------------------------------------------------------------ |
| `--buffer` | RoI 外扩缓冲带，默认 50 m，供配准用                                                   |
| `--sample` | 去噪前平面格（米），默认 0.1。每格留最低点和高出不超过 0.25 m 的最高点。`0` 关闭          |
| `--grid`   | 热图平面抽稀间距（米），默认 0.25。`0` 关闭。不参与 M3C2                                      |
| `--vmax`   | 热图 RGB 的色尺（米），默认 1。多期对比用同一档                                              |
| `--ground` | 地面提取：`cls`（默认，LAS classification=2）、`iptd`、`tfmptd` 或 `csf`            |
| `--params` | 覆盖 JSON，键为 `denoise` / `iptd` / `tfmptd` / `csf` / `register` / `change` |
| `--stages` | 额外写出各阶段点云，供算法自查                                                          |

`roi.json` 可以是一个对象或对象列表（多个山体逐个处理）。`polygon` 为按边界顺序排列的平面顶点 `[x, y]`（米，与 LAS 同一坐标系），多边形内所有高度都保留，`--buffer` 是到边界的水平距离。没有 `polygon` 时仍用 `center`、`w`（东西向全长）、`h`（南北向全长）的轴对齐矩形。`l` 和 `center_axis` 不参与裁剪。

## 输出

每个 `target_id` 一个目录：

| 文件 | 内容 |
|---|---|
| `ground_heatmap.las` | RoI 内地面点，按 `--grid` 抽稀，并保留全部核心点。RGB 为形变色 |
| `roi_heatmap.las` | 同上地面点，加上按同一间距抽过的非地面点；非地面点为灰。`--grid 0` 时为 RoI 内全部点 |
| `colorbar.png` | 满色线性色尺。虚线是检测限中位数，饱和度在此处达到最大 |
| `result.json` | 最大正/负形变及坐标、检测限、配准状态、点数、耗时 |

两个 LAS 的坐标仍是目标期原始坐标。附加字段：`deformation`（米）、`lod`（米）、`significant`。页面换档（±5 cm、±20 cm、±1 m、±5 m）时读 `deformation` 重上色，不要按单期重新拉伸。RGB 只烘焙默认档或 `--vmax` 指定的那一档。

`--stages` 时多一个 `stages/`：`01_clip_*`、`02_denoise_*`、`03_ground_*`、`04_registered_target`（已变到基准期坐标系）、`05_corepoints`（带形变字段）。

## 检查

```bash
python -m pytest tests/test_deform.py
python tests/validate_real.py          # 需要 data/ 里的两期 LAS
python tests/validate_real.py --full   # 跑真实全流程
```

裸露平缓面的检测限大约 4–5 cm，植被陡坡更差。RoI 连同缓冲带一起移动时测不出来。

`cls` 先保留 classification=2，再抽稀、去噪。`iptd`、`tfmptd`、`csf` 仍是先抽稀、去噪，再提取地面。没有 class 2 的 LAS 会因地面点不足 1000 而失败，这时显式传 `--ground csf`。