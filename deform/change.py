"""M3C2 形变识别、LoD 显著性、热图着色与色标图。"""
import numpy as np
import py4dgeo
from scipy.spatial import cKDTree


def voxel_corepoints(xyz, voxel=0.25):
# def voxel_corepoints(xyz, voxel=0.1):
    """每个平面格保留第一个点，作为 M3C2 核心点。"""
    if len(xyz) == 0:
        return xyz
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / voxel).astype(np.int64)
    _, idx = np.unique(ij, axis=0, return_index=True)
    return xyz[np.sort(idx)]


def voxel_keep_indices(xy, voxel):
    """每个平面格保留第一个点的下标。格网规则与 voxel_corepoints 相同。"""
    xy = np.asarray(xy)
    if len(xy) == 0:
        return np.zeros(0, np.int64)
    ij = np.floor((xy[:, :2] - xy[:, :2].min(0)) / voxel).astype(np.int64)
    _, idx = np.unique(ij, axis=0, return_index=True)
    return np.sort(idx)


def stable_registration_error(deformation):
    """配准误差只从形变最集中的那一半点上估计。

    这半点是数值上的稳定点，不要求落在某一块地面上。开挖、残留植被等大形变
    落在这段窗口外面，不参与。正态总体下，含一半样本的最短区间宽度约为 1.349σ。
    """
    x = np.sort(np.asarray(deformation, float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return 0.0
    k = max(n // 2, 2)
    width = x[k - 1:] - x[:n - k + 1]
    return float(np.min(width) / 1.349)


def m3c2(
    ref_ground,
    tgt_ground,
    corepoints,
    normal_radii=(0.5, 1.0, 2.0),
    cyl_radius=0.5,
    max_distance=10.0,
    min_samples=5,
):
    """在核心点上计算形变。

    epochs 顺序为 (目标期, 基准期)，法线取自目标期；形变 = -distances，
    使正值表示目标期相对基准期沿法线向外/向上。

    返回 deformation, lod, significant, registration_error, uncertainties。
    """
    ref = py4dgeo.Epoch(np.ascontiguousarray(ref_ground, np.float64))
    tgt = py4dgeo.Epoch(np.ascontiguousarray(tgt_ground, np.float64))
    core = np.ascontiguousarray(corepoints, np.float64)

    algo = py4dgeo.M3C2(
        epochs=(tgt, ref),
        corepoints=core,
        normal_radii=list(normal_radii),
        cyl_radius=cyl_radius,
        max_distance=max_distance,
        registration_error=0.0,
        orientation_vector=np.array([0.0, 0.0, 1.0]),
    )
    distances, unc = algo.run()
    deformation = -np.asarray(distances, float)

    reg = stable_registration_error(deformation)
    valid = np.isfinite(deformation)

    lod0 = np.asarray(unc["lodetection"], float)
    lod = lod0 + 1.96 * reg
    n1 = np.asarray(unc["num_samples1"])
    n2 = np.asarray(unc["num_samples2"])
    significant = valid & (np.abs(deformation) > lod) & (n1 >= min_samples) & (n2 >= min_samples)
    return deformation, lod, significant, reg, unc


def propagate_to_points(points, corepoints, deformation, lod, significant, max_dist=0.5):
    """把核心点结果传到全部地面点；超过 max_dist 记为无数据（nan / False）。"""
    n = len(points)
    out_d = np.full(n, np.nan)
    out_l = np.full(n, np.nan)
    out_s = np.zeros(n, bool)
    if len(corepoints) == 0 or n == 0:
        return out_d, out_l, out_s
    dist, idx = cKDTree(corepoints).query(points, workers=-1)
    ok = dist <= max_dist
    out_d[ok] = deformation[idx[ok]]
    out_l[ok] = lod[idx[ok]]
    out_s[ok] = significant[idx[ok]]
    return out_d, out_l, out_s


# 热图 RGB 的色尺（米）。页面可改用 0.05 / 0.20 / 5，同一时间序列必须同一档。
DEFAULT_VMAX = 1.0
# 留下一点色相，避免被看成无数据。发灰只表示没过该点检测限。
SAT_MIN = 0.35


def colorize(deformation, lod, vmax, significant=None, no_data_mask=None):
    """返回 uint8 RGB。色相和深浅 = d/vmax；没过该点 LoD 则降低饱和度。无数据深灰。"""
    import matplotlib.cm as cm

    deformation = np.asarray(deformation, float)
    lod = np.asarray(lod, float)
    n = len(deformation)
    rgb = np.full((n, 3), 255, np.uint8)
    if no_data_mask is None:
        no_data_mask = ~np.isfinite(deformation)
    no_data_mask = np.asarray(no_data_mask, bool)
    rgb[no_data_mask] = (80, 80, 80)

    mask = np.isfinite(deformation) & ~no_data_mask
    if not mask.any() or not (vmax > 0):
        return rgb

    t = np.clip(deformation[mask] / vmax, -1.0, 1.0)
    try:
        cmap = __import__("matplotlib").colormaps["RdBu_r"]
    except (AttributeError, KeyError):
        cmap = cm.get_cmap("RdBu_r")
    colors = np.asarray(cmap((t + 1.0) * 0.5))[:, :3]

    d = deformation[mask]
    level = lod[mask]
    credibility = np.zeros(d.shape, float)
    usable = np.isfinite(level) & (level > 0)
    credibility[usable] = np.clip(np.abs(d[usable]) / level[usable], 0.0, 1.0)
    zero_level = np.isfinite(level) & (level == 0)
    credibility[zero_level] = np.abs(d[zero_level]) > 0
    if significant is not None:
        sig = np.asarray(significant, bool)[mask]
        unreliable = (~sig) & np.isfinite(level) & (np.abs(d) > level)
        credibility[unreliable] = 0.0

    sat = SAT_MIN + (1.0 - SAT_MIN) * credibility
    gray = colors.mean(axis=1, keepdims=True)
    colors = gray + sat[:, None] * (colors - gray)
    rgb[mask] = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
    return rgb


def write_colorbar(path, vmax, lod_median=None):
    """满色线性色标。虚线是检测限中位数：饱和度在此处达到最大。"""
    import os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize

    font = None
    for name in ("msyh.ttc", "simhei.ttf"):
        fp = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
        if os.path.isfile(fp):
            font = font_manager.FontProperties(fname=fp)
            break

    use_cm = vmax <= 0.20 + 1e-9
    scale = 100.0 if use_cm else 1.0
    unit = "厘米" if use_cm else "米"
    half = vmax * scale
    note = "深浅是累计位移；发灰是没过该点检测限，灰色不能跨期比大小"

    fig, ax = plt.subplots(figsize=(8, 2.2))
    gradient = np.linspace(-vmax, vmax, 256).reshape(1, -1)
    ax.imshow(
        gradient, aspect="auto", cmap="RdBu_r", norm=Normalize(-vmax, vmax), extent=[-half, half, 0, 1]
    )
    ax.set_yticks([])
    ax.set_xlabel(f"相对首期的累计法向位移（{unit}）：暖色上升，冷色沉降", fontproperties=font)
    shown = None if lod_median is None or not np.isfinite(lod_median) else lod_median * scale
    prec = None if shown is None else (f"{shown:.1f}" if use_cm else f"{shown:.3f}")
    if prec is not None and 0 < lod_median < vmax:
        x = lod_median * scale
        for tick in (-x, x):
            ax.axvline(tick, color="k", lw=0.8, ls="--")
        ax.set_title(f"虚线为检测限中位数 {prec} {unit}，饱和度在此处达到最大\n{note}", fontproperties=font)
    elif prec is not None and lod_median >= vmax:
        ax.set_title(f"检测限中位数 {prec} {unit}，落在色尺外\n{note}", fontproperties=font)
    else:
        ax.set_title(note, fontproperties=font)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def extrema(corepoints, deformation, lod, significant):
    """返回 max_positive / max_negative 字典或 None。"""
    out = {"max_positive": None, "max_negative": None}
    m = significant & np.isfinite(deformation)
    if not m.any():
        return out
    d, c, l = deformation[m], corepoints[m], lod[m]
    i = int(np.argmax(d))
    if d[i] > 0:
        out["max_positive"] = {"value": float(d[i]), "xyz": c[i].tolist(), "lod": float(l[i])}
    j = int(np.argmin(d))
    if d[j] < 0:
        out["max_negative"] = {"value": float(d[j]), "xyz": c[j].tolist(), "lod": float(l[j])}
    return out
