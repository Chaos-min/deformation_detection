"""合成数据自检：带坡、陡坎和模拟植被的地形，逐模块验证。运行：python -m pytest tests/test_deform.py"""
import json
from pathlib import Path

import numpy as np

SIZE = (60.0, 40.0)


def terrain(x, y):
    """约 27 度的斜坡 + 起伏 + x=30 处 3 m 高的陡坎。"""
    return 0.5 * x + 2.0 * np.sin(y / 8.0) + np.where(x > 30.0, 3.0, 0.0)


def make_scene(seed=0, density=40.0, noise=0.01):
    """返回 (xyz, is_ground)。树下地面点只保留 30%，模拟林下稀疏。"""
    rng = np.random.default_rng(seed)
    n = int(SIZE[0] * SIZE[1] * density)
    xy = rng.uniform((0, 0), SIZE, (n, 2))
    trees = rng.uniform((5, 5), (SIZE[0] - 5, SIZE[1] - 5), (12, 2))
    under = (np.linalg.norm(xy[:, None] - trees[None], axis=2) < 3.0).any(1)
    xy = xy[~under | (rng.random(n) < 0.3)]
    ground = np.c_[xy, terrain(*xy.T) + rng.normal(0, noise, len(xy))]
    veg = []
    for t in trees:
        r, a = 3.0 * np.sqrt(rng.random(1500)), rng.uniform(0, 2 * np.pi, 1500)
        p = t + np.c_[r * np.cos(a), r * np.sin(a)]
        veg.append(np.c_[p, terrain(*p.T) + rng.uniform(2.0, 8.0, 1500)])
    p = rng.uniform((0, 0), SIZE, (4000, 2))
    veg.append(np.c_[p, terrain(*p.T) + rng.uniform(0.3, 1.5, 4000)])
    veg = np.vstack(veg)
    return np.vstack([ground, veg]), np.r_[np.ones(len(ground), bool), np.zeros(len(veg), bool)]


def make_ground_only(seed=0, density=30.0, noise=0.005):
    rng = np.random.default_rng(seed)
    n = int(SIZE[0] * SIZE[1] * density)
    xy = rng.uniform((0, 0), SIZE, (n, 2))
    return np.c_[xy, terrain(*xy.T) + rng.normal(0, noise, n)]


def test_sample_band_keeps_box_and_drops_canopy():
    from deform.pipeline import _sample_band

    xyz = np.array([
        [0.01, 0.01, 0.0],
        [0.02, 0.02, 0.08],
        [0.03, 0.03, 2.0],
        [1.0, 1.0, 5.0],
    ])
    out = _sample_band(xyz, 0.1)
    zs = set(np.round(out[:, 2], 5))
    assert zs == {0.0, 0.08, 5.0}


def test_denoise_removes_isolated_outliers_and_keeps_sparse_ground():
    from deform.denoise import denoise

    xyz, is_ground = make_scene()
    rng = np.random.default_rng(1)
    xy = rng.uniform((0, 0), SIZE, (300, 2))
    outliers = np.c_[xy, terrain(*xy.T) + rng.choice([-1, 1], 300) * rng.uniform(15, 40, 300)]

    keep = denoise(np.vstack([xyz, outliers]))

    assert keep[len(xyz):].mean() <= 0.05, "注入的离群点删除率应 >= 95%"
    assert keep[: len(xyz)][is_ground].mean() >= 0.99, "地面点（含林下稀疏区）保留率应 >= 99%"


def test_iptd_separates_ground_from_vegetation_and_keeps_scarp():
    from deform.iptd import iptd

    xyz, is_ground = make_scene()
    ground = iptd(xyz)

    assert (~ground[is_ground]).mean() < 0.05, "地面点被错判为非地面的比例应 < 5%"
    assert ground[~is_ground].mean() < 0.05, "非地面点被错判为地面的比例应 < 5%"
    near_scarp = is_ground & (np.abs(xyz[:, 0] - 30.0) < 1.0)
    assert ground[near_scarp].mean() > 0.8, "陡坎上下 1 m 内的地面点应大部分保留"


def test_register_recovers_known_shift_with_deformation_patch():
    from deform.register import apply_transform, invert_transform, register

    ref = make_ground_only(seed=2)
    shift = np.array([0.05, -0.03, 0.02])
    tgt = ref + shift
    # 一块抬升 20 cm 的形变，不应把配准带偏太多
    patch = (tgt[:, 0] > 40) & (tgt[:, 0] < 50) & (tgt[:, 1] > 10) & (tgt[:, 1] < 25)
    tgt = tgt.copy()
    tgt[patch, 2] += 0.20

    matrix, info = register(ref, tgt, reduction_point=np.mean(ref, 0), voxel=0.5,
                            supervoxel_resolution=3.0, initial_distance_threshold=0.3,
                            level_of_detection=0.05, max_translation=0.5, max_rotation_deg=1.0)
    x0 = np.mean(ref, 0)
    aligned = apply_transform(tgt, matrix, x0)
    assert np.allclose(invert_transform(aligned, matrix, x0), tgt)
    # 稳定区（非 patch）上的中位位移应接近 0
    stable = ~patch
    med = np.median(aligned[stable] - ref[stable], axis=0)
    assert np.linalg.norm(med) < 0.03, f"稳定区残余位移过大: {med}, status={info['status']}"
    assert np.isfinite(info["residual_before"]) and np.isfinite(info["residual_after"])


def test_registration_error_uses_stable_cluster_not_the_tail():
    from deform.change import stable_registration_error

    rng = np.random.default_rng(0)
    stable = rng.normal(0.0, 0.02, 4000)
    tail = rng.uniform(1.0, 8.0, 1500)
    reg = stable_registration_error(np.r_[stable, tail])
    assert 0.012 < reg < 0.035, reg


def test_m3c2_recovers_10cm_uplift_and_colorize_sign():
    from deform.change import colorize, m3c2, voxel_corepoints

    ref = make_ground_only(seed=3, density=40.0)
    tgt = ref.copy()
    patch = (tgt[:, 0] > 35) & (tgt[:, 0] < 45) & (tgt[:, 1] > 12) & (tgt[:, 1] < 22)
    tgt[patch, 2] += 0.10

    core = voxel_corepoints(tgt, 0.5)
    deformation, lod, significant, reg, _ = m3c2(ref, tgt, core, normal_radii=[1.0], cyl_radius=0.75, max_distance=2.0)
    in_patch = ((core[:, 0] > 35) & (core[:, 0] < 45) & (core[:, 1] > 12) & (core[:, 1] < 22))
    assert np.nanmedian(deformation[in_patch]) > 0.05, "抬升块形变应为正且接近 0.10 m"
    assert np.nanmedian(deformation[in_patch]) < 0.15
    # 稳定区显著比例不应过高
    assert significant[~in_patch].mean() < 0.2

    rgb = colorize(deformation, lod, 0.15, significant)
    pos = significant & (deformation > 0)
    if pos.any():
        assert rgb[pos, 0].mean() > rgb[pos, 2].mean(), "正值应偏暖色（红 > 蓝）"


def _chroma(rgb):
    row = np.asarray(rgb, int)
    return int(row.max() - row.min())


def test_colorize_scale_is_meters_and_lod_only_drops_saturation():
    from deform.change import colorize

    full = colorize(np.array([0.10]), np.array([0.02]), 0.20, np.array([True]))
    also_full = colorize(np.array([0.10]), np.array([0.09]), 0.20, np.array([True]))
    faint = colorize(np.array([0.10]), np.array([0.50]), 0.20, np.array([False]))
    unreliable = colorize(np.array([0.30]), np.array([0.05]), 0.20, np.array([False]))
    trusted = colorize(np.array([0.30]), np.array([0.05]), 0.20, np.array([True]))
    wide = colorize(np.array([0.10]), np.array([0.01]), 1.0, np.array([True]))
    empty = colorize(np.array([np.nan]), np.array([np.nan]), 0.20)

    assert np.array_equal(full, also_full), "过了各自的 LoD 后，同一米数应是同一颜色"
    assert _chroma(full) > _chroma(faint), "没过 LoD 应发灰"
    assert full[0, 0] > full[0, 2], "正值应偏红"
    assert faint[0, 0] > faint[0, 2], "发灰后仍能看出上升"
    assert _chroma(trusted) > _chroma(unreliable), "样本不足的大数不能涂成纯色"
    # RdBu 靠近 0 时三通道都高，更宽的色尺红蓝差更小，不能比红色通道的绝对值
    assert int(full[0, 0]) - int(full[0, 2]) > int(wide[0, 0]) - int(wide[0, 2])
    assert tuple(empty[0]) == (80, 80, 80)


def _write_xyz_las(path, xyz, classification=None):
    import laspy

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.floor(xyz.min(0))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if classification is not None:
        las.classification = np.asarray(classification, np.uint8)
    las.write(str(path))


def test_tfmptd_rejects_canopy_and_keeps_scarp():
    from deform.tfmptd import tfmptd

    xyz, is_ground = make_scene()
    ground = tfmptd(xyz)
    above = xyz[:, 2] - terrain(xyz[:, 0], xyz[:, 1])

    assert (~ground[is_ground]).mean() < 0.02, "地面点被错判为非地面的比例应 < 2%"
    assert ground[(~is_ground) & (above > 2.0)].mean() < 0.01, "高于地面 2 m 的树冠不应被当成地面"
    near_scarp = is_ground & (np.abs(xyz[:, 0] - 30.0) < 1.0)
    assert ground[near_scarp].mean() > 0.7, "陡坎上下 1 m 内的地面点应大部分保留"


def test_csf_rejects_tall_canopy():
    from deform.csf_ground import csf_ground

    xyz, is_ground = make_scene()
    ground = csf_ground(xyz)
    above = xyz[:, 2] - terrain(xyz[:, 0], xyz[:, 1])

    assert ground[(~is_ground) & (above > 2.0)].mean() < 0.02, "高于地面 2 m 的树冠不应被当成地面"
    assert ground[(~is_ground) & (above > 0.4)].mean() < 0.15, "贴地植被不应大片留在地面里"
    assert ground[is_ground].mean() > 0.8, "大部分地面点应保留"
    near_scarp = is_ground & (np.abs(xyz[:, 0] - 30.0) < 1.0)
    assert ground[near_scarp].mean() > 0.7, "陡坎上下 1 m 内的地面点应大部分保留"


def test_colorbar_marks_lod_median(tmp_path):
    from deform.change import write_colorbar

    path = tmp_path / "colorbar.png"
    write_colorbar(path, vmax=5.73, lod_median=0.186)
    assert path.stat().st_size > 1000


def test_pipeline_end_to_end(tmp_path):
    from deform.pipeline import run

    # 小场景但保证 RoI 内地面点 > 1000：用较高密度、较小缓冲
    ref = make_ground_only(seed=4, density=50.0)
    tgt = ref + np.array([0.08, -0.05, 0.03])
    patch = (tgt[:, 0] > 35) & (tgt[:, 0] < 45) & (tgt[:, 1] > 12) & (tgt[:, 1] < 22)
    tgt[patch, 2] += 0.12
    # 加少量植被，避免 IPTD 把一切当地面
    rng = np.random.default_rng(4)
    veg_xy = rng.uniform((5, 5), (55, 35), (3000, 2))
    veg = np.c_[veg_xy, terrain(*veg_xy.T) + rng.uniform(2.0, 6.0, 3000)]
    ref2 = np.vstack([ref, veg])
    tgt2 = np.vstack([tgt, veg])

    base = tmp_path / "base.las"
    target = tmp_path / "target.las"
    _write_xyz_las(base, ref2)
    _write_xyz_las(target, tgt2)

    roi = {
        "target_id": "syn_A",
        "center": [30.0, 20.0, float(np.median(ref[:, 2]))],
        "center_axis": [0.0, 0.0, 1.0],
        "w": 50.0,
        "h": 30.0,
        "l": 40.0,
    }
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(json.dumps(roi), encoding="utf-8")
    out = tmp_path / "out"

    # 合成场景没有 classification=2，显式走 CSF，避免默认 cls 把地面点滤空
    results = run(
        str(base),
        str(target),
        str(roi_path),
        str(out),
        buffer=5.0,
        params={"register": {"supervoxel_resolution": 3.0, "max_rotation_deg": 1.0}},
        save_stages=True,
        ground="csf",
    )
    assert len(results) == 1
    d = out / "syn_A"
    for name in ("ground_heatmap.las", "roi_heatmap.las", "colorbar.png", "result.json"):
        assert (d / name).exists(), name
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert "counts" in result and result["counts"]["corepoints"] > 0
    assert result["vmax"] == 1.0
    assert result["registration"]["status"] == "applied"
    assert np.linalg.norm(result["registration"]["translation"]) > 0.02
    import laspy
    cloud = laspy.read(d / "ground_heatmap.las")
    pts = np.column_stack((np.asarray(cloud.x), np.asarray(cloud.y), np.asarray(cloud.z)))
    marked = [result[k]["xyz"] for k in ("max_positive", "max_negative") if result[k]]
    assert marked, "抬升块应给出显著极值"
    for xyz in marked:
        assert np.linalg.norm(pts - xyz, axis=1).min() < 0.002, xyz
    for name in result["stages"]:
        assert (d / name).exists(), name


def test_cls_takes_class2_before_sample(tmp_path):
    """同格里更低的非地面点不能挤掉 class 2。不传 ground 时默认是 cls。"""
    from deform.pipeline import run

    xx, yy = np.meshgrid(np.arange(40) * 0.4, np.arange(30) * 0.4)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    hole = (np.abs(xy[:, 0] - 4.0) < 1e-6) & (np.abs(xy[:, 1] - 4.0) < 1e-6)
    ground = np.column_stack([xy[~hole], np.full((~hole).sum(), 10.0)])
    probe = ground[np.argmin((ground[:, 0] - 10.0) ** 2 + (ground[:, 1] - 8.0) ** 2)]
    noise = np.array([[probe[0] + 0.02, probe[1] + 0.02, 9.0]])
    veg = np.array([[xy[hole][0, 0], xy[hole][0, 1], 15.0]])
    xyz = np.vstack([ground, noise, veg])
    origin = xyz[:, :2].min(0)
    cell = np.floor((np.vstack([probe[:2], noise[0, :2]]) - origin) / 0.1).astype(int)
    assert np.array_equal(cell[0], cell[1]), "探针和噪声必须落在同一个抽稀格，否则测不到顺序"
    cls = np.r_[np.full(len(ground), 2, np.uint8), np.array([7, 1], np.uint8)]

    base, target = tmp_path / "base.las", tmp_path / "target.las"
    _write_xyz_las(base, xyz, cls)
    _write_xyz_las(target, xyz, cls)
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(json.dumps({
        "target_id": "cls_A",
        "center": [8.0, 6.0, 10.0],
        "w": 16.0,
        "h": 12.0,
        "l": 10.0,
    }), encoding="utf-8")
    out = tmp_path / "out"
    results = run(str(base), str(target), str(roi_path), str(out), buffer=1.0, save_stages=True)
    assert results[0]["ground_method"] == "cls"

    import laspy
    cloud = laspy.read(out / "cls_A" / "stages" / "03_ground_base.las")
    pts = np.column_stack([np.asarray(cloud.x), np.asarray(cloud.y), np.asarray(cloud.z)])

    def near(p):
        return np.linalg.norm(pts - np.asarray(p, float), axis=1).min() < 0.01

    assert near(probe), "class 2 应留在抽稀之后"
    assert not near(noise[0]), "更低的 class 7 不应进入地面"
    assert not near(veg[0]), "class 1 不应进入地面"


def test_polygon_clip_drops_notch_and_keeps_buffer_ring(tmp_path):
    """凹多边形：缺口里的点丢掉，边上的点留在核心，缓冲距离内的点只留在环带。"""
    from deform.pipeline import _core_mask, _prepare_roi, _read_roi

    poly = [
        [0, 0], [10, 0], [10, 3], [4, 3], [4, 7], [10, 7], [10, 10], [0, 10],
    ]
    region = _prepare_roi({"polygon": poly + [poly[0]]})
    assert len(region["polygon"]) == 8
    xyz = np.array([
        [1.0, 5.0, 1.0],    # 多边形内
        [5.0, 0.0, 1.0],    # 底边上
        [10.4, 1.0, 1.0],   # 边界外 0.4 m
        [8.0, 5.0, 1.0],    # 缺口内，离边 2 m
        [11.0, 11.0, 1.0],  # 外接矩形加缓冲的角，离顶点约 1.41 m
    ])
    path = tmp_path / "pts.las"
    _write_xyz_las(path, xyz)
    got = _read_roi(path, region, buffer=1.0)
    xy = got[:, :2]

    def has(x, y):
        return np.hypot(xy[:, 0] - x, xy[:, 1] - y).min() < 0.01

    assert has(1, 5) and has(5, 0) and has(10.4, 1)
    assert not has(8, 5) and not has(11, 11)
    core = _core_mask(got[:, :2] - region["origin"][:2], region)
    core_xy = xy[core]
    assert np.hypot(core_xy[:, 0] - 1, core_xy[:, 1] - 5).min() < 0.01
    assert np.hypot(core_xy[:, 0] - 5, core_xy[:, 1] - 0).min() < 0.01
    assert np.hypot(core_xy[:, 0] - 10.4, core_xy[:, 1] - 1).min() > 0.01


def test_polygon_coverage_counts_cell_centers():
    from deform.pipeline import _coverage_polygon

    poly = np.array([[0, 0], [3, 0], [3, 3], [0, 3]], float)
    cov = _coverage_polygon(np.array([[0.5, 0.5, 0.0]]), poly)
    assert abs(cov - 1.0 / 9.0) < 1e-9


def test_polygon_roi_does_not_need_center(tmp_path):
    from deform.pipeline import DeformError, process_roi

    xs = np.arange(0.2, 4.0, 0.2)
    xx, yy = np.meshgrid(xs, xs)
    xyz = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    cls = np.full(len(xyz), 2, np.uint8)
    base, target = tmp_path / "base.las", tmp_path / "target.las"
    _write_xyz_las(base, xyz, cls)
    _write_xyz_las(target, xyz, cls)
    roi = {"target_id": "poly", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}
    try:
        process_roi(str(base), str(target), roi, str(tmp_path / "out"), buffer=1.0, sample=0)
    except DeformError as e:
        assert "too few" in str(e)
    else:
        raise AssertionError("地面点不足 1000 时应失败")


def test_mountain_roi_file_parses():
    from deform.pipeline import _prepare_roi, load_rois

    path = Path(__file__).resolve().parents[1] / "data" / "mountain_roi.json"
    rois = load_rois(path)
    region = _prepare_roi(rois[0])
    assert rois[0]["target_id"] == "mountain_A"
    assert len(region["polygon"]) == 14
