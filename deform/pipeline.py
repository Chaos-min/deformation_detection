"""流程编排：RoI 读取、LAS 裁剪、去噪→IPTD→配准→M3C2→写出。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import laspy
import numpy as np

from deform.change import (
    DEFAULT_VMAX,
    colorize,
    extrema,
    m3c2,
    propagate_to_points,
    voxel_corepoints,
    voxel_keep_indices,
    write_colorbar,
)
from deform.denoise import denoise
from deform.iptd import iptd
from deform.tfmptd import tfmptd
from deform.csf_ground import csf_ground
from deform.register import apply_transform, invert_transform, register


class DeformError(Exception):
    """可预期的输入/覆盖率错误，由 CLI 转成非零退出。"""


def load_rois(roi_json):
    data = json.loads(Path(roi_json).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    raise DeformError("roi.json must be an object or a list of objects")


def _crs_wkt(header):
    try:
        crs = header.parse_crs()
        return crs.to_wkt() if crs is not None else None
    except Exception:
        return None


def read_header_meta(las_path):
    with laspy.open(las_path) as reader:
        h = reader.header
        return {
            "scales": np.array(h.scales, float),
            "offsets": np.array(h.offsets, float),
            "point_format_id": int(h.point_format.id),
            "version": f"{h.version.major}.{h.version.minor}",
            "crs_wkt": _crs_wkt(h),
            "vlrs": list(h.vlrs),
        }


def _read_window(las_path, lo, hi, chunk_size=4_000_000, classification=False):
    """分块读取，返回水平窗口内的 xyz。classification=True 时一并返回分类值。"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    parts, classes = [], []
    with laspy.open(las_path) as reader:
        for pts in reader.chunk_iterator(chunk_size):
            x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
            m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            if m.any():
                parts.append(np.column_stack([x[m], y[m], z[m]]))
                if classification:
                    classes.append(np.asarray(pts.classification)[m])
    if not parts:
        xyz = np.zeros((0, 3), float)
        return (xyz, np.zeros(0, np.uint8)) if classification else xyz
    xyz = np.vstack(parts)
    if classification:
        return xyz, np.concatenate(classes).astype(np.uint8, copy=False)
    return xyz


def read_clipped_xyz(las_path, center, w, h, buffer, chunk_size=4_000_000, classification=False):
    """轴对齐矩形外扩 buffer 后的水平范围。"""
    center = np.asarray(center, float)
    half = np.array([w / 2 + buffer, h / 2 + buffer])
    return _read_window(las_path, center[:2] - half, center[:2] + half, chunk_size, classification)


def _clean_polygon(raw):
    """闭合环的平面顶点。丢掉连续重复点和首尾重复点，Z 不参与。"""
    poly = np.asarray(raw, np.float64)
    if poly.ndim != 2 or poly.shape[1] < 2 or poly.shape[0] < 3:
        raise DeformError("polygon needs at least 3 [x, y] vertices")
    xy = poly[:, :2]
    keep = np.ones(len(xy), dtype=bool)
    keep[1:] = np.diff(xy, axis=0).any(axis=1)
    xy = xy[keep]
    if len(xy) >= 2 and np.array_equal(xy[0], xy[-1]):
        xy = xy[:-1]
    if len(xy) < 3:
        raise DeformError("polygon needs at least 3 distinct vertices")
    area2 = np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
    if area2 == 0.0:
        raise DeformError("polygon has no area")
    return xy


def _prepare_roi(roi):
    """polygon 优先。否则用 center、w、h 的轴对齐矩形。局部原点：多边形用顶点平均，Z 取 0。"""
    if "polygon" in roi:
        poly = _clean_polygon(roi["polygon"])
        origin = np.array([poly[:, 0].mean(), poly[:, 1].mean(), 0.0])
        return {
            "polygon": poly,
            "poly_local": poly - origin[:2],
            "origin": origin,
            "w": None,
            "h": None,
        }
    try:
        center = np.asarray(roi["center"], np.float64)
        w, h = float(roi["w"]), float(roi["h"])
    except KeyError as e:
        raise DeformError("roi needs polygon or center, w, h") from e
    if center.shape != (3,):
        raise DeformError("center must be [x, y, z]")
    return {"polygon": None, "poly_local": None, "origin": center, "w": w, "h": h}


def _ring_edges(poly):
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    ok = (x0 != x1) | (y0 != y1)
    return x0[ok], y0[ok], x1[ok], y1[ok]


def _segment_distance(xy, x0, y0, x1, y1):
    """每个点到各边的最短水平距离。边数是手填的，按边循环，避免 (点数 × 边数) 的大数组。"""
    xy = np.asarray(xy, np.float64)
    dmin = np.full(len(xy), np.inf)
    for ax, ay, bx, by in zip(x0, y0, x1, y1):
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby
        if ab2 == 0.0:
            continue
        t = ((xy[:, 0] - ax) * abx + (xy[:, 1] - ay) * aby) / ab2
        np.clip(t, 0.0, 1.0, out=t)
        dmin = np.minimum(dmin, np.hypot(xy[:, 0] - (ax + t * abx), xy[:, 1] - (ay + t * aby)))
    return dmin


def _points_in_polygon(xy, poly, edge_eps=1e-4):
    """偶奇规则。边界算在内：离边不超过 edge_eps 米的点也算内部。"""
    xy = np.asarray(xy, np.float64)
    if xy.ndim == 1:
        xy = xy.reshape(1, -1)
    xy = xy[:, :2]
    n = len(xy)
    if n == 0:
        return np.zeros(0, dtype=bool)
    x0, y0, x1, y1 = _ring_edges(poly)
    inside = np.zeros(n, dtype=bool)
    for s in range(0, n, 100_000):
        pts = xy[s:s + 100_000]
        px, py = pts[:, 0:1], pts[:, 1:2]
        cond = (y0 > py) != (y1 > py)
        denom = y1 - y0
        xint = x0 + (py - y0) * (x1 - x0) / np.where(denom == 0.0, 1.0, denom)
        inside[s:s + len(pts)] = (np.count_nonzero(cond & (px < xint), axis=1) & 1).astype(bool)
    outside = ~inside
    if edge_eps > 0 and outside.any():
        inside[outside] = _segment_distance(xy[outside], x0, y0, x1, y1) <= edge_eps
    return inside


def _in_polygon_buffer(xy, poly, buffer):
    """多边形内部，或到边界的水平距离不超过 buffer。"""
    inside = _points_in_polygon(xy, poly)
    if buffer <= 0 or len(xy) == 0 or inside.all():
        return inside
    outside = ~inside
    inside[outside] = _segment_distance(xy[outside], *_ring_edges(poly)) <= buffer
    return inside


def _read_roi(las_path, region, buffer, chunk_size=4_000_000, classification=False):
    """矩形仍按轴对齐外扩。多边形先用外接矩形粗筛，再丢掉离边界超过 buffer 的点。"""
    if region["polygon"] is None:
        return read_clipped_xyz(
            las_path, region["origin"], region["w"], region["h"], buffer, chunk_size, classification,
        )
    poly = region["polygon"]
    got = _read_window(las_path, poly.min(0) - buffer, poly.max(0) + buffer, chunk_size, classification)
    xyz, cls = got if classification else (got, None)
    if len(xyz) == 0:
        return got
    keep = _in_polygon_buffer(xyz[:, :2], poly, buffer)
    if classification:
        return xyz[keep], cls[keep]
    return xyz[keep]


def _core_mask(xy, region):
    """核心区：矩形用局部坐标下的轴对齐框，多边形用偶奇规则。不含缓冲环。"""
    if region["polygon"] is None:
        return _in_roi_mask(xy, np.zeros(2), region["w"], region["h"])
    return _points_in_polygon(xy, region["poly_local"])


def _in_roi_mask(xy, center_xy, w, h):
    return (np.abs(xy[:, 0] - center_xy[0]) <= w / 2) & (np.abs(xy[:, 1] - center_xy[1]) <= h / 2)


def _coverage(xy, center, w, h, cell=1.0):
    m = _in_roi_mask(xy, center[:2], w, h)
    if not m.any():
        return 0.0
    origin = np.array([center[0] - w / 2, center[1] - h / 2])
    nx, ny = max(1, int(np.ceil(w / cell))), max(1, int(np.ceil(h / cell)))
    ij = np.floor((xy[m, :2] - origin) / cell).astype(np.int64)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)]
    if len(ij) == 0:
        return 0.0
    return np.unique(ij, axis=0).shape[0] / float(nx * ny)


def _coverage_polygon(xy, poly, cell=1.0):
    """分母是格心落在多边形内的 1 m 格，分子是其中有点的格。"""
    xy = np.asarray(xy, np.float64)
    if xy.ndim == 1 or len(xy) == 0:
        return 0.0
    xy = xy[:, :2]
    origin = np.floor(poly.min(0) / cell) * cell
    nx = int(np.floor((poly[:, 0].max() - origin[0]) / cell)) + 1
    ny = int(np.floor((poly[:, 1].max() - origin[1]) / cell)) + 1
    if nx <= 0 or ny <= 0:
        return 0.0
    xs = origin[0] + (np.arange(nx) + 0.5) * cell
    ys = origin[1] + (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cell_in = _points_in_polygon(np.column_stack([gx.ravel(), gy.ravel()]), poly)
    n_cells = int(cell_in.sum())
    if n_cells == 0:
        return 0.0
    m = _points_in_polygon(xy, poly)
    if not m.any():
        return 0.0
    ij = np.floor((xy[m] - origin) / cell).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    ij = ij[ok]
    if len(ij) == 0:
        return 0.0
    occupied = np.unique(ij[:, 0] * ny + ij[:, 1])
    return int(cell_in[occupied].sum()) / float(n_cells)


def write_heatmap_las(path, xyz, rgb, classification, deformation, lod, significant, header_meta):
    """写出带 deformation/lod/significant 附加字段的点云。"""
    n = len(xyz)
    header = laspy.LasHeader(point_format=header_meta["point_format_id"], version=str(header_meta["version"]))
    header.scales = header_meta["scales"]
    header.offsets = header_meta["offsets"]
    header.add_extra_dim(laspy.ExtraBytesParams(name="deformation", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="lod", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="significant", type=np.uint8))
    # 坐标系 VLR：尽量拷贝
    for vlr in header_meta.get("vlrs") or []:
        try:
            header.vlrs.append(vlr)
        except Exception:
            pass
    out = laspy.LasData(header)
    out.x, out.y, out.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out.classification = np.asarray(classification, np.uint8)
    out.red = (np.asarray(rgb[:, 0], np.uint16) * 257)
    out.green = (np.asarray(rgb[:, 1], np.uint16) * 257)
    out.blue = (np.asarray(rgb[:, 2], np.uint16) * 257)
    out.deformation = np.asarray(deformation, np.float32)
    out.lod = np.asarray(np.where(np.isfinite(lod), lod, -1.0), np.float32)
    out.significant = np.asarray(significant, np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write(str(path))


def write_xyz_las(path, xyz, header_meta, classification=None):
    """只写坐标（和可选分类），供各阶段自查。坐标系与输入一致。"""
    header = laspy.LasHeader(point_format=0, version=str(header_meta["version"]))
    header.scales = header_meta["scales"]
    header.offsets = header_meta["offsets"]
    for vlr in header_meta.get("vlrs") or []:
        try:
            header.vlrs.append(vlr)
        except Exception:
            pass
    out = laspy.LasData(header)
    out.x, out.y, out.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if classification is not None:
        out.classification = np.asarray(classification, np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write(str(path))


def _merge_params(defaults, overrides):
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in defaults.items()}
    if not overrides:
        return out
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


DEFAULT_PARAMS = {"denoise": {}, "iptd": {}, "tfmptd": {}, "csf": {}, "register": {}, "change": {}}
_GROUND = {"iptd": iptd, "tfmptd": tfmptd, "csf": csf_ground}


def _sample_band(xyz, cell, band=0.25):
    """每格留最低点，以及高出最低点不超过 band 的最高点。树冠丢掉，坑底和矮盒子留下。"""
    if cell <= 0 or len(xyz) < 2:
        return xyz
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / cell).astype(np.int64)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    order = np.lexsort((xyz[:, 2], key))
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    cuts = np.flatnonzero(first)
    zs = xyz[order, 2]
    limit = np.repeat(zs[cuts] + band, np.diff(np.r_[cuts, len(order)]))
    pos = np.arange(len(order))
    pos[zs > limit] = -1
    last = np.maximum.reduceat(pos, cuts)
    keep = np.unique(np.concatenate([order[cuts], order[last[last >= 0]]]))
    return xyz[keep]


def process_roi(base_las, target_las, roi, out_dir, buffer=50.0, vmax=None, params=None, save_stages=False, ground="cls", grid=0.25, sample=0.1):
    params = _merge_params(DEFAULT_PARAMS, params)
    timings, warnings = {}, []
    region = _prepare_roi(roi)
    center = region["origin"]
    target_id = str(roi.get("target_id", "roi"))
    out_roi = Path(out_dir) / target_id
    out_roi.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    base_meta = read_header_meta(base_las)
    tgt_meta = read_header_meta(target_las)
    if ground == "cls":
        base_xyz, base_cls = _read_roi(base_las, region, buffer, classification=True)
        tgt_xyz, tgt_cls = _read_roi(target_las, region, buffer, classification=True)
    else:
        if ground not in _GROUND:
            raise DeformError(f"unknown ground filter: {ground}")
        base_xyz = _read_roi(base_las, region, buffer)
        tgt_xyz = _read_roi(target_las, region, buffer)
    timings["read"] = time.perf_counter() - t0

    if len(base_xyz) == 0 or len(tgt_xyz) == 0:
        raise DeformError(f"{target_id}: no overlap between RoI+buffer and point clouds")
    if base_meta.get("crs_wkt") and tgt_meta.get("crs_wkt") and base_meta["crs_wkt"] != tgt_meta["crs_wkt"]:
        raise DeformError("base and target CRS differ")

    if region["polygon"] is None:
        cov = _coverage(tgt_xyz, center, region["w"], region["h"])
    else:
        cov = _coverage_polygon(tgt_xyz, region["polygon"])
    if cov < 0.5:
        raise DeformError(f"{target_id}: target coverage {cov:.1%} < 50%")
    if cov < 1.0 - 1e-6:
        warnings.append(f"target coverage {cov:.1%} < 100%")

    base_local = base_xyz - center
    tgt_local = tgt_xyz - center
    tgt_ng = None
    if ground == "cls":
        # 抽稀留每格最低点。class 2 必须先取，否则更低的噪声点会把地面点挤出格子。
        # 非地面点留给 roi_heatmap：只留 RoI 核心，不走 sample/去噪。
        t0 = time.perf_counter()
        ng = tgt_local[tgt_cls != 2]
        tgt_ng = ng[_core_mask(ng[:, :2], region)] if len(ng) else ng
        base_local = base_local[base_cls == 2]
        tgt_local = tgt_local[tgt_cls == 2]
        timings["cls"] = time.perf_counter() - t0
    sample_used = float(sample) if sample and sample > 0 else 0.0
    if sample_used:
        base_local = _sample_band(base_local, sample_used)
        tgt_local = _sample_band(tgt_local, sample_used)

    t0 = time.perf_counter()
    keep_b = denoise(base_local, **params["denoise"])
    keep_t = denoise(tgt_local, **params["denoise"])
    timings["denoise"] = time.perf_counter() - t0
    base_d, tgt_d = base_local[keep_b], tgt_local[keep_t]

    if ground == "cls":
        g_b = np.ones(len(base_d), bool)
        g_t = np.ones(len(tgt_d), bool)
    else:
        filt = _GROUND[ground]
        t0 = time.perf_counter()
        g_b = filt(base_d, **params[ground])
        g_t = filt(tgt_d, **params[ground])
        timings[ground] = time.perf_counter() - t0
    ref_g, tgt_g = base_d[g_b], tgt_d[g_t]

    in_b = _core_mask(ref_g[:, :2], region)
    in_t = _core_mask(tgt_g[:, :2], region)
    if in_b.sum() < 1000 or in_t.sum() < 1000:
        raise DeformError(
            f"{target_id}: ground points in RoI too few (base={int(in_b.sum())}, target={int(in_t.sum())})"
        )

    t0 = time.perf_counter()
    matrix, reg_info = register(
        ref_g,
        tgt_g,
        reduction_point=np.zeros(3),
        ring_mask_tgt=~in_t,
        **params["register"],
    )
    timings["register"] = time.perf_counter() - t0
    warnings.extend(reg_info.get("warnings") or [])

    tgt_d_aligned = apply_transform(tgt_d, matrix, np.zeros(3))
    tgt_g_aligned = tgt_d_aligned[g_t]

    change_params = dict(params["change"])
    core_voxel = change_params.pop("core_voxel", 0.25)
    core = voxel_corepoints(tgt_g_aligned[in_t], core_voxel)
    if len(core) == 0:
        raise DeformError(f"{target_id}: no core points")

    t0 = time.perf_counter()
    deformation, lod, significant, reg_err, _ = m3c2(ref_g, tgt_g_aligned, core, **change_params)
    timings["m3c2"] = time.perf_counter() - t0

    tgt_g_roi = tgt_g[in_t]
    tgt_g_roi_aligned = tgt_g_aligned[in_t]
    vmax_used = float(vmax) if vmax is not None else DEFAULT_VMAX
    lod_med = float(np.nanmedian(lod[np.isfinite(lod)])) if np.isfinite(lod).any() else float("nan")
    grid_used = float(grid) if grid > 0 else 0.0

    if grid_used == 0.0:
        d_g, l_g, s_g = propagate_to_points(tgt_g_roi_aligned, core, deformation, lod, significant)
        rgb_g = colorize(d_g, l_g, vmax_used, s_g, no_data_mask=~np.isfinite(d_g))

        # RoI 内全部去噪点
        tgt_roi_mask = _core_mask(tgt_d[:, :2], region)
        all_xyz = tgt_d[tgt_roi_mask] + center
        ground_in_roi = g_t[tgt_roi_mask]
        d_all = np.full(len(all_xyz), np.nan)
        l_all = np.full(len(all_xyz), np.nan)
        s_all = np.zeros(len(all_xyz), bool)
        rgb_all = np.full((len(all_xyz), 3), 128, np.uint8)
        d_all[ground_in_roi] = d_g
        l_all[ground_in_roi] = l_g
        s_all[ground_in_roi] = s_g
        rgb_all[ground_in_roi] = rgb_g

        ground_xyz = tgt_g_roi + center
        if tgt_ng is not None and len(tgt_ng):
            all_xyz = np.vstack([all_xyz, tgt_ng + center])
            d_all = np.r_[d_all, np.full(len(tgt_ng), np.nan)]
            l_all = np.r_[l_all, np.full(len(tgt_ng), np.nan)]
            s_all = np.r_[s_all, np.zeros(len(tgt_ng), bool)]
            rgb_all = np.vstack([rgb_all, np.full((len(tgt_ng), 3), 128, np.uint8)])
            ground_in_roi = np.r_[ground_in_roi, np.zeros(len(tgt_ng), bool)]
    else:
        # 写出前抽稀。核心点并入地面热图，极值坐标仍是热图里的点。
        core_idx = voxel_keep_indices(tgt_g_roi_aligned[:, :2], core_voxel)
        ground_idx = np.unique(np.concatenate([
            voxel_keep_indices(tgt_g_roi[:, :2], grid_used),
            core_idx,
        ]))
        d_g, l_g, s_g = propagate_to_points(
            tgt_g_roi_aligned[ground_idx], core, deformation, lod, significant,
        )
        rgb_g = colorize(d_g, l_g, vmax_used, s_g, no_data_mask=~np.isfinite(d_g))
        ground_xyz = tgt_g_roi[ground_idx] + center

        if tgt_ng is not None:
            ng_local = tgt_ng
        else:
            tgt_roi_mask = _core_mask(tgt_d[:, :2], region)
            ng_local = tgt_d[tgt_roi_mask][~g_t[tgt_roi_mask]]
        if len(ng_local):
            ng_local = ng_local[voxel_keep_indices(ng_local[:, :2], grid_used)]
        ng_xyz = ng_local + center
        n_g = len(ground_xyz)
        all_xyz = np.vstack([ground_xyz, ng_xyz]) if len(ng_xyz) else ground_xyz
        d_all = np.full(len(all_xyz), np.nan)
        l_all = np.full(len(all_xyz), np.nan)
        s_all = np.zeros(len(all_xyz), bool)
        rgb_all = np.full((len(all_xyz), 3), 128, np.uint8)
        ground_in_roi = np.zeros(len(all_xyz), bool)
        ground_in_roi[:n_g] = True
        d_all[:n_g] = d_g
        l_all[:n_g] = l_g
        s_all[:n_g] = s_g
        rgb_all[:n_g] = rgb_g

    write_heatmap_las(
        out_roi / "ground_heatmap.las",
        ground_xyz,
        rgb_g,
        np.full(len(ground_xyz), 2, np.uint8),
        np.where(np.isfinite(d_g), d_g, 0.0),
        l_g,
        s_g.astype(np.uint8),
        tgt_meta,
    )
    write_heatmap_las(
        out_roi / "roi_heatmap.las",
        all_xyz,
        rgb_all,
        np.where(ground_in_roi, 2, 1).astype(np.uint8),
        np.where(np.isfinite(d_all), d_all, 0.0),
        l_all,
        s_all.astype(np.uint8),
        tgt_meta,
    )
    try:
        write_colorbar(out_roi / "colorbar.png", vmax_used, lod_med)
    except OSError as e:
        warnings.append(f"colorbar: {e}")

    stage_files = []
    if save_stages:
        stage = out_roi / "stages"
        # 配准后的点在基准期坐标系，加回 RoI 中心后可与原始点云叠合
        dumps = {
            "01_clip_base.las": base_xyz,
            "01_clip_target.las": tgt_xyz,
            "02_denoise_base.las": base_d + center,
            "02_denoise_target.las": tgt_d + center,
            "03_ground_base.las": ref_g + center,
            "03_ground_target.las": tgt_g + center,
            "04_registered_target.las": tgt_d_aligned + center,
        }
        for name, cloud in dumps.items():
            write_xyz_las(stage / name, cloud, tgt_meta)
            stage_files.append(f"stages/{name}")
        write_heatmap_las(
            stage / "05_corepoints.las",
            core + center,
            colorize(deformation, lod, vmax_used, significant),
            np.full(len(core), 2, np.uint8),
            np.where(np.isfinite(deformation), deformation, 0.0),
            lod,
            significant.astype(np.uint8),
            tgt_meta,
        )
        stage_files.append("stages/05_corepoints.las")

    # 核心点在配准后的局部坐标里；页面用的热图是目标期原始坐标
    core_on_target = invert_transform(core, matrix, np.zeros(3))
    ext = extrema(core_on_target + center, deformation, lod, significant)
    result = {
        "target_id": target_id,
        "base_file": str(base_las),
        "target_file": str(target_las),
        "max_positive": ext["max_positive"],
        "max_negative": ext["max_negative"],
        "lod_median": lod_med,
        "registration_error": reg_err,
        "registration": {k: v for k, v in reg_info.items() if k != "warnings"},
        "coverage": cov,
        "counts": {
            "base_clipped": int(len(base_xyz)),
            "target_clipped": int(len(tgt_xyz)),
            "base_denoised": int(len(base_d)),
            "target_denoised": int(len(tgt_d)),
            "base_ground": int(len(ref_g)),
            "target_ground": int(len(tgt_g)),
            "corepoints": int(len(core)),
            "significant": int(significant.sum()),
        },
        "ground_method": ground,
        "grid": grid_used,
        "sample": sample_used,
        "vmax": vmax_used,
        "params": params,
        "timings": timings,
        "warnings": list(dict.fromkeys(warnings + list(reg_info.get("warnings") or []))),
        "stages": stage_files,
    }
    (out_roi / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run(base_las, target_las, roi_json, out_dir, buffer=50.0, vmax=None, params=None, save_stages=False, ground="cls", grid=0.25, sample=0.1):
    return [
        process_roi(
            base_las, target_las, roi, out_dir,
            buffer=buffer, vmax=vmax, params=params, save_stages=save_stages, ground=ground,
            grid=grid, sample=sample,
        )
        for roi in load_rois(roi_json)
    ]
