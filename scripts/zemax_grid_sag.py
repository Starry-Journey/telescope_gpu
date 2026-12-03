r"""FEA → Zemax Grid Sag truth chain (WP6, decisions D8/D9/D10).

链路（负责人给的流程）：
    FEA 顶面法向位移 CSV (x_mm, y_mm, dz_nm)
    → 扣刚体位移（活塞 + 两维倾斜；弯曲离焦保留，D9）
    → 插值到光瞳规则网格 → 写 Grid Sag .DAT
    → ZOS-API：加载处方 → M1 换 Grid Sag 面 → 光线追迹 → 出瞳 OPD 网格
    → （Zemax 之外）用仓库统一 Noll 4–15 基最小二乘拟合 → a_sim(h, T)

状态：本机无 Zemax 许可 —— `--check-only` 只跑 numpy 部分（D9 扣刚体、
网格化、DAT 写出），ZOS-API 注入/追迹部分代码就绪但**真实运行待许可
环境**；首次运行时必须核对 DAT 格式与 Manual 的 Grid Sag 一节。

用法（Windows 许可环境）：
    py -3.13 scripts\zemax_grid_sag.py --fea data\fea_cases\M1_gravity_45deg.csv \
        --zmx model\2.5m主系统.zmx --surface 4 --out C:\temp\grid_sag
    py -3.13 scripts\zemax_grid_sag.py --fea ... --check-only   # 无许可自检
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# M1 力学口径（设计文档：OD 2560 / ID 700 mm）。
M1_OD_MM = 2560.0
M1_ID_MM = 700.0
#: Grid Sag 网格单边点数（32×32 是 OpticStudio Grid Sag 的常用档位）。
GRID_N = 32


def load_fea_surface(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读 FEA 顶面 CSV（x_mm, y_mm, dz_nm），返回 (x, y, dz_mm)。"""
    xs, ys, zs = [], [], []
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames[:3] != ["x_mm", "y_mm", "dz_nm"]:
            raise ValueError(f"unexpected CSV header: {reader.fieldnames}")
        for row in reader:
            xs.append(float(row["x_mm"]))
            ys.append(float(row["y_mm"]))
            zs.append(float(row["dz_nm"]) * 1e-6)  # nm -> mm
    if not xs:
        raise ValueError(f"empty FEA surface: {csv_path}")
    return np.asarray(xs), np.asarray(ys), np.asarray(zs)


def remove_rigid_body(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """扣活塞 + 两维倾斜（D9）；弯曲离焦保留在面形里。

    拟合基 [1, x, y]（不含 z=x²+y² 的离焦项）——这是"刚体位姿"与
    "可被 M2 调焦补偿的弯曲分量"的分界，约定写进文档与注释。
    返回 (剩余面形, 刚体系数 [piston, tilt_x, tilt_y], 拟合 RMS)。
    """
    if x.size < 3:
        raise ValueError("need >= 3 nodes to fit a rigid plane")
    A = np.column_stack([np.ones_like(x), x, y])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    rigid = A @ coef
    resid = z - rigid
    rms_all = float(np.sqrt(np.mean(z ** 2)))
    rms_resid = float(np.sqrt(np.mean(resid ** 2)))
    return {"surface": resid, "rigid": coef.tolist(),
            "rms_before_mm": rms_all, "rms_after_mm": rms_resid}


def grid_from_nodes(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                    n: int = GRID_N, od_mm: float = M1_OD_MM,
                    id_mm: float = M1_ID_MM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """节点云 → 规则网格 (ny=n, nx=n)；口径环外的格点填 NaN。"""
    half = od_mm / 2.0
    axis = np.linspace(-half, half, n)
    r = np.sqrt(axis[:, None] ** 2 + axis[None, :] ** 2)
    mask = (r <= od_mm / 2.0) & (r >= id_mm / 2.0)
    grid = np.full((n, n), np.nan)
    # 线性插值节点云（FEA 节点分布足够密；外环用最近邻兜底避免空洞）
    from scipy.interpolate import griddata
    inside = np.column_stack([x, y])
    vals = griddata(inside, z, tuple(np.meshgrid(axis, axis)), method="linear")
    near = griddata(inside, z, tuple(np.meshgrid(axis, axis)), method="nearest")
    grid[mask] = np.where(np.isfinite(vals[mask]), vals[mask], near[mask])
    return axis, axis, grid


def write_grid_sag_dat(path: str | Path, x_axis: np.ndarray, y_axis: np.ndarray,
                       z_mm: np.ndarray) -> Path:
    """写 OpticStudio Grid Sag .DAT。

    格式（Manual > Grid Sag Surface；首次许可运行时核对）：
        第 1 行：x_center y_center r_size z_size（4 个数）
        随后 ny 行、每行 nx 个 z 值（透镜单位 mm），行序 = y 从 + 到 −，
        列序 = x 从 − 到 +；NaN 格点写 0（口径环外由 Zemax 孔径裁掉）。
    """
    ny, nx = z_mm.shape
    if ny != y_axis.size or nx != x_axis.size:
        raise ValueError("grid shape does not match axes")
    r_size = float(x_axis[-1] - x_axis[0])
    z_size = float(y_axis[-1] - y_axis[0])
    values = np.nan_to_num(z_mm, nan=0.0)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("0 0 %.10g %.10g\n" % (r_size, z_size))
        for j in range(ny - 1, -1, -1):  # y 从 + 到 −
            fh.write(" ".join("%.10g" % v for v in values[j]) + "\n")
    return Path(path)


def inject_and_trace(zmx: Path, dat: Path, surface: int, zos_dir: str,
                     tmp: Path) -> dict:
    """ZOS-API：M1 换 Grid Sag 面 → 追迹 → Zernike 系数表（需许可）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from zos_sensitivity import connect, read_table
    ZOSAPI, app = connect(zos_dir)
    try:
        system = app.PrimarySystem
        if system is None or not system.LoadFile(str(zmx), False):
            raise RuntimeError("LoadFile failed / no PrimarySystem")
        lde = system.LDE
        surf = lde.GetSurfaceAt(surface)
        # 换 Grid Sag 面型并指向 .DAT（RetainSurfaceSemantics 由调用方核对）
        if not surf.ChangeType(ZOSAPI.Editors.LDE.SurfaceType.GridSag):
            raise RuntimeError("ChangeType(GridSag) failed")
        surf.GetSurfaceCell(ZOSAPI.Editors.LDE.SurfaceRow.Column_GridFile
                            if hasattr(ZOSAPI.Editors.LDE,
                                       "SurfaceRow") else 1, 1).Value = str(dat)
        ana = system.Analyses.New_Analysis(
            ZOSAPI.Analysis.AnalysisIDM.ZernikeStandardCoefficients)
        ana.ApplyAndWaitForCompletion()
        ana.GetResults().GetTextFile(str(tmp))
        ana.Close()
        table = read_table(tmp)
        system.Close(False)
        return {"noll": dict(table)}
    finally:
        app.CloseApplication()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fea", required=True, help="FEA top-surface CSV")
    ap.add_argument("--zmx", default="", help="prescription (licensed run)")
    ap.add_argument("--surface", type=int, default=4)
    ap.add_argument("--zos-dir", default="")
    ap.add_argument("--out", default=r"C:\temp\grid_sag")
    ap.add_argument("--n", type=int, default=GRID_N)
    ap.add_argument("--check-only", action="store_true",
                    help="numpy parts only (no Zemax)")
    args = ap.parse_args()

    x, y, z = load_fea_surface(args.fea)
    prep = remove_rigid_body(x, y, z)
    print("rigid (piston, tilt_x, tilt_y) = %s mm/mm"
          % ["%.3e" % v for v in prep["rigid"]])
    print("surface RMS before=%.6f mm after=%.6f mm (bending retained, D9)"
          % (prep["rms_before_mm"], prep["rms_after_mm"]))
    xa, ya, grid = grid_from_nodes(x, y, prep["surface"], n=args.n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dat = write_grid_sag_dat(out / (Path(args.fea).stem + "_gridsag.dat"),
                             xa, ya, grid)
    print("wrote", dat, "grid", grid.shape,
          "valid cells=%d" % int(np.isfinite(grid).sum()))
    if args.check_only:
        print("check-only: ZOS-API injection/tracing deferred (no license)")
        return 0
    if not (args.zmx and args.zos_dir):
        print("--zmx/--zos-dir required for the licensed run")
        return 2
    result = inject_and_trace(Path(args.zmx), dat, args.surface, args.zos_dir,
                              out / "zernike.txt")
    print("Zernike table:", result["noll"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
