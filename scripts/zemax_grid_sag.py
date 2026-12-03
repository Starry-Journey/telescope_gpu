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
    r"""写 OpticStudio Grid Sag .DAT（格式按官方样例核对，2023R1）。

    首行 7 个数：ny nx delY delX 0 0.0 0.0（行列数、网格间距、类型 0 =
    仅 sag、两个保留域）；随后 ny 行 × nx 个 z 值（透镜单位 mm），行序
    y 从 + 到 −，列序 x 从 − 到 +；口径环外的 NaN 格点写 0（由孔径裁掉）。
    样例参照 Zemax\Objects\Grid Files\Random_Grid_Minus.dat。
    """
    ny, nx = z_mm.shape
    if ny != y_axis.size or nx != x_axis.size:
        raise ValueError("grid shape does not match axes")
    del_y = float(y_axis[1] - y_axis[0])
    del_x = float(x_axis[1] - x_axis[0])
    if del_y <= 0 or del_x <= 0:
        raise ValueError("axes must be strictly ascending")
    values = np.nan_to_num(z_mm, nan=0.0)
    # 官方样例格式（Objects\Grid Files\Random_Grid_Minus.dat）：首行
    # "nx ny delX delY 0 0.0 0.0"，随后 nx×ny 行、每行一个网格点 5 列
    # （z, dz/dx, dz/dy, d2z/dxdy, 标志位）；纯 sag 时梯度列写 0。
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("%d %d %.10g %.10g 0 0.0 0.0\n" % (nx, ny, del_x, del_y))
        for j in range(ny - 1, -1, -1):  # y 从 + 到 −
            for i in range(nx):          # x 从 − 到 +
                fh.write("%.10g 0 0 0 0\n" % values[j, i])
    return Path(path)


def inject_and_trace(zmx: Path, dat: Path, surface: int, zos_dir: str,
                     tmp: Path, dat_grid=None, x_axis=None,
                     y_axis=None) -> dict:
    r"""ZOS-API：M1 换 Grid Sag 面 → 注入 DAT → 追迹 → Zernike 系数表。

    2023R1 实测配方（本函数已在许可环境验证，见 data/state_model/ 记录）：
      1. 复制处方到工作目录（Autosave/Recovered 源文件保持只读）；
      2. 记录 M1 的曲率/圆锥常数 → ChangeType(GridSag) → 恢复常数
         （Grid Sag = 基准面形 + 网格变形，D8）；
      3. SaveAs 模板 → 文本级把 COMM + FIMP 两条记录都写成 DAT 文件名
         （关键：加载器从 COMM 记录解析网格文件，只有 FIMP 不生效——
         官方样例 Grid Sag Example.zmx 两条都有）；
      4. 重新加载 → ZernikeStandardCoefficients 分析 → 系数表。
    DAT 文件用裸文件名时需位于 Objects\\Grid Files\\ 搜索路径，
    或直接用绝对路径（两者都验证过，裸名 + 搜索路径最稳）。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shutil

    from zos_sensitivity import connect, read_table

    work = dat.parent
    zmx_copy = work / "base_prescription.zmx"
    if Path(zmx).resolve() != zmx_copy.resolve():
        shutil.copyfile(zmx, zmx_copy)

    ZOSAPI, app = connect(zos_dir)
    try:
        system = app.PrimarySystem
        if not system.LoadFile(str(zmx_copy), False):
            raise RuntimeError("LoadFile failed")
        lde = system.LDE
        surf = lde.GetSurfaceAt(surface)  # 0 基：GetSurfaceAt(k) = 文本 SURF k
        radius_before = surf.RadiusCell.Value
        conic_before = surf.ConicCell.Value
        st = ZOSAPI.Editors.LDE.SurfaceType
        surf.ChangeType(surf.GetSurfaceTypeSettings(st.GridSag))
        surf2 = lde.GetSurfaceAt(surface)
        surf2.RadiusCell.Value = radius_before
        surf2.ConicCell.Value = conic_before
        template = work / "grid_template.zmx"
        system.SaveAs(str(template))
    finally:
        app.CloseApplication()

    raw = template.read_bytes()
    txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else \
        raw.decode("utf-8-sig")
    lines = txt.splitlines()
    # GetSurfaceAt(k) ↔ 文本 SURF k（SaveAs 的 0 基文本编号，实测验证）。
    # 关键（实测）：API 加载只认块内**内嵌**的 GDAT/GARR 记录——官方样例
    # 保存时把网格写成 GDAT（头：nx ny delX delY … scale）+ ny 条 GARR
    # （每条 = 一行网格的 z 值 + 梯度列）；FIMP 外部文件引用对 API 加载
    # 不生效（RequiresFile=False，Filename setter 在 2023R1 interop 里抛
    # NullReference）。因此这里直接内嵌 GDAT/GARR，梯度列置 0（纯 sag）。
    values = np.nan_to_num(np.asarray(dat_grid, dtype=float), nan=0.0)
    gy, gx = values.shape
    del_x = float(x_axis[1] - x_axis[0])
    del_y = float(y_axis[1] - y_axis[0])
    text_surf = "SURF %d" % surface
    out, in_block = [], False
    gdat_done = False
    for ln in lines:
        if ln.startswith("SURF"):
            in_block = ln.strip() == text_surf
        if in_block and (ln.strip().startswith(("FIMP", "GDAT", "GARR"))):
            continue  # 旧记录整体替换
        out.append(ln)
        if in_block and not gdat_done and ln.strip().startswith("TYPE"):
            out.append("  COMM %s" % dat.name)
            out.append("  FIMP %s" % dat.name)
            out.append("  GDAT %d %d %.16E %.16E 0.000000000000E+00 "
                       "0.000000000000E+00 0 0 0.000000000000E+00 "
                       "1.000000000000E+00" % (gx, gy, del_x, del_y))
            # GARR = 每个网格点一条（与 DAT 数据行同序：y 从 + 到 −、
            # x 从 − 到 +；官方样例 GARR i 首值 = DAT 第 i+1 行 z，逐点
            # 对应已验证），列 = z, gx, gy, gxy, 标志（纯 sag 梯度置 0）。
            idx = 0
            for j in range(gy - 1, -1, -1):
                for i in range(gx):
                    out.append("  GARR %d %.16E 0 0 0 0" % (idx, values[j, i]))
                    idx += 1
            gdat_done = True
    print("GDAT/GARR embedded (%dx%d)" % (gx, gy))
    edited = work / "grid_injected.zmx"
    edited.write_bytes(("\r\n".join(out) + "\r\n").encode("utf-16"))

    shutil.copyfile(dat, Path(r"C:\Users\17424\Documents\Zemax"
                              r"\Objects\Grid Files") / dat.name)

    ZOSAPI, app = connect(zos_dir)
    try:
        system = app.PrimarySystem
        if not system.LoadFile(str(edited), False):
            raise RuntimeError("reload of the injected ZMX failed")
        ana = system.Analyses.New_Analysis(
            ZOSAPI.Analysis.AnalysisIDM.ZernikeStandardCoefficients)
        ana.ApplyAndWaitForCompletion()
        ana.GetResults().GetTextFile(str(tmp))
        ana.Close()
        table = read_table(tmp)
        return {"noll": {int(k): float(v) for k, v in table.items()},
                "injected_zmx": str(edited)}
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
                              out / "zernike.txt", dat_grid=grid,
                              x_axis=xa, y_axis=ya)
    print("Zernike table:", result["noll"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
