                       
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
   

from pathlib import Path
from typing import Any, Optional, Tuple, List

import argparse
import warnings
import numpy as np
try:
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    from matplotlib.lines import Line2D
except ImportError:
    plt = None
    fm = None
    Line2D = None
from . import transform as Tm                     

FONT_DIR = Path(__file__).resolve().parent / "fonts"
ARIAL_PATH = FONT_DIR / "arial.ttf"
SIMHEI_PATH = FONT_DIR / "simhei.ttf"


def _require_matplotlib() -> None:
                                           
    if plt is None or fm is None or Line2D is None:
        raise ImportError(
            "当前环境未安装 matplotlib。训练流程不需要它，但本文件中的点云可视化功能需要它；"
            "如需运行可视化，请先安装 `matplotlib`。"
        )


def configure_fonts() -> Optional[Path]:
                                           
    _require_matplotlib()
    plt.rcParams["axes.unicode_minus"] = False
    font_stack: List[str] = []
    if ARIAL_PATH.exists():
        fm.fontManager.addfont(str(ARIAL_PATH))
        font_stack.append("Arial")
    else:
        warnings.warn("arial.ttf not found; matplotlib will fall back to default sans-serif.", RuntimeWarning)
    if SIMHEI_PATH.exists():
        fm.fontManager.addfont(str(SIMHEI_PATH))
        font_stack.append("SimHei")
    else:
        warnings.warn(
            "simhei.ttf not found; using system Arial only. Place a Chinese font in util/fonts/ if needed.",
            RuntimeWarning,
        )
    if font_stack:
        plt.rcParams["font.family"] = font_stack
    return SIMHEI_PATH if SIMHEI_PATH.exists() else None


class Compose:
    def __init__(self, ops):
        self.ops = list(ops or [])

    def __call__(self, data: np.ndarray, label: Any):
        for t in self.ops:
            data, label = t(data, label)
        return data, label


def _has_normals(data: np.ndarray) -> bool:
    return isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] >= 6


def _rescale_normals_anisotropic(data: np.ndarray, scales: np.ndarray) -> None:
    if not _has_normals(data):
        return
    inv_scales = (1.0 / scales).astype(np.float32)
    normals = data[:, 3:6] * inv_scales.reshape(1, 3)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    data[:, 3:6] = normals / norms


class RandomRotateZ:
    def __init__(self, angle: Optional[float] = None):
        self.angle = angle

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        ang = np.random.uniform(0.0, 2*np.pi) if self.angle is None else float(self.angle)
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        data[:, :3] = data[:, :3] @ R.T
        if _has_normals(data):
            data[:, 3:6] = data[:, 3:6] @ R.T
        return data, label


class RandomRotatePerturbZ:
    def __init__(self, sigma: float = 0.06, clip: float = 0.18):
        self.sigma = float(sigma)
        self.clip = float(clip)

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        ang = float(np.clip(self.sigma * np.random.randn(), -self.clip, self.clip))
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        data[:, :3] = data[:, :3] @ R.T
        if _has_normals(data):
            data[:, 3:6] = data[:, 3:6] @ R.T
        return data, label


class RandomScale:
    def __init__(self, low: float = 0.9, high: float = 1.1):
        assert high >= low and low > 0
        self.low = float(low)
        self.high = float(high)

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        s = float(np.random.uniform(self.low, self.high))
        data[:, :3] *= s
        return data, label


class RandomAnisotropicScale:
\
\
\
\
       
    def __init__(self, low: float = 0.8, high: float = 1.25):
        assert high >= low and low > 0
        self.low = float(low)
        self.high = float(high)

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        scales = np.random.uniform(self.low, self.high, size=3).astype(np.float32)
        data[:, :3] *= scales.reshape(1, 3)
        _rescale_normals_anisotropic(data, scales)
        return data, label


class RandomTranslate:
    def __init__(self, trans_range: float = 0.2):
        self.r = float(trans_range)

    def __call__(self, data: np.ndarray, label: Any):
        if self.r <= 0 or not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        shift = np.random.uniform(-self.r, self.r, size=(1, 3)).astype(np.float32)
        data[:, :3] += shift
        return data, label


class RandomJitter:
    def __init__(self, sigma: float = 0.01, clip: float = 0.02):
        self.sigma = float(sigma)
        self.clip = float(clip)

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        jitter = np.clip(self.sigma * np.random.randn(data.shape[0], 3), -self.clip, self.clip).astype(np.float32)
        data[:, :3] += jitter
        return data, label


class RandomInputDropout:
\
\
\
\
\
       
    def __init__(self, max_ratio: float = 0.875):
        self.max_ratio = float(max_ratio)

    def __call__(self, data: np.ndarray, label: Any):
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.shape[1] < 3:
            return data, label
        if self.max_ratio <= 0:
            return data, label
        n = data.shape[0]
        dropout_ratio = float(np.random.random()) * self.max_ratio
        if dropout_ratio <= 0:
            return data, label
        drop_idx = np.where(np.random.random((n,)) <= dropout_ratio)[0]
        if drop_idx.size > 0:
            data[drop_idx, :] = data[0, :]               
        return data, label


def load_point_cloud(file_path: Path) -> np.ndarray:
                           
    array = np.loadtxt(file_path, delimiter=",", dtype=np.float32)
    if array.ndim != 2 or array.shape[1] < 3:
        raise ValueError(f"文件 {file_path} 格式异常，需要至少 3 个坐标维度")
    return array


def random_translate_points(points: np.ndarray, translate_range: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
                                  
    shift = rng.uniform(-translate_range, translate_range, size=3).astype(np.float32)
    return points + shift, shift


def _scatter_points(
    ax,
    points: np.ndarray,
    color: Optional[str] = None,
    alpha: float = 0.85,
    size: float = 6,
    cmap: str = "viridis",
    label: Optional[str] = None,
    edgecolors: Optional[str] = None,
):
                        
    kwargs = dict(s=size, alpha=alpha)
    if color is None:
        kwargs.update(c=points[:, 2], cmap=cmap)
    else:
        kwargs.update(color=color)
    if edgecolors is not None:
        kwargs.update(edgecolors=edgecolors, linewidths=0.2)
    scatter = ax.scatter(points[:, 0], points[:, 1], points[:, 2], **kwargs)
    if label is not None:
        scatter.set_label(label)
    return scatter


def _apply_common_axis_settings(
    ax,
    title: str,
    elev: float,
    azim: float,
    bounds_points: np.ndarray,
    show_axes: bool = False,
) -> None:
                               
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)
    if hasattr(ax, "set_box_aspect"):
        bbox = np.ptp(bounds_points, axis=0)
        bbox[bbox == 0] = 1
        ax.set_box_aspect(bbox)
    if show_axes:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            try:
                axis.set_ticklabels([])
                axis.line.set_lw(0.0)
            except AttributeError:
                pass


def plot_point_cloud(
    points: np.ndarray,
    out_path: Path,
    title: str,
    elev: float = 20.0,
    azim: float = -70.0,
    color: Optional[str] = "black",
    figsize: Tuple[float, float] = (7.0, 7.0),
) -> None:
                       
    _require_matplotlib()
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    _scatter_points(ax, points, color=color, edgecolors="white")
    _apply_common_axis_settings(ax, title, elev, azim, points)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_point_cloud_comparison(
    original: np.ndarray,
    transformed: np.ndarray,
    out_path: Path,
    title: str,
    transformed_color: str = "tab:blue",
    overlay_alpha: float = 0.85,
    elev: float = 20.0,
    azim: float = -70.0,
    figsize: Tuple[float, float] = (14.0, 7.5),
) -> None:
                                         
    _require_matplotlib()
    combined = np.vstack([original, transformed])

    fig = plt.figure(figsize=figsize)
    ax_orig = fig.add_subplot(121, projection="3d")
    ax_cmp = fig.add_subplot(122, projection="3d")

    point_size = 5
    _scatter_points(ax_orig, original, color="black", alpha=0.9, size=point_size, edgecolors="white")
    _apply_common_axis_settings(ax_orig, "Original Point Cloud", elev, azim, combined)

    _scatter_points(
        ax_cmp,
        original,
        color="black",
        alpha=overlay_alpha,
        size=point_size,
        label="Original",
        edgecolors="white",
    )
    _scatter_points(
        ax_cmp,
        transformed,
        color=transformed_color,
        alpha=0.9,
        size=point_size,
        label="Augmented",
        edgecolors="white",
    )
    _apply_common_axis_settings(ax_cmp, "Comparison: Original vs Augmented", elev, azim, combined)

    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='None', color='black', markerfacecolor='black',
               markeredgecolor='white', markersize=6, alpha=overlay_alpha, label='Original'),
        Line2D([0], [0], marker='o', linestyle='None', color=transformed_color, markerfacecolor=transformed_color,
               markeredgecolor='white', markersize=6, alpha=0.9, label='Augmented'),
    ]
    ax_cmp.legend(handles=legend_handles, loc="upper right")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def apply_input_dropout_exact(points: np.ndarray, ratio: float, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
                                             
    if ratio <= 0:
        return points.copy(), 0.0
    if ratio >= 1:
        ratio = 1 - 1e-6          
    num_points = points.shape[0]
    drop_count = int(np.round(ratio * num_points))
    drop_count = min(max(drop_count, 0), num_points - 1)
    result = points.copy()
    if drop_count <= 0:
        return result, 0.0
    drop_idx = rng.choice(num_points, size=drop_count, replace=False)
    result[drop_idx, :] = result[0, :]
    actual_ratio = drop_count / num_points
    return result, actual_ratio


def parse_ratio_list(text: str) -> List[float]:
    tokens = [tok.strip() for tok in text.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--dropout-ratios 不能为空")
    ratios = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(f"无法解析丢弃比例：{tok}") from exc
        if val < 0 or val > 1:
            raise ValueError(f"丢弃比例需在 [0,1]，收到 {val}")
        ratios.append(val)
    return ratios


def main():
                    
    parser = argparse.ArgumentParser(description="ModelNet 随机增强可视化（支持 Translate / Jitter / AnisotropicScale / InputDropout）")
    parser.add_argument("--input", type=str, default="data/modelnet40_normal_resampled/bed/bed_0001.txt", help="输入点云文件路径")
    parser.add_argument("--output-dir", type=str, default=None, help="输出图像所在目录（相对当前工作目录）；缺省自动命名")
    parser.add_argument("--num-samples", type=int, default=4, help="生成的随机样本数量（dropout 时忽略）")
    parser.add_argument(
        "--transform",
        type=str,
        default="translate",
        choices=["translate", "jitter", "anisotropic_scale", "dropout"],
        help="随机增强类型",
    )
    parser.add_argument("--translate-range", type=float, default=0.2, help="RandomTranslate 的平移范围")
    parser.add_argument("--jitter-sigma", type=float, default=0.01, help="RandomJitter 的 σ（标准差）")
    parser.add_argument("--jitter-clip", type=float, default=0.02, help="RandomJitter 的 clip（截断半径）")
    parser.add_argument(
        "--anisotropic-low", type=float, default=0.8, help="RandomAnisotropicScale 每轴缩放下界")
    parser.add_argument(
        "--anisotropic-high", type=float, default=1.2, help="RandomAnisotropicScale 每轴缩放上界")
    parser.add_argument("--dropout-ratios", type=str, default="0.5,0.25,0.125,0.0625", help="逗号分隔的 RandomInputDropout 丢弃比例列表")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，便于复现")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"未找到点云文件：{input_path}")

    data = load_point_cloud(input_path)
    coords = data[:, :3]

    output_dir_name = args.output_dir or f"modelnet_random_{args.transform}_vis"
    output_root = Path.cwd() / output_dir_name
    output_root.mkdir(parents=True, exist_ok=True)

    font_path = configure_fonts()
    if font_path is not None:
        print(f"Loaded font: {font_path.name}")

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dropout_ratios: Optional[List[float]] = None
    if args.transform == "dropout":
        dropout_ratios = parse_ratio_list(args.dropout_ratios)
        total_samples = len(dropout_ratios)
    else:
        total_samples = args.num_samples

    print(
        f"Loaded point cloud with {coords.shape[0]} points; writing {total_samples} samples "
        f"to {output_root} (transform={args.transform})."
    )

    plot_point_cloud(coords, output_root / "original.png", title="Original Point Cloud")

    if args.transform == "translate":
        for idx in range(1, args.num_samples + 1):
            translated, shift = random_translate_points(coords, args.translate_range, rng)
            shift_str = ", ".join(f"{v:+.3f}" for v in shift)
            title = f"RandomTranslate #{idx}\nshift=({shift_str})"
            out_path = output_root / f"random_translate_{idx}.png"
            plot_point_cloud_comparison(
                coords,
                translated,
                out_path,
                title=title,
                transformed_color="tab:blue",
            )
            print(f"[{idx}/{args.num_samples}] shift {shift_str} -> {out_path.name}")
    elif args.transform == "jitter":
        jitter_op = Tm.RandomJitter(sigma=args.jitter_sigma, clip=args.jitter_clip)
        for idx in range(1, args.num_samples + 1):
            jittered = coords.copy()
            jittered, _ = jitter_op(jittered, None)
            delta = jittered - coords
            max_abs = np.max(np.abs(delta), axis=0)
            max_abs_str = ", ".join(f"{v:.3f}" for v in max_abs)
            title = (
                f"RandomJitter #{idx}"
                f"\nsigma={args.jitter_sigma:.3f}, clip={args.jitter_clip:.3f}"
                f"\nmax|Δ|=({max_abs_str})"
            )
            out_path = output_root / f"random_jitter_{idx}.png"
            plot_point_cloud_comparison(
                coords,
                jittered,
                out_path,
                title=title,
                transformed_color="red",
            )
            print(f"[{idx}/{args.num_samples}] max|Δ|=({max_abs_str}) -> {out_path.name}")
    elif args.transform == "anisotropic_scale":
        scale_op = Tm.RandomAnisotropicScale(
            scale_low=args.anisotropic_low,
            scale_high=args.anisotropic_high,
        )
        for idx in range(1, args.num_samples + 1):
            scaled = coords.copy()
            scaled, _ = scale_op(scaled, None)
            scales = getattr(scale_op, "last_scales", None)
            if scales is None:
                scales_str = "unknown"
            else:
                scales_str = ", ".join(f"{v:.3f}" for v in scales)
            title = (
                f"RandomAnisotropicScale #{idx}"
                f"\nscale range [{args.anisotropic_low:.2f}, {args.anisotropic_high:.2f}]"
                f"\nscales=({scales_str})"
            )
            out_path = output_root / f"random_anisotropic_scale_{idx}.png"
            plot_point_cloud_comparison(
                coords,
                scaled,
                out_path,
                title=title,
                transformed_color="orange",
                figsize=(16.0, 8.5),
            )
            print(f"[{idx}/{args.num_samples}] scales ({scales_str}) -> {out_path.name}")
    else:
        assert dropout_ratios is not None
        for idx, ratio in enumerate(dropout_ratios, start=1):
            dropout_points, actual = apply_input_dropout_exact(coords, ratio, rng)
            title = (
                f"RandomInputDropout #{idx}"
                f"\nratio={ratio:.4f} (actual={actual:.4f})"
            )
            safe_ratio = str(ratio).replace('.', '_')
            out_path = output_root / f"random_dropout_{safe_ratio}.png"
            plot_point_cloud_comparison(
                coords,
                dropout_points,
                out_path,
                title=title,
                transformed_color="royalblue",
            )
            print(f"[{idx}/{total_samples}] ratio target {ratio:.4f}, actual {actual:.4f} -> {out_path.name}")

    print("完成：图像已写入输出目录。")


if __name__ == "__main__":
    main()
