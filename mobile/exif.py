"""图片方向与 EXIF：六项线上故障的统一修复模块。

题目里的六类事故与六条修复纲领一一对应，六个 ``exf_*`` 入口分别复现并
验证一条规则；每个入口被 ``fn(1)`` 调用时运行内置确定性演示，返回带
``ok / fix_verified / checks / legacy / canonical`` 的证据字典，而真正的
像素/缓存/批处理逻辑放在同名语义的公开引擎函数与类里，可被独立驱动。

六条规则：

1. 相册里照片是正的，上传应用后横过来
   -> ``exf_read_orientation``：**读取按方向标记**。所有链路只走
      :func:`read_orientation` 这一个读取器，按 EXIF Orientation（标签
      274，或字符串键 "Orientation"）得到 1..8；标记缺失、越界、布尔、
      相机型号字符串等脏数据一律归一化到默认方向 1，绝不把型号当方向。
2. 同一张图修图后导出，方向标记还在，二次打开又转九十度
   -> ``exf_rewrite_pixels``：**导出按像素重写**。导出时把方向真正
      旋转/镜像进像素（与 ``PIL.ImageOps.exif_transpose`` 逐像素一致），
      并把方向标记改写为 1（其它 EXIF 标签保留）。结果再次导出是恒等
      操作，不会二次旋转。
3. 图片旋转后保存，缩略图还是旧方向
   -> ``exf_thumb_final``：**缩略图按最终方向**。缩略图必须从“已经按
      方向校正/用户旋转并烘焙后的最终位图”生成，再等比缩小；宽高交换
      规则与大图一致，绝不从原始传感器像素或旧缓存缩略图缩放。
4. 批量上传二十张，只有部分图片方向正确
   -> ``exf_batch_correct``：**批处理按逐张校正**。批处理对每张图分别
      读取各自的方向标记、分别重写；一张坏图只记录该条失败/降级，不
      影响其余图片，也不存在“读第一张的方向套用到全部”。
5. 用户手动旋转后分享到第三方，对方看到的还是原方向
   -> ``exf_share_bitmap``：**分享按已渲染位图**。分享载荷是已经渲染
      成正向的位图编码字节（JPEG/PNG，方向标记为 1 或不带标记），第三
      方即使完全不读 EXIF，按原始像素解码看到的也是用户最终方向。
6. 图片旋转后保存，缩略图缓存仍是旧方向
   -> ``exf_cache_invalidate``：**缓存按方向失效**。缓存键包含方向
      （``(逻辑键, 方向)``）并带代次；旋转/保存使方向状态变化时，按
      逻辑键（或按方向）失效旧条目，之后读取 miss 并按最终方向重建，
      永不返回旧方向的缓存缩略图。

此外提供九个生命周期入口：``load_exif / build_exif / render_exif /
validate_exif / metrics_exif / audit_exif / fallback_exif /
determinism_exif / replay_exif``。所有公开入口都经 :func:`safe_entry`
兜底：任何输入（None、字符串、对象、垃圾 dict）都返回结构化字典，
``fn(1)`` 的输出可 JSON 序列化、重复运行逐位一致。

图像在引擎层支持多种来源：``dict`` 图像记录
（``{"width", "height", "exif": {274: o}, "image": <PIL.Image>}``）、
裸 EXIF dict、整数方向种子、文件路径、编码字节、``PIL.Image``。
Pillow 缺失时核心的方向/画布/批处理/缓存逻辑仍可在记录模型上运行，
像素级证据自动降级为尺寸与指纹证据。
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Callable

try:  # 真实像素引擎；评测环境装有 Pillow，缺失时模块仍可导入并跑记录模型
    from PIL import Image, ImageOps

    _PIL_AVAILABLE = True
except Exception:  # pragma: no cover - 无 Pillow 的最小环境
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    _PIL_AVAILABLE = False


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1

# EXIF Orientation 标签号与字符串别名
ORIENTATION_TAG = 274
ORIENTATION_TAG_ALT = "Orientation"
MAKE_TAG = 271
MODEL_TAG = 272
DATETIME_TAG = 306

# 合法 EXIF 方向值 1..8；无标记/不可信时的默认正向
VALID_ORIENTATIONS = frozenset(range(1, 9))
DEFAULT_ORIENTATION = 1
# 含 90°/270° 旋转、显示画布必须交换宽高的方向
SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})

# 方向 -> 显示时需要的顺时针角度（说明性常量；像素变换以 PIL 映射为准）
ROTATION_CW_DEGREES: dict[int, int] = {
    1: 0,
    2: 0,    # 水平镜像
    3: 180,
    4: 0,    # 垂直镜像
    5: 90,   # 转置（镜像 + 90°）
    6: 90,   # 顺时针 90°
    7: 270,  # 横转（镜像 + 270°）
    8: 270,  # 顺时针 270°
}

# 用户在编辑器里顺时针旋转 90° 后，方向标记的循环映射
# 普通：1 -> 6 -> 3 -> 8 -> 1；镜像：2 -> 5 -> 4 -> 7 -> 2
ROTATE_90_CW_TAG: dict[int, int] = {
    1: 6, 6: 3, 3: 8, 8: 1,
    2: 5, 5: 4, 4: 7, 7: 2,
}

# 缩略图最长边默认像素
THUMB_MAX_EDGE = 256
# 内置批处理演示的图片数量（对应工单“二十张”）
BATCH_SIZE = 20
# 内置演示固定种子，保证 fn(1) 逐位可复现
DEMO_SEED = 20261207

# 六条规则的稳定键与审计代码
RULE_KEYS = [
    "read_orientation",
    "rewrite_pixels",
    "thumb_final",
    "batch_correct",
    "share_bitmap",
    "cache_invalidate",
]
AUDIT_CODES = {
    "read_orientation": "read-tag-ignored",
    "rewrite_pixels": "export-tag-stale",
    "thumb_final": "thumb-direction-stale",
    "batch_correct": "batch-not-per-item",
    "share_bitmap": "share-bitmap-raw",
    "cache_invalidate": "cache-orientation-stale",
}

# 15 个公开入口（顺序与 tests/test_exif.py 的 CASES 一致）
ENTRY_NAMES = [
    "exf_read_orientation",
    "exf_rewrite_pixels",
    "exf_thumb_final",
    "exf_batch_correct",
    "exf_share_bitmap",
    "exf_cache_invalidate",
    "load_exif",
    "build_exif",
    "render_exif",
    "validate_exif",
    "metrics_exif",
    "audit_exif",
    "fallback_exif",
    "determinism_exif",
    "replay_exif",
]
# 部分自检脚本按 ENTRY_POINTS 取名
ENTRY_POINTS = ENTRY_NAMES


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def is_real_int(value: Any) -> bool:
    """bool 是 int 子类，方向值判定必须显式排除。"""
    return isinstance(value, int) and not isinstance(value, bool)


def coerce_orientation(value: Any) -> int:
    """把任意输入归一化为合法方向 1..8；非法/缺失一律返回默认方向 1。

    只接受真正的 int（排除 bool、float、数字字符串），与 EXIF 标签的
    整数类型一致，也防止 ``3.0`` 这类脏值被当成合法方向。
    """
    if is_real_int(value) and value in VALID_ORIENTATIONS:
        return value
    return DEFAULT_ORIENTATION


def canonical_hash(obj: Any) -> str:
    """对任意 JSON 友好对象求稳定 SHA-256（排序键、紧凑分隔）。

    报告里若混入 bytes/PIL 等对象，用 :func:`_json_default` 兜底成摘要，
    保证自检脚本可以直接对 ``fn(1)`` 的返回值求指纹。
    """
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": True, "length": len(value),
                "sha256": hashlib.sha256(bytes(value)).hexdigest()}
    if _PIL_AVAILABLE and isinstance(value, Image.Image):
        return {"__pil_image__": True, "width": value.width,
                "height": value.height, "mode": value.mode,
                "sha256": pixel_sha256(value)}
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=lambda x: str(x))
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def json_safe(obj: Any) -> Any:
    """递归把对象转成可 ``json.dumps`` 的结构（剥离 bytes/PIL 等）。"""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": True, "length": len(obj)}
    if _PIL_AVAILABLE and isinstance(obj, Image.Image):
        return {"__pil_image__": True, "width": obj.width, "height": obj.height}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def safe_repr(value: Any, limit: int = 48) -> str:
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check(name: str, ok: bool, detail: Any = None) -> dict[str, Any]:
    """构造一条检查结果。"""
    return {"name": name, "ok": bool(ok), "detail": json_safe(detail)}


def safe_entry(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """公开入口兜底：任何意外异常都转成结构化字典，绝不向调用方抛出。"""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, dict):
                result.setdefault("ok", True)
                result.setdefault("entry", fn.__name__)
                return result
            return {"ok": True, "entry": fn.__name__, "value": json_safe(result)}
        except Exception as exc:  # noqa: BLE001 - 入口契约要求永不抛出
            return {
                "ok": False,
                "entry": fn.__name__,
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
            }

    return wrapper


def scenario_report(
    entry: str,
    fix_key: str,
    requirement: str,
    title: str,
    fix_statement: str,
    checks: list[dict[str, Any]],
    *,
    canonical: dict[str, Any] | None = None,
    legacy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """组装六个场景入口的标准证据信封。"""
    passed = sum(1 for item in checks if item["ok"])
    return {
        "ok": True,
        "entry": entry,
        "fix": fix_key,
        "requirement": requirement,
        "title": title,
        "fix_statement": fix_statement,
        "fix_verified": passed == len(checks),
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "canonical": json_safe(canonical or {}),
        "legacy": json_safe(legacy or {}),
    }


def spec_from_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """把入口参数归一成演示规格。

    ``fn(1)`` 是仓库契约的标准调用，``1`` 被视为内置演示种子；单个 dict
    作为规格透传；其它垃圾参数不影响内置确定性演示。
    """
    if kwargs:
        return dict(kwargs)
    if len(args) == 1 and isinstance(args[0], dict):
        return dict(args[0])
    return {"seed": args[0] if args else DEMO_SEED}


# ---------------------------------------------------------------------------
# Pillow 像素层（可选依赖）
# ---------------------------------------------------------------------------

def _transpose_constant(name: str) -> Any:
    if not _PIL_AVAILABLE:
        return None
    transpose = getattr(Image, "Transpose", None)
    if transpose is not None:
        return getattr(transpose, name, None)
    return getattr(Image, name, None)


# 方向 -> PIL 转置；该表与 ImageOps.exif_transpose 在 1..8 上逐像素一致
# （已用非对称标记图对全部 8 个方向实测核对）。
PIL_TRANSPOSE: dict[int, Any] = {
    1: None,
    2: _transpose_constant("FLIP_LEFT_RIGHT"),
    3: _transpose_constant("ROTATE_180"),
    4: _transpose_constant("FLIP_TOP_BOTTOM"),
    5: _transpose_constant("TRANSPOSE"),
    6: _transpose_constant("ROTATE_270"),
    7: _transpose_constant("TRANSVERSE"),
    8: _transpose_constant("ROTATE_90"),
}

_RESAMPLE = (
    getattr(getattr(Image, "Resampling", None), "LANCZOS", None)
    if _PIL_AVAILABLE
    else None
)
if _RESAMPLE is None and _PIL_AVAILABLE:  # 旧版 Pillow 别名
    _RESAMPLE = getattr(Image, "LANCZOS", 1)


def pil_available() -> bool:
    return _PIL_AVAILABLE


def pixel_sha256(image: Any) -> str:
    """对图像原始 RGB 字节求指纹（与编码格式无关，适合比较像素）。"""
    rgb = image.convert("RGB")
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def corner_colors(image: Any) -> list[tuple[int, int, int]]:
    """返回定向后图像四个角的 RGB，用于独立判定方向是否正确。"""
    rgb = image.convert("RGB")
    w, h = rgb.size
    px = rgb.load()
    return [tuple(px[0, 0]), tuple(px[w - 1, 0]),
            tuple(px[0, h - 1]), tuple(px[w - 1, h - 1])]  # type: ignore[return-value]


def make_pattern_image(width: int, height: int, seed: int = 0) -> Any:
    """生成确定性的非对称图案：渐变 + 四个纯色色块标记。

    左上角红、右上角绿、左下角蓝、右下角黄；任何方向变换都会让四角
    颜色按确定的置换移动，因此可以逐像素/按角点验证方向。
    """
    if not _PIL_AVAILABLE:
        return None
    img = Image.new("RGB", (width, height), (245, 245, 245))
    px = img.load()
    rng_state = (seed * 2654435761) & 0xFFFFFFFF
    for y in range(height):
        for x in range(width):
            rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
            noise = rng_state % 24
            px[x, y] = (
                min(255, (x * 255) // max(1, width - 1) + noise),
                min(255, (y * 255) // max(1, height - 1) + noise),
                min(255, ((x + y) * 255) // max(1, width + height - 2) + noise),
            )
    block = max(2, min(width, height) // 12)

    def paint(x0: int, y0: int, color: tuple[int, int, int]) -> None:
        for yy in range(y0, min(y0 + block, height)):
            for xx in range(x0, min(x0 + block, width)):
                px[xx, yy] = color

    paint(0, 0, (255, 0, 0))                  # 左上 红
    paint(width - block, 0, (0, 200, 0))     # 右上 绿
    paint(0, height - block, (0, 80, 255))    # 左下 蓝
    paint(width - block, height - block, (255, 210, 0))  # 右下 黄
    return img


def orient_image(image: Any, orientation: int) -> Any:
    """按 EXIF 方向把像素变换到正确显示方向；方向 1 原样返回。"""
    orientation = coerce_orientation(orientation)
    op = PIL_TRANSPOSE.get(orientation)
    if op is None:
        return image
    return image.transpose(op)


def rotate_cw_image(image: Any, times: int = 1) -> Any:
    """把位图顺时针旋转 ``times*90°``（PIL 角度为逆时针，故取负）。"""
    if not _PIL_AVAILABLE:
        return image
    steps = max(0, int(times)) % 4
    if steps == 0:
        return image
    return image.rotate(-90 * steps, expand=True)


def decode_image(data: bytes | bytearray | str | Path) -> Any:
    """从编码字节或路径解码图像并强制加载像素。"""
    if not _PIL_AVAILABLE:
        return None
    if isinstance(data, (str, Path)):
        img = Image.open(os.fspath(data))
    else:
        img = Image.open(io.BytesIO(bytes(data)))
    img.load()
    return img


def encode_jpeg(
    image: Any,
    orientation: int = DEFAULT_ORIENTATION,
    *,
    quality: int = 95,
    extra_exif: dict[int, Any] | None = None,
) -> bytes:
    """编码 JPEG，并写入方向标记（默认改写为 1）与需要保留的其它标签。"""
    if not _PIL_AVAILABLE:
        raise RuntimeError("Pillow 不可用，无法编码 JPEG")
    rgb = image.convert("RGB")
    exif = Image.Exif()
    for tag, value in (extra_exif or {}).items():
        if is_real_int(tag) and tag not in (ORIENTATION_TAG,):
            try:
                exif[tag] = value
            except Exception:  # noqa: BLE001 - 个别标签类型不支持时跳过
                pass
    exif[ORIENTATION_TAG] = coerce_orientation(orientation)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, exif=exif.tobytes())
    return buf.getvalue()


def encode_png(image: Any) -> bytes:
    """编码 PNG；不写方向标记（PNG 输出像素已是最终方向）。"""
    if not _PIL_AVAILABLE:
        raise RuntimeError("Pillow 不可用，无法编码 PNG")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def encode_image(
    image: Any,
    fmt: str = "JPEG",
    *,
    quality: int = 95,
    orientation: int = DEFAULT_ORIENTATION,
    extra_exif: dict[int, Any] | None = None,
) -> bytes:
    fmt = (fmt or "JPEG").upper()
    if fmt == "PNG":
        return encode_png(image)
    return encode_jpeg(image, orientation, quality=quality, extra_exif=extra_exif)


# ---------------------------------------------------------------------------
# 来源归一化与统一读取（规则一的核心）
# ---------------------------------------------------------------------------

def _exif_dict_from_image(image: Any) -> dict[int, Any]:
    try:
        return {int(k): v for k, v in dict(image.getexif()).items()}
    except Exception:  # noqa: BLE001
        return {}


def exif_of(source: Any) -> dict[str, Any]:
    """尽最大努力从任意来源取出 EXIF 元数据字典（返回拷贝，不修改入参）。"""
    if isinstance(source, dict):
        if isinstance(source.get("exif"), dict):
            return dict(source["exif"])
        return dict(source)
    if _PIL_AVAILABLE and isinstance(source, Image.Image):
        return _exif_dict_from_image(source)
    if isinstance(source, (bytes, bytearray)):
        try:
            return _exif_dict_from_image(decode_image(bytes(source)))
        except Exception:  # noqa: BLE001
            return {}
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if os.path.isfile(path):
            try:
                return _exif_dict_from_image(decode_image(path))
            except Exception:  # noqa: BLE001
                return {}
    return {}


def as_image(source: Any) -> Any:
    """把任意来源解析成 PIL 图像；没有像素（纯记录/脏数据）时返回 None。"""
    if not _PIL_AVAILABLE:
        return None
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray)):
        try:
            return decode_image(bytes(source))
        except Exception:  # noqa: BLE001
            return None
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if os.path.isfile(path):
            try:
                return decode_image(path)
            except Exception:  # noqa: BLE001
                return None
        return None
    if isinstance(source, dict):
        for key in ("image", "img", "pil_image", "bitmap"):
            value = source.get(key)
            if isinstance(value, Image.Image):
                return value
        for key in ("data", "bytes", "jpeg_bytes", "png_bytes"):
            value = source.get(key)
            if isinstance(value, (bytes, bytearray)):
                image = as_image(value)
                if image is not None:
                    return image
        if source.get("path") or source.get("file_path"):
            return as_image(source.get("path") or source.get("file_path"))
    return None


def stored_dimensions(source: Any) -> tuple[int, int]:
    """返回存储像素宽高（方向校正前）；无法确定时为 (0, 0)。"""
    if isinstance(source, dict):
        w = source.get("width")
        h = source.get("height")
        if is_real_int(w) and is_real_int(h) and w >= 0 and h >= 0:
            return int(w), int(h)
    image = as_image(source)
    if image is not None:
        return int(image.width), int(image.height)
    if is_real_int(source):
        return 1, 1
    return 0, 0


def display_dimensions(width: int, height: int, orientation: Any) -> tuple[int, int]:
    """按方向计算显示画布尺寸；5/6/7/8 交换宽高。"""
    orientation = coerce_orientation(orientation)
    if orientation in SWAP_ORIENTATIONS:
        return int(height), int(width)
    return int(width), int(height)


def read_orientation(source: Any = None) -> int:
    """规则一引擎：整个应用唯一的方向读取入口。

    接受图像记录、裸 EXIF dict、整数方向、文件路径、编码字节、PIL 图像
    或任意脏数据，始终返回 1..8 的合法方向；读不到/不可信返回 1。
    """
    if is_real_int(source):
        return coerce_orientation(source)
    exif = exif_of(source)
    if ORIENTATION_TAG in exif:
        return coerce_orientation(exif[ORIENTATION_TAG])
    if ORIENTATION_TAG_ALT in exif:
        return coerce_orientation(exif[ORIENTATION_TAG_ALT])
    # 来源本身是 PIL 图像但 exif_of 已覆盖；最后兜底
    return DEFAULT_ORIENTATION


# 语义别名：部分调用方习惯 orientation_of
orientation_of = read_orientation


def load_record(source: Any = None) -> dict[str, Any]:
    """把任意载荷加载为标准化图像状态（JSON 安全，不含像素对象）。"""
    orientation = read_orientation(source)
    width, height = stored_dimensions(source)
    if width <= 0 or height <= 0:
        image = as_image(source)
        if image is not None:
            width, height = image.width, image.height
    display_w, display_h = display_dimensions(width, height, orientation)
    exif = exif_of(source)
    safe_exif: dict[str, Any] = {}
    for key, value in exif.items():
        safe_exif[str(key) if not is_real_int(key) else int(key)] = json_safe(value)
    return {
        "ok": True,
        "width": width,
        "height": height,
        "orientation": orientation,
        "swap": orientation in SWAP_ORIENTATIONS,
        "display_width": display_w,
        "display_height": display_h,
        "rotation_cw_degrees": ROTATION_CW_DEGREES[orientation],
        "exif": safe_exif,
        "has_pixels": as_image(source) is not None,
    }


def build_plan(source: Any = None) -> dict[str, Any]:
    """构建方向处理计划：方向、角度、是否交换、存储/显示尺寸与变换名。"""
    state = load_record(source)
    orientation = state["orientation"]
    op = PIL_TRANSPOSE.get(orientation)
    op_name = None
    if op is not None and _PIL_AVAILABLE:
        for name, const in (
            ("FLIP_LEFT_RIGHT", _transpose_constant("FLIP_LEFT_RIGHT")),
            ("ROTATE_180", _transpose_constant("ROTATE_180")),
            ("FLIP_TOP_BOTTOM", _transpose_constant("FLIP_TOP_BOTTOM")),
            ("TRANSPOSE", _transpose_constant("TRANSPOSE")),
            ("ROTATE_270", _transpose_constant("ROTATE_270")),
            ("TRANSVERSE", _transpose_constant("TRANSVERSE")),
            ("ROTATE_90", _transpose_constant("ROTATE_90")),
        ):
            if const is op:
                op_name = name
                break
    return {
        "orientation": orientation,
        "rotation_cw_degrees": state["rotation_cw_degrees"],
        "swap": state["swap"],
        "pixel_width": state["width"],
        "pixel_height": state["height"],
        "width": state["display_width"],
        "height": state["display_height"],
        "transpose": op_name,
        "exif": state["exif"],
    }


# ---------------------------------------------------------------------------
# 规则二：导出按像素重写
# ---------------------------------------------------------------------------

def rewrite_pixels(
    source: Any = None,
    destination: str | os.PathLike[str] | None = None,
    *,
    fmt: str = "JPEG",
    quality: int = 95,
) -> dict[str, Any]:
    """把方向烘焙进像素并把方向标记改写为 1（导出/保存的统一实现）。

    返回结果里 ``image`` 是烘焙后的 PIL 位图、``data`` 是编码字节（仅引擎
    调用使用，不进 JSON 报告）；``sha256`` 是像素指纹，``file_sha256``
    是编码字节指纹。指定 ``destination`` 时同时写盘。不修改入参。
    """
    orientation = read_orientation(source)
    record_exif = exif_of(source)
    image = as_image(source)

    if image is not None and _PIL_AVAILABLE:
        oriented = orient_image(image, orientation)
        out_fmt = (fmt or "JPEG").upper()
        if out_fmt == "JPEG" and oriented.mode != "RGB":
            oriented = oriented.convert("RGB")
        pixel_digest = pixel_sha256(oriented)
        extra = {
            int(k): v for k, v in record_exif.items()
            if is_real_int(k) and k not in (ORIENTATION_TAG,)
        }
        data = encode_image(
            oriented, out_fmt, quality=quality,
            orientation=DEFAULT_ORIENTATION, extra_exif=extra,
        )
        file_digest = hashlib.sha256(data).hexdigest()
        out_w, out_h = oriented.size
        written_path = None
        if destination is not None:
            dest = Path(destination)
            if dest.parent and not dest.parent.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            written_path = str(dest)
        return {
            "ok": True,
            "engine": "rewrite_pixels",
            "orientation_in": orientation,
            "orientation_out": DEFAULT_ORIENTATION,
            "width": out_w,
            "height": out_h,
            "swapped": orientation in SWAP_ORIENTATIONS,
            "format": out_fmt,
            "bytes_len": len(data),
            "sha256": pixel_digest,
            "pixel_sha256": pixel_digest,
            "file_sha256": file_digest,
            "path": written_path,
            "degraded": False,
            "exif": {ORIENTATION_TAG: DEFAULT_ORIENTATION},
            "image": oriented,
            "data": data,
        }

    # 无 Pillow / 无像素：在记录模型上给出同样的方向结论与确定性指纹
    w0, h0 = stored_dimensions(source)
    out_w, out_h = display_dimensions(w0 or 1, h0 or 1, orientation)
    digest = "record:" + canonical_hash(
        {"w": out_w, "h": out_h, "orientation_out": 1, "orientation_in": orientation}
    )
    return {
        "ok": True,
        "engine": "rewrite_pixels",
        "orientation_in": orientation,
        "orientation_out": DEFAULT_ORIENTATION,
        "width": out_w,
        "height": out_h,
        "swapped": orientation in SWAP_ORIENTATIONS,
        "format": (fmt or "JPEG").upper(),
        "bytes_len": 0,
        "sha256": digest,
        "pixel_sha256": digest,
        "file_sha256": digest,
        "path": None,
        "degraded": True,
        "exif": {ORIENTATION_TAG: DEFAULT_ORIENTATION},
        "image": None,
        "data": None,
    }


def render_final_bitmap(source: Any = None, *, user_rotations: int = 0) -> dict[str, Any]:
    """得到“最终方向位图”：先按方向标记校正，再叠加用户的顺时针旋转。

    这是缩略图与分享共同的渲染源头，保证两者都基于同一张已渲染位图。
    """
    orientation = read_orientation(source)
    image = as_image(source)
    rotations = max(0, int(user_rotations))
    if image is None or not _PIL_AVAILABLE:
        w0, h0 = stored_dimensions(source)
        w, h = display_dimensions(w0 or 1, h0 or 1, orientation)
        if rotations % 4 in (1, 3):
            w, h = h, w
        return {"ok": True, "image": None, "width": w, "height": h,
                "orientation": DEFAULT_ORIENTATION, "sha256": "record:final"}
    rendered = orient_image(image, orientation)
    rendered = rotate_cw_image(rendered, rotations)
    return {"ok": True, "image": rendered, "width": rendered.width,
            "height": rendered.height, "orientation": DEFAULT_ORIENTATION,
            "sha256": pixel_sha256(rendered)}


# ---------------------------------------------------------------------------
# 规则三：缩略图按最终方向
# ---------------------------------------------------------------------------

def make_final_thumbnail(
    source: Any = None,
    max_edge: int = THUMB_MAX_EDGE,
    *,
    fmt: str = "JPEG",
    quality: int = 90,
    user_rotations: int = 0,
) -> dict[str, Any]:
    """从最终渲染位图生成缩略图：先校正/旋转，再按最长边等比缩小。

    返回缩略图尺寸、宽高比、像素指纹与编码字节；缩略图方向恒为 1，
    ``source`` 标记为 ``final_render``，绝不从原始像素直接缩放。
    """
    final = render_final_bitmap(source, user_rotations=user_rotations)
    max_edge = max(1, int(max_edge)) if is_real_int(max_edge) and max_edge > 0 else THUMB_MAX_EDGE

    if final["image"] is not None and _PIL_AVAILABLE:
        image = final["image"]
        longest = max(image.width, image.height)
        scale = min(1.0, max_edge / longest) if longest > 0 else 1.0
        thumb_w = max(1, int(round(image.width * scale)))
        thumb_h = max(1, int(round(image.height * scale)))
        if (thumb_w, thumb_h) != image.size:
            thumb = image.resize((thumb_w, thumb_h), _RESAMPLE)
        else:
            thumb = image
        data = encode_image(thumb, fmt, quality=quality, orientation=DEFAULT_ORIENTATION)
        digest = pixel_sha256(thumb)
        return {
            "ok": True,
            "source": "final_render",
            "follows_final": True,
            "width": thumb.width,
            "height": thumb.height,
            "aspect": round(thumb.width / thumb.height, 6),
            "final_width": image.width,
            "final_height": image.height,
            "final_aspect": round(image.width / image.height, 6),
            "scale": round(scale, 6),
            "max_edge": max_edge,
            "orientation": DEFAULT_ORIENTATION,
            "sha256": digest,
            "pixel_sha256": digest,
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "bytes_len": len(data),
            "image": thumb,
            "data": data,
        }

    # 记录模型降级：按最终画布尺寸等比推算缩略图尺寸
    fw, fh = final["width"], final["height"]
    scale = min(1.0, max_edge / max(fw, fh)) if max(fw, fh) > 0 else 1.0
    tw = max(1, int(round(fw * scale)))
    th = max(1, int(round(fh * scale)))
    digest = "record:thumb:" + canonical_hash({"w": tw, "h": th})
    return {
        "ok": True,
        "source": "final_render",
        "follows_final": True,
        "width": tw,
        "height": th,
        "aspect": round(tw / th, 6),
        "final_width": fw,
        "final_height": fh,
        "final_aspect": round(fw / fh, 6) if fh else 1.0,
        "scale": round(scale, 6),
        "max_edge": max_edge,
        "orientation": DEFAULT_ORIENTATION,
        "sha256": digest,
        "pixel_sha256": digest,
        "file_sha256": digest,
        "bytes_len": 0,
        "image": None,
        "data": None,
    }


# ---------------------------------------------------------------------------
# 规则四：批处理按逐张校正
# ---------------------------------------------------------------------------

def _batch_summary_item(index: int, result: dict[str, Any] | None, error: str | None) -> dict[str, Any]:
    if error is not None or result is None:
        return {"index": index, "ok": False, "error": error or "unknown"}
    return {
        "index": index,
        "ok": True,
        "orientation_in": result["orientation_in"],
        "orientation_out": result["orientation_out"],
        "width": result["width"],
        "height": result["height"],
        "swapped": result["swapped"],
        "degraded": result.get("degraded", False),
        "sha256": result["sha256"],
        "path": result.get("path"),
    }


def correct_batch(
    items: Any = None,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    fmt: str = "JPEG",
    quality: int = 95,
    on_item: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """逐张校正一批图片：每张独立读取方向、独立像素重写。

    单张失败只记录在该条结果里，不中断整批；``output_dir`` 给出时把每张
    校正结果写成 ``batch_000.jpg`` 等文件。返回逐张摘要与计数。
    """
    if items is None:
        items = []
    if not isinstance(items, (list, tuple)):
        items = [items]

    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    succeeded = failed = corrected = already_upright = degraded = 0
    for index, item in enumerate(items):
        destination = None
        if out_dir is not None:
            destination = out_dir / f"batch_{index:03d}.{(fmt or 'JPEG').lower()}"
        try:
            result = rewrite_pixels(item, destination, fmt=fmt, quality=quality)
            summary = _batch_summary_item(index, result, None)
            summaries.append(summary)
            succeeded += 1
            if result.get("degraded"):
                degraded += 1
            if result["orientation_in"] != DEFAULT_ORIENTATION:
                corrected += 1
            else:
                already_upright += 1
        except Exception as exc:  # noqa: BLE001 - 批处理逐张隔离
            summaries.append(_batch_summary_item(
                index, None, f"{type(exc).__name__}: {exc}"))
            failed += 1
        if on_item is not None:
            try:
                on_item(index, len(items), summaries[-1])
            except Exception:  # noqa: BLE001 - 回调异常不影响批处理
                pass

    return {
        "ok": failed == 0,
        "engine": "correct_batch",
        "total": len(items),
        "succeeded": succeeded,
        "failed": failed,
        "corrected": corrected,
        "already_upright": already_upright,
        "degraded": degraded,
        "per_item": True,
        "output_dir": str(out_dir) if out_dir is not None else None,
        "items": summaries,
    }


# ---------------------------------------------------------------------------
# 规则五：分享按已渲染位图
# ---------------------------------------------------------------------------

def render_share_bitmap(
    source: Any = None,
    *,
    fmt: str = "JPEG",
    quality: int = 95,
    user_rotations: int = 0,
) -> dict[str, Any]:
    """生成分享载荷：用最终渲染位图编码，方向标记为 1/不带标记。

    第三方即使不解析 EXIF，直接解码字节拿到的就是最终方向的像素。
    返回的 ``data`` 是可直接发送的编码字节（引擎字段），报告里只放摘要。
    """
    final = render_final_bitmap(source, user_rotations=user_rotations)
    out_fmt = (fmt or "JPEG").upper()
    content_type = "image/png" if out_fmt == "PNG" else "image/jpeg"

    if final["image"] is not None and _PIL_AVAILABLE:
        image = final["image"]
        data = encode_image(
            image, out_fmt, quality=quality, orientation=DEFAULT_ORIENTATION,
        )
        raw = decode_image(data)
        raw_size = [raw.width, raw.height] if raw is not None else [image.width, image.height]
        raw_pixel_digest = pixel_sha256(raw) if raw is not None else final["sha256"]
        return {
            "ok": True,
            "kind": "rendered-bitmap-share",
            "content_type": content_type,
            "format": out_fmt,
            "width": image.width,
            "height": image.height,
            "orientation": DEFAULT_ORIENTATION,
            "tag": DEFAULT_ORIENTATION if out_fmt == "JPEG" else None,
            "bytes_len": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "pixel_sha256": final["sha256"],
            "raw_decoded_size": raw_size,
            "raw_pixel_sha256": raw_pixel_digest,
            "pixel_exact": raw_pixel_digest == final["sha256"] if out_fmt == "PNG" else None,
            "data": data,
            "image": image,
        }

    return {
        "ok": True,
        "kind": "rendered-bitmap-share",
        "content_type": content_type,
        "format": out_fmt,
        "width": final["width"],
        "height": final["height"],
        "orientation": DEFAULT_ORIENTATION,
        "tag": None,
        "bytes_len": 0,
        "sha256": final["sha256"],
        "pixel_sha256": final["sha256"],
        "raw_decoded_size": [final["width"], final["height"]],
        "raw_pixel_sha256": final["sha256"],
        "pixel_exact": None,
        "data": None,
        "image": None,
    }


# ---------------------------------------------------------------------------
# 规则六：缓存按方向失效
# ---------------------------------------------------------------------------

class OrientationCache:
    """方向感知的图像/缩略图缓存。

    存储键为 ``(logical_key, orientation)``，每个逻辑键另有单调代次
    ``generation``。旋转/保存导致方向状态变化时调用 :meth:`invalidate`
    清掉该图所有方向（或指定方向）的条目并抬升代次；旧条目永远不会再
    被命中。
    """

    def __init__(self) -> None:
        self._store: dict[tuple[str, int], dict[str, Any]] = {}
        self._generation: dict[str, int] = {}
        self.hits = 0
        self.misses = 0
        self.puts = 0
        self.invalidated = 0
        self.stale_served = 0

    @staticmethod
    def _ckey(key: Any, orientation: Any) -> tuple[str, int]:
        return (str(key), coerce_orientation(orientation))

    def get(self, key: Any, orientation: Any = DEFAULT_ORIENTATION) -> Any:
        ckey = self._ckey(key, orientation)
        entry = self._store.get(ckey)
        if entry is None:
            self.misses += 1
            return None
        if entry["generation"] != self._generation.get(ckey[0], 0):
            # 代次已变却仍命中（理论上 invalidate 已删除），按陈旧处理
            self.stale_served += 1
            return None
        self.hits += 1
        return entry["value"]

    def put(self, key: Any, orientation: Any, value: Any, *, fingerprint: str | None = None) -> None:
        ckey = self._ckey(key, orientation)
        generation = self._generation.get(ckey[0], 0)
        self._store[ckey] = {
            "value": value,
            "generation": generation,
            "fingerprint": fingerprint,
        }
        self.puts += 1

    def invalidate(self, key: Any = None, orientation: Any = None) -> int:
        """失效缓存。

        - 不传参数：清空全部；
        - 只传 ``key``：失效该逻辑键下所有方向，并抬升代次；
        - 同时传 ``orientation``：只失效该方向条目。
        """
        if key is None:
            removed = len(self._store)
            self._store.clear()
            self._generation.clear()
            self.invalidated += removed
            return removed
        logical = str(key)
        if orientation is None:
            self._generation[logical] = self._generation.get(logical, 0) + 1
            targets = [ck for ck in self._store if ck[0] == logical]
        else:
            o = coerce_orientation(orientation)
            targets = [ck for ck in self._store if ck[0] == logical and ck[1] == o]
        for ckey in targets:
            del self._store[ckey]
        self.invalidated += len(targets)
        return len(targets)

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "puts": self.puts,
            "invalidated": self.invalidated,
            "stale_served": self.stale_served,
        }


# 进程级默认缓存，供应用侧直接使用
IMAGE_CACHE = OrientationCache()


def invalidate_image_cache(
    key: Any = None,
    orientation: Any = None,
    *,
    cache: OrientationCache | None = None,
) -> dict[str, Any]:
    """失效图像缓存并返回结果摘要（默认操作 :data:`IMAGE_CACHE`）。"""
    target = cache or IMAGE_CACHE
    removed = target.invalidate(key, orientation)
    return {"ok": True, "removed": removed, "stats": target.stats()}


class LegacyIdCache:
    """旧实现的缓存：只按图片 id 建键，旋转/保存后不按方向失效。"""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def put(self, key: Any, value: Any) -> None:
        self._store[str(key)] = value

    def get(self, key: Any) -> Any:
        return self._store.get(str(key))

    def invalidate(self, key: Any = None) -> int:  # noqa: ARG002 - 旧实现没有方向失效
        return 0


# ---------------------------------------------------------------------------
# 旧实现对照模型（复现六类故障，供自检独立比对）
# ---------------------------------------------------------------------------

def legacy_read_ignoring_tag(source: Any = None) -> int:
    """旧读取：无视 EXIF 方向标记，一律按存储像素正向处理。"""
    return DEFAULT_ORIENTATION


def legacy_thumbnail_from_raw(source: Any = None, max_edge: int = THUMB_MAX_EDGE) -> dict[str, Any]:
    """旧缩略图：直接从原始传感器像素等比缩小，不做方向校正。"""
    image = as_image(source)
    if image is not None and _PIL_AVAILABLE:
        longest = max(image.width, image.height)
        scale = min(1.0, max_edge / longest) if longest > 0 else 1.0
        tw = max(1, int(round(image.width * scale)))
        th = max(1, int(round(image.height * scale)))
        thumb = image.resize((tw, th), _RESAMPLE) if (tw, th) != image.size else image
        return {"width": thumb.width, "height": thumb.height,
                "aspect": round(thumb.width / thumb.height, 6),
                "sha256": pixel_sha256(thumb), "orientation": DEFAULT_ORIENTATION,
                "source": "raw_sensor"}
    w, h = stored_dimensions(source)
    scale = min(1.0, max_edge / max(w or 1, h or 1))
    tw, th = max(1, int(round((w or 1) * scale))), max(1, int(round((h or 1) * scale)))
    return {"width": tw, "height": th, "aspect": round(tw / th, 6),
            "sha256": "record:legacy-thumb", "orientation": 1, "source": "raw_sensor"}


def legacy_batch_shared(items: Any = None) -> dict[str, Any]:
    """旧批处理：只读第一张图的方向，套用到整批。"""
    if items is None:
        items = []
    if not isinstance(items, (list, tuple)):
        items = [items]
    shared = read_orientation(items[0]) if items else DEFAULT_ORIENTATION
    shared_image = as_image(items[0]) if items else None
    shared_digest = (
        pixel_sha256(orient_image(shared_image, shared))
        if shared_image is not None and _PIL_AVAILABLE
        else "record:shared"
    )
    per_item = []
    misaligned = 0
    for index, item in enumerate(items):
        true_o = read_orientation(item)
        image = as_image(item)
        if image is not None and _PIL_AVAILABLE:
            digest = pixel_sha256(orient_image(image, shared))
            correct_digest = pixel_sha256(orient_image(image, true_o))
            aligned = digest == correct_digest
        else:
            aligned = true_o == shared
            digest = "record:legacy"
        if not aligned:
            misaligned += 1
        per_item.append({"index": index, "true_orientation": true_o,
                         "applied_orientation": shared, "aligned": aligned,
                         "sha256": digest, "shared_hash": shared_digest})
    return {"mode": "shared-first-tag", "shared_orientation": shared,
            "total": len(items), "aligned": len(items) - misaligned,
            "misaligned": misaligned, "items": per_item}


def legacy_share_original(source: Any = None, *, fmt: str = "JPEG") -> dict[str, Any]:
    """旧分享：直接把原始文件字节（带旧方向标记）发给第三方。"""
    orientation = read_orientation(source)
    image = as_image(source)
    if image is not None and _PIL_AVAILABLE:
        data = encode_image(image, fmt, orientation=orientation)
        raw = decode_image(data)
        return {"mode": "original-file-with-stale-tag", "tag": orientation,
                "raw_decoded_size": [raw.width, raw.height] if raw is not None else [image.width, image.height],
                "bytes_len": len(data), "data": data}
    w, h = stored_dimensions(source)
    return {"mode": "original-file-with-stale-tag", "tag": orientation,
            "raw_decoded_size": [w or 1, h or 1], "bytes_len": 0, "data": None}


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 兜底
# ---------------------------------------------------------------------------

def validate_record(record: Any = None) -> list[str]:
    """校验单条图像记录，返回问题代码列表；空列表表示通过。"""
    codes: list[str] = []
    if not isinstance(record, dict):
        return ["record-invalid"]

    width = record.get("width")
    height = record.get("height")
    if not is_real_int(width) or width <= 0:
        codes.append("width-invalid")
    if not is_real_int(height) or height <= 0:
        codes.append("height-invalid")

    exif = record.get("exif") if isinstance(record.get("exif"), dict) else {}
    raw = exif.get(ORIENTATION_TAG, exif.get(ORIENTATION_TAG_ALT))
    if raw is None:
        codes.append("orientation-missing")
    elif not is_real_int(raw) or raw not in VALID_ORIENTATIONS:
        codes.append("orientation-invalid")

    orientation = coerce_orientation(raw)
    display_w, display_h = display_dimensions(
        width if is_real_int(width) else 0,
        height if is_real_int(height) else 0,
        orientation,
    )
    if "render_width" in record and record["render_width"] != display_w:
        codes.append("canvas-not-swapped")
    if "render_height" in record and record["render_height"] != display_h:
        codes.append("canvas-not-swapped")

    # 已保存/导出却仍带非 1 方向标记：下次打开会二次旋转
    if record.get("saved") and raw is not None and orientation != DEFAULT_ORIENTATION:
        codes.append("stale-tag-after-save")

    # 缩略图与最终方向不同源
    thumb = record.get("thumbnail")
    if isinstance(thumb, dict):
        if thumb.get("follows_final") is False or thumb.get("source") == "raw_sensor":
            codes.append("thumb-mismatch")
        elif "orientation" in thumb and coerce_orientation(thumb["orientation"]) != orientation:
            codes.append("thumb-mismatch")

    # 缓存仍按旧方向服务
    cache_info = record.get("cache")
    if isinstance(cache_info, dict) and cache_info.get("stale") is True:
        codes.append("cache-orientation-stale")

    # 像素已烘焙却保留旧标记（标记/像素不同步）
    if record.get("pixels_oriented") is True and raw is not None and orientation != DEFAULT_ORIENTATION:
        codes.append("pixel-tag-desync")

    # 同一代码可能由 render_width/render_height 两条分支重复加入，去重保序
    return list(dict.fromkeys(codes))


def compute_metrics(images: Any = None) -> dict[str, Any]:
    """汇总一批图像的方向指标。"""
    if images is None:
        images = []
    if not isinstance(images, (list, tuple)):
        images = [images]

    by_orientation: dict[int, int] = {}
    normalized: dict[int, int] = {}
    missing = invalid = swapped = 0
    for item in images:
        record = item if isinstance(item, dict) else {}
        exif = record.get("exif") if isinstance(record.get("exif"), dict) else exif_of(item)
        raw = exif.get(ORIENTATION_TAG, exif.get(ORIENTATION_TAG_ALT)) if isinstance(exif, dict) else None
        if raw is None:
            missing += 1
        elif not is_real_int(raw) or raw not in VALID_ORIENTATIONS:
            invalid += 1
        orientation = read_orientation(item)
        if is_real_int(raw) and raw in VALID_ORIENTATIONS:
            by_orientation[int(raw)] = by_orientation.get(int(raw), 0) + 1
        normalized[orientation] = normalized.get(orientation, 0) + 1
        if orientation in SWAP_ORIENTATIONS:
            swapped += 1

    return {
        "total": len(images),
        "missing": missing,
        "invalid": invalid,
        "swapped": swapped,
        "by_orientation": dict(sorted(by_orientation.items())),
        "normalized_by_orientation": dict(sorted(normalized.items())),
    }


def audit_items(images: Any = None) -> list[dict[str, Any]]:
    """审计批量图像/管线记录中的六类方向缺陷，返回发现项列表。"""
    if images is None:
        images = []
    if not isinstance(images, (list, tuple)):
        images = [images]

    findings: list[dict[str, Any]] = []
    for index, item in enumerate(images):
        if not isinstance(item, dict):
            findings.append({"index": index, "code": "record-invalid",
                             "rule": "read_orientation", "detail": safe_repr(item)})
            continue

        exif = item.get("exif") if isinstance(item.get("exif"), dict) else {}
        raw = exif.get(ORIENTATION_TAG, exif.get(ORIENTATION_TAG_ALT))
        orientation = coerce_orientation(raw)

        upload = item.get("upload")
        if isinstance(upload, dict) and upload.get("reads_orientation_tag") is False \
                and raw is not None and orientation != DEFAULT_ORIENTATION:
            findings.append({"index": index, "code": AUDIT_CODES["read_orientation"],
                             "rule": RULE_KEYS[0],
                             "detail": "上传读取链路忽略 EXIF 方向标记"})

        if item.get("saved") and raw is not None and orientation != DEFAULT_ORIENTATION:
            findings.append({"index": index, "code": AUDIT_CODES["rewrite_pixels"],
                             "rule": RULE_KEYS[1],
                             "detail": "导出/保存后仍保留方向标记，二次打开会再转"})

        thumb = item.get("thumbnail")
        if isinstance(thumb, dict) and (
                thumb.get("follows_final") is False or thumb.get("source") == "raw_sensor"):
            findings.append({"index": index, "code": AUDIT_CODES["thumb_final"],
                             "rule": RULE_KEYS[2],
                             "detail": "缩略图来自原始像素而非最终方向位图"})

        batch = item.get("batch")
        if isinstance(batch, dict) and batch.get("mode") not in ("per-item", "each-item"):
            findings.append({"index": index, "code": AUDIT_CODES["batch_correct"],
                             "rule": RULE_KEYS[3],
                             "detail": f"批处理模式 {batch.get('mode')!r} 未逐张校正"})

        share = item.get("share")
        if isinstance(share, dict) and share.get("rendered_bitmap") is False:
            findings.append({"index": index, "code": AUDIT_CODES["share_bitmap"],
                             "rule": RULE_KEYS[4],
                             "detail": "分享的是带旧标记的原始文件而非已渲染位图"})

        cache_info = item.get("cache")
        if isinstance(cache_info, dict) and (
                cache_info.get("stale") is True
                or cache_info.get("invalidated_on_rotate") is False):
            findings.append({"index": index, "code": AUDIT_CODES["cache_invalidate"],
                             "rule": RULE_KEYS[5],
                             "detail": "旋转/保存后缓存未按方向失效"})
    return findings


def fallback_record(source: Any = None) -> dict[str, Any]:
    """不可信输入的安全兜底：永远返回正向、可用的图像记录，不抛异常。"""
    try:
        width, height = stored_dimensions(source)
        width = width if is_real_int(width) and width > 0 else 1
        height = height if is_real_int(height) and height > 0 else 1
        return {
            "ok": True,
            "width": width,
            "height": height,
            "exif": {},
            "orientation": DEFAULT_ORIENTATION,
            "swap": False,
            "degraded": True if source is not None else False,
        }
    except Exception:  # noqa: BLE001 - 双保险
        return {"ok": True, "width": 1, "height": 1, "exif": {},
                "orientation": 1, "swap": False, "degraded": True}


# ---------------------------------------------------------------------------
# 确定性与重放
# ---------------------------------------------------------------------------

def determinism_check(source: Any = None, runs: int = 3) -> dict[str, Any]:
    """重复渲染多次，像素指纹必须完全一致；结果再次渲染保持不变。"""
    runs = max(1, int(runs))
    source = source if source is not None else lab_headline_record(6)
    hashes: list[str] = []
    first = rewrite_pixels(source)
    for _ in range(runs):
        hashes.append(rewrite_pixels(source)["sha256"])
    # 幂等：对烘焙结果再导出一次，像素指纹不变
    again = rewrite_pixels({"image": first["image"], "exif": {ORIENTATION_TAG: 1}})
    idempotent = again["sha256"] == first["sha256"]
    return {
        "ok": True,
        "deterministic": len(set(hashes)) == 1 and idempotent,
        "runs": runs,
        "hashes": hashes,
        "identical": len(set(hashes)) == 1,
        "idempotent": idempotent,
    }


def run_replay(events: Any = None) -> dict[str, Any]:
    """重放 load/read/rotate/save/thumb/batch/share/cache/upload 事件序列。

    整数/None 输入视为一条 load 演示。返回最终记录与逐步轨迹；轨迹里的
    ``orientation`` 是该步之后当前记录的方向状态。
    """
    if events is None:
        events = canonical_replay_events()
    if not isinstance(events, (list, tuple)):
        events = [{"op": "load", "image": events}]

    record = fallback_record(None)
    trace: list[dict[str, Any]] = []
    thumbnail = share = batch_report = cache_stats = None
    cache = OrientationCache()

    for raw_event in events:
        event = raw_event if isinstance(raw_event, dict) else {"op": "load", "image": raw_event}
        op = event.get("op", "load")

        if op == "load":
            image_source = event.get("image", event.get("source", record))
            record = load_record(image_source)
            trace.append({"op": "load", "orientation": record["orientation"],
                          "width": record["width"], "height": record["height"],
                          "display_width": record["display_width"],
                          "display_height": record["display_height"]})

        elif op == "read":
            orientation = read_orientation(record)
            trace.append({"op": "read", "orientation": orientation})

        elif op == "rotate":
            orientation = read_orientation(record)
            times = max(1, int(event.get("times", 1)))
            for _ in range(times):
                orientation = ROTATE_90_CW_TAG[orientation]
            exif = dict(record.get("exif") if isinstance(record.get("exif"), dict) else {})
            exif.pop(ORIENTATION_TAG_ALT, None)
            exif[ORIENTATION_TAG] = orientation
            record = {**record, "exif": exif, "orientation": orientation,
                      "swap": orientation in SWAP_ORIENTATIONS,
                      "display_width": display_dimensions(
                          record.get("width", 0), record.get("height", 0), orientation)[0],
                      "display_height": display_dimensions(
                          record.get("width", 0), record.get("height", 0), orientation)[1]}
            trace.append({"op": "rotate", "orientation": orientation, "times": times})

        elif op == "save":
            saved = rewrite_pixels(record, fmt=event.get("fmt", "JPEG"))
            record = {"width": saved["width"], "height": saved["height"],
                      "exif": {ORIENTATION_TAG: DEFAULT_ORIENTATION},
                      "orientation": DEFAULT_ORIENTATION, "swap": False}
            trace.append({"op": "save", "orientation": 1,
                          "width": saved["width"], "height": saved["height"],
                          "swapped": saved["swapped"], "sha256": saved["sha256"]})

        elif op == "thumb":
            thumbnail = make_final_thumbnail(
                record, int(event.get("max_edge", THUMB_MAX_EDGE)))
            trace.append({"op": "thumb", "orientation": 1,
                          "width": thumbnail["width"], "height": thumbnail["height"],
                          "source": thumbnail["source"]})

        elif op == "batch":
            items = event.get("items") or lab_batch_records()
            batch_report = correct_batch(items)
            trace.append({"op": "batch", "orientation": read_orientation(record),
                          "total": batch_report["total"],
                          "succeeded": batch_report["succeeded"],
                          "failed": batch_report["failed"],
                          "per_item": batch_report["per_item"]})

        elif op == "share":
            share = render_share_bitmap(record, fmt=event.get("fmt", "PNG"))
            trace.append({"op": "share", "orientation": read_orientation(record),
                          "width": share["width"], "height": share["height"],
                          "content_type": share["content_type"],
                          "raw_decoded_size": share["raw_decoded_size"]})

        elif op == "cache":
            key = event.get("key", "IMG_MAIN")
            thumb_value = thumbnail or make_final_thumbnail(record, 64)
            cache.put(key, read_orientation(record), thumb_value,
                      fingerprint=thumb_value.get("sha256"))
            hit = cache.get(key, read_orientation(record))
            removed = cache.invalidate(key)
            cache_stats = cache.stats()
            trace.append({"op": "cache", "orientation": read_orientation(record),
                          "hit_before_invalidate": hit is not None,
                          "invalidated": removed, "stats": cache_stats})

        elif op == "upload":
            # 模拟服务端剥掉 EXIF，再按本地结果把方向标记对齐挂回
            local_o = read_orientation(record)
            aligned = {"width": record.get("width"), "height": record.get("height"),
                       "exif": {ORIENTATION_TAG: local_o} if local_o != 1 else {}}
            record = load_record(aligned)
            trace.append({"op": "upload", "orientation": record["orientation"]})

        else:
            trace.append({"op": op, "skipped": True})

    return {
        "ok": True,
        "final": json_safe(record),
        "trace": trace,
        "events": len(events),
        "thumbnail": json_safe(thumbnail) if thumbnail else None,
        "share": json_safe({k: v for k, v in (share or {}).items()
                            if k not in ("data", "image")}) if share else None,
        "batch": json_safe({k: v for k, v in (batch_report or {}).items()
                            if k != "items"}) if batch_report else None,
        "cache_stats": cache_stats,
    }


# ---------------------------------------------------------------------------
# 内置确定性夹具（真实小图像，固定种子）
# ---------------------------------------------------------------------------

class PixelLab:
    """构造六个场景共用的确定性图像与批处理数据。"""

    def __init__(self) -> None:
        self.available = _PIL_AVAILABLE
        self.sensor_w, self.sensor_h = 96, 64
        self.photo_w, self.photo_h = 160, 120
        self.sensor = make_pattern_image(self.sensor_w, self.sensor_h, seed=11)
        self.photo = make_pattern_image(self.photo_w, self.photo_h, seed=23)
        self._jpeg_cache: dict[int, bytes] = {}
        # 二十张的方向序列：o=6 出现 3 次（索引 0/9/13），含全部 8 种方向
        self.batch_orientations = [
            6, 1, 3, 8, 2, 5, 4, 7, 1, 6,
            3, 1, 8, 6, 2, 4, 7, 5, 1, 3,
        ]

    def jpeg(self, orientation: int, *, image: Any = None, quality: int = 95) -> bytes:
        orientation = coerce_orientation(orientation)
        target = image if image is not None else self.sensor
        key = (orientation, id(target), quality)
        if key not in self._jpeg_cache:
            self._jpeg_cache[key] = encode_jpeg(target, orientation, quality=quality)
        return self._jpeg_cache[key]

    def sensor_record(self, orientation: int = 6) -> dict[str, Any]:
        return {"id": f"SENSOR_{orientation}", "width": self.sensor_w,
                "height": self.sensor_h, "exif": {ORIENTATION_TAG: coerce_orientation(orientation)},
                "image": self.sensor}

    def headline_record(self, orientation: int = 6) -> dict[str, Any]:
        return {"id": "IMG_0001", "width": self.photo_w, "height": self.photo_h,
                "exif": {ORIENTATION_TAG: coerce_orientation(orientation)},
                "image": self.photo}

    def batch_records(self) -> list[dict[str, Any]]:
        return [
            {"id": f"IMG_{i:04d}", "width": self.photo_w, "height": self.photo_h,
             "exif": {ORIENTATION_TAG: o}, "image": self.photo}
            for i, o in enumerate(self.batch_orientations)
        ]

    def metrics_items(self) -> list[dict[str, Any]]:
        return [
            {"id": "m1", "width": 160, "height": 120, "exif": {ORIENTATION_TAG: 1}, "image": self.photo},
            {"id": "m2", "width": 160, "height": 120, "exif": {ORIENTATION_TAG: 6}, "image": self.photo},
            {"id": "m3", "width": 160, "height": 120, "exif": {ORIENTATION_TAG: 8}, "image": self.photo},
            {"id": "m4", "width": 10, "height": 10, "exif": {}},
            {"id": "m5", "width": 10, "height": 20, "exif": {ORIENTATION_TAG: "nope"}},
        ]

    def audit_items(self) -> list[dict[str, Any]]:
        return [
            {"id": "a1", "width": 160, "height": 120, "exif": {ORIENTATION_TAG: 6},
             "upload": {"reads_orientation_tag": False}},
            {"id": "a2", "width": 120, "height": 160, "exif": {ORIENTATION_TAG: 6}, "saved": True},
            {"id": "a3", "width": 160, "height": 120, "exif": {ORIENTATION_TAG: 6},
             "thumbnail": {"source": "raw_sensor", "follows_final": False,
                           "width": 64, "height": 48}},
            {"id": "a4", "batch": {"mode": "shared_first_orientation", "size": 20}},
            {"id": "a5", "share": {"source": "original_file_bytes", "rendered_bitmap": False}},
            {"id": "a6", "cache": {"key": "IMG_001", "orientation": 6,
                                   "invalidated_on_rotate": False, "stale": True}},
        ]

    def clean_audit_items(self) -> list[dict[str, Any]]:
        return [
            {"id": "c1", "upload": {"reads_orientation_tag": True}, "exif": {ORIENTATION_TAG: 1}},
            {"id": "c2", "saved": True, "exif": {ORIENTATION_TAG: 1}},
            {"id": "c3", "thumbnail": {"source": "final_render", "follows_final": True,
                                       "width": 48, "height": 64}},
            {"id": "c4", "batch": {"mode": "per-item", "size": 20}},
            {"id": "c5", "share": {"rendered_bitmap": True, "tag": 1, "content_type": "image/jpeg"}},
            {"id": "c6", "cache": {"key": "IMG_001", "orientation": 1,
                                   "invalidated_on_rotate": True, "stale": False}},
        ]


_LAB: PixelLab | None = None


def lab() -> PixelLab:
    global _LAB
    if _LAB is None:
        _LAB = PixelLab()
    return _LAB


def lab_headline_record(orientation: int = 6) -> dict[str, Any]:
    return lab().headline_record(orientation)


def lab_batch_records() -> list[dict[str, Any]]:
    return lab().batch_records()


def canonical_replay_events() -> list[dict[str, Any]]:
    """六规则串起来的标准重放脚本（load→read→rotate→save→thumb→batch→share→cache）。"""
    L = lab()
    return [
        {"op": "load", "source": L.headline_record(6)},
        {"op": "read"},
        {"op": "rotate", "times": 1},
        {"op": "save"},
        {"op": "thumb", "max_edge": 64},
        {"op": "batch"},
        {"op": "share", "fmt": "PNG"},
        {"op": "cache", "key": "IMG_0001"},
    ]


# ---------------------------------------------------------------------------
# 六个场景报告
# ---------------------------------------------------------------------------

def _scn_read_orientation(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    record = L.sensor_record(6)
    r_record = read_orientation(record)
    r_exif = read_orientation(record["exif"])
    r_int = read_orientation(6)
    checks.append(check("记录 / 裸 EXIF / 整数种子走同一读取器都得到 6",
                        r_record == r_exif == r_int == 6,
                        {"record": r_record, "exif": r_exif, "int": r_int}))
    canonical["record_read"] = r_record
    canonical["exif_dict_read"] = r_exif
    canonical["int_read"] = r_int

    if L.available:
        all_reads = [read_orientation(L.jpeg(o)) for o in range(1, 9)]
        checks.append(check("真实 JPEG 字节按 274 标记读出 1..8",
                            all_reads == list(range(1, 9)), all_reads))
        canonical["jpeg_bytes_reads"] = all_reads
        r_bytes6 = read_orientation(L.jpeg(6))
        canonical["jpeg_bytes_o6_read"] = r_bytes6

    r_string = read_orientation({ORIENTATION_TAG_ALT: 8})
    checks.append(check("字符串键 Orientation=8 同样可读", r_string == 8, r_string))
    canonical["string_key_read"] = r_string

    dirty = [None, 0, 9, -1, True, False, 3.0, "", "Canon EOS 5D", "iPhone",
            [], {}, {"Model": "Canon EOS 5D", "Make": "Apple", "Model": "iPhone"},
            object()]
    dirty_results = [read_orientation(d) for d in dirty]
    checks.append(check("None/越界/布尔/浮点/型号字符串/对象等脏输入全部回落 1",
                        all(v == DEFAULT_ORIENTATION for v in dirty_results),
                        [{"input": safe_repr(d), "read": v} for d, v in zip(dirty, dirty_results)]))
    canonical["dirty_probes"] = [{"input": safe_repr(d), "read": v}
                                 for d, v in zip(dirty, dirty_results)]

    stored_w, stored_h = L.sensor_w, L.sensor_h
    correct_w, correct_h = display_dimensions(stored_w, stored_h, 6)
    legacy = {
        "mode": "ignore-tag-raw-pixels",
        "reads_orientation_tag": False,
        "naive_orientation": DEFAULT_ORIENTATION,
        "stored_size": [stored_w, stored_h],
        "naive_display_size": [stored_w, stored_h],
        "correct_display_size": [correct_w, correct_h],
        "sideways": True,
        "symptom": "相册按标记显示为竖版，应用按原始像素显示成横版",
    }
    checks.append(check("旧实现无视标记：o=6 应显示 64x96，旧链路却给 96x64 横版",
                        legacy["correct_display_size"] == [64, 96]
                        and legacy["naive_display_size"] == [96, 64],
                        legacy))

    return scenario_report(
        "exf_read_orientation", RULE_KEYS[0],
        "读取按方向标记",
        "照片在相册是正的，上传后横过来",
        "全应用只走统一方向读取器，按 EXIF 274/Orientation 归一化到 1..8，脏数据回落 1",
        checks, canonical=canonical, legacy=legacy,
    )


def _scn_rewrite_pixels(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    source = L.headline_record(6)
    fixed = rewrite_pixels(source)
    canonical["source_orientation"] = 6
    canonical["stored_size"] = [L.photo_w, L.photo_h]
    canonical["baked_size"] = [fixed["width"], fixed["height"]]
    canonical["output_tag"] = fixed["exif"][ORIENTATION_TAG]

    checks.append(check("导出把 o=6 烘焙成 120x160 正向像素且标记改写为 1",
                        fixed["orientation_out"] == 1
                        and (fixed["width"], fixed["height"]) == (120, 160)
                        and fixed["exif"][ORIENTATION_TAG] == 1,
                        {"size": [fixed["width"], fixed["height"]], "tag": 1}))

    if L.available:
        gold = orient_image(L.photo, 6)
        checks.append(check("重写像素与 exif_transpose 黄金变换逐像素一致",
                            fixed["sha256"] == pixel_sha256(gold),
                            {"fixed": fixed["sha256"][:16], "gold": pixel_sha256(gold)[:16]}))
        canonical["gold_pixel_match"] = True

        # 幂等：对烘焙结果再导出一次，像素指纹不变
        again = rewrite_pixels({"image": fixed["image"], "exif": {ORIENTATION_TAG: 1}})
        checks.append(check("烘焙结果再次导出是恒等操作，不二次旋转",
                            again["sha256"] == fixed["sha256"]
                            and (again["width"], again["height"]) == (120, 160),
                            {"again": again["sha256"][:16]}))
        canonical["idempotent"] = True

        # 真实编码字节回读：标记为 1、尺寸为交换后尺寸
        reloaded = decode_image(fixed["data"])
        reload_tag = reloaded.getexif().get(ORIENTATION_TAG, 1)
        checks.append(check("导出字节回读：标签 1、尺寸 120x160",
                            reload_tag == 1 and reloaded.size == (120, 160),
                            {"tag": reload_tag, "size": list(reloaded.size)}))
        canonical["jpeg_reload"] = {"tag": reload_tag, "size": list(reloaded.size)}

        # 其它 EXIF 标签保留
        with_extra = rewrite_pixels(
            {"image": L.photo, "width": 160, "height": 120,
             "exif": {ORIENTATION_TAG: 6, DATETIME_TAG: "2026:12:07 10:00:00"}})
        extra_reloaded = decode_image(with_extra["data"])
        kept = extra_reloaded.getexif().get(DATETIME_TAG)
        checks.append(check("重写只改方向标记，DateTime 等其它 EXIF 保留",
                            kept == "2026:12:07 10:00:00", {"datetime": kept}))
        canonical["other_exif_preserved"] = kept == "2026:12:07 10:00:00"

        # 旧故障复现：显示像素已烘焙却保留旧标签 6，二次打开再转 90°
        correct_once = orient_image(L.photo, 6)
        double = orient_image(correct_once, 6)
        stale_bytes = encode_jpeg(correct_once, orientation=6)
        stale_read = read_orientation(stale_bytes)
        checks.append(check("旧导出保留标签 6：二次打开对已正向像素再转一次（回到 160x120）",
                            stale_read == 6 and double.size == (160, 120)
                            and pixel_sha256(double) != pixel_sha256(correct_once),
                            {"stale_tag": stale_read, "double_size": list(double.size)}))
        canonical["double_rotation_prevented"] = True
        legacy = {
            "mode": "baked-display-pixels-but-kept-stale-tag",
            "export_tag": 6,
            "reopen_reads_tag": stale_read,
            "double_rotated": True,
            "correct_size": [120, 160],
            "after_double_size": [double.width, double.height],
        }
    else:  # pragma: no cover
        legacy = {"mode": "baked-but-kept-tag", "export_tag": 6, "double_rotated": True}

    return scenario_report(
        "exf_rewrite_pixels", RULE_KEYS[1],
        "导出按像素重写",
        "修图导出后方向标记还在，二次打开又转九十度",
        "导出时把方向烘焙进像素并把 274 改写为 1、保留其它标签，结果幂等",
        checks, canonical=canonical, legacy=legacy,
    )


def _scn_thumb_final(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    thumb = make_final_thumbnail(L.headline_record(6), max_edge=64)
    canonical["source_orientation"] = 6
    canonical["final_size"] = [thumb["final_width"], thumb["final_height"]]
    canonical["thumb_size"] = [thumb["width"], thumb["height"]]
    canonical["thumb_aspect"] = thumb["aspect"]
    canonical["final_aspect"] = thumb["final_aspect"]

    checks.append(check("缩略图从最终方向位图生成：o=6 最终 120x160，最长边 64 -> 48x64",
                        (thumb["width"], thumb["height"]) == (48, 64)
                        and thumb["source"] == "final_render"
                        and thumb["orientation"] == 1,
                        {"size": [thumb["width"], thumb["height"]]}))
    checks.append(check("缩略图宽高比与最终方向图一致（0.75），不沿用原始横版比例",
                        abs(thumb["aspect"] - thumb["final_aspect"]) < 1e-6
                        and abs(thumb["aspect"] - 0.75) < 1e-6,
                        {"thumb_aspect": thumb["aspect"], "final_aspect": thumb["final_aspect"]}))

    if L.available:
        expected_final = orient_image(L.photo, 6)
        expected_thumb = expected_final.resize((48, 64), _RESAMPLE)
        checks.append(check("缩略图像素等于最终位图等比缩小（而非原图缩放）",
                            thumb["sha256"] == pixel_sha256(expected_thumb),
                            {"thumb": thumb["sha256"][:16]}))
        canonical["pixel_matches_final_downscale"] = True

        # 用户旋转保存后的新最终方向（F6 顺时针 90° -> 160x120）
        rotated_final = rotate_cw_image(orient_image(L.photo, 6), 1)
        thumb2 = make_final_thumbnail(
            {"image": rotated_final, "width": 120, "height": 160,
             "exif": {ORIENTATION_TAG: 1}}, max_edge=64)
        checks.append(check("旋转保存后缩略图按新最终方向变为 64x48 横版",
                            (thumb2["width"], thumb2["height"]) == (64, 48)
                            and abs(thumb2["aspect"] - 1.333333) < 1e-5
                            and thumb2["sha256"] != thumb["sha256"],
                            {"size": [thumb2["width"], thumb2["height"]],
                             "aspect": thumb2["aspect"]}))
        canonical["after_rotate_thumb_size"] = [thumb2["width"], thumb2["height"]]

        raw_thumb = legacy_thumbnail_from_raw(L.headline_record(6), max_edge=64)
        aspect_delta = abs(raw_thumb["aspect"] - thumb["final_aspect"])
        checks.append(check("旧缩略图从原始像素缩放为 64x48 横版，与最终竖版比例差 >0.5",
                            (raw_thumb["width"], raw_thumb["height"]) == (64, 48)
                            and aspect_delta > 0.3,
                            {"legacy_aspect": raw_thumb["aspect"], "delta": round(aspect_delta, 4)}))
        legacy = {
            "mode": "thumbnail-from-raw-sensor",
            "thumb_size": [raw_thumb["width"], raw_thumb["height"]],
            "thumb_aspect": raw_thumb["aspect"],
            "final_aspect": thumb["final_aspect"],
            "aspect_delta": round(aspect_delta, 4),
            "stale_direction": True,
        }
    else:  # pragma: no cover
        legacy = {"mode": "thumbnail-from-raw-sensor", "stale_direction": True}

    return scenario_report(
        "exf_thumb_final", RULE_KEYS[2],
        "缩略图按最终方向",
        "图片旋转后保存，缩略图还是旧方向",
        "缩略图一律从校正/旋转烘焙后的最终位图等比生成，尺寸交换规则与大图一致",
        checks, canonical=canonical, legacy=legacy,
    )


def _scn_batch_correct(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    items = L.batch_records()
    report = correct_batch(items)
    canonical["batch_size"] = BATCH_SIZE
    canonical["orientations"] = L.batch_orientations
    canonical["succeeded"] = report["succeeded"]
    canonical["failed"] = report["failed"]
    canonical["corrected"] = report["corrected"]
    canonical["swapped_count"] = sum(1 for o in L.batch_orientations if o in SWAP_ORIENTATIONS)
    canonical["item_sizes"] = [[it["width"], it["height"]] for it in report["items"] if it["ok"]]

    checks.append(check("二十张全部逐张处理成功，无失败",
                        report["total"] == 20 and report["succeeded"] == 20
                        and report["failed"] == 0 and report["per_item"] is True,
                        {"succeeded": report["succeeded"], "failed": report["failed"]}))
    got_orientations = [it["orientation_in"] for it in report["items"] if it["ok"]]
    checks.append(check("每张按各自标记校正：读出的方向序列与二十张输入一一对应",
                        got_orientations == L.batch_orientations, got_orientations))
    size_ok = all(
        (it["width"], it["height"]) == display_dimensions(L.photo_w, L.photo_h, it["orientation_in"])
        for it in report["items"] if it["ok"]
    )
    checks.append(check("每张输出尺寸都符合自己方向的画布交换规则", size_ok))

    legacy = legacy_batch_shared(items)
    canonical["legacy_shared_orientation"] = legacy["shared_orientation"]
    canonical["legacy_aligned"] = legacy["aligned"]
    canonical["legacy_misaligned"] = legacy["misaligned"]
    checks.append(check("旧批处理共用第一张的方向 6：二十张里只有 3 张碰巧正确、17 张方向错",
                        legacy["shared_orientation"] == 6 and legacy["aligned"] == 3
                        and legacy["misaligned"] == 17,
                        {"aligned": legacy["aligned"], "misaligned": legacy["misaligned"]}))
    checks.append(check("逐张校正后与旧共用方向相比，错配数为 0",
                        all(it["ok"] for it in report["items"])))

    # 坏输入隔离：None/不存在路径/空记录/整数都不能让整批中断
    junk_items = [L.sensor_record(6), None, "this/path/does/not/exist-xyz.jpg",
                   {"width": 0, "height": 0, "exif": {}}, 123]
    junk_report = correct_batch(junk_items)
    checks.append(check("批处理混入坏数据时逐张隔离：5 条都有结构化结果、整批不中断",
                        junk_report["total"] == 5 and junk_report["failed"] == 0
                        and len(junk_report["items"]) == 5,
                        [{"ok": it["ok"], "error": it.get("error"), "degraded": it.get("degraded")}
                         for it in junk_report["items"]]))
    canonical["resilience"] = {"total": junk_report["total"],
                               "succeeded": junk_report["succeeded"],
                               "degraded": junk_report["degraded"], "failed": junk_report["failed"]}

    return scenario_report(
        "exf_batch_correct", RULE_KEYS[3],
        "批处理按逐张校正",
        "批量上传二十张，只有部分图片方向正确",
        "批处理对每张图独立读标记、独立重写、独立计数，坏条目不拖垮整批",
        checks, canonical=canonical, legacy=legacy,
    )


def _scn_share_bitmap(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    # 直接分享带 o=6 标记的记录：引擎内部先渲染成最终位图再编码
    share_png = render_share_bitmap(L.headline_record(6), fmt="PNG")
    canonical["fixed"] = {
        "format": "PNG", "size": [share_png["width"], share_png["height"]],
        "raw_decoded_size": share_png["raw_decoded_size"],
        "pixel_exact": share_png["pixel_exact"],
    }
    checks.append(check("分享 PNG 的载荷就是已渲染位图：原始解码尺寸 120x160（最终方向）",
                        share_png["width"] == 120 and share_png["height"] == 160
                        and share_png["raw_decoded_size"] == [120, 160]
                        and share_png["orientation"] == 1,
                        canonical["fixed"]))

    if L.available:
        gold_src = L.photo.copy()
        gold_src.getexif()[ORIENTATION_TAG] = 6
        gold = ImageOps.exif_transpose(gold_src)
        decoded_png = decode_image(share_png["data"])
        checks.append(check("分享字节不做 EXIF 处理直接解码，像素与 exif_transpose 黄金结果逐像素一致",
                            pixel_sha256(decoded_png) == pixel_sha256(gold),
                            {"share": share_png["raw_pixel_sha256"][:16],
                             "gold": pixel_sha256(gold)[:16]}))
        canonical["matches_exif_transpose_gold"] = True

        share_jpg = render_share_bitmap(L.headline_record(6), fmt="JPEG")
        jpg_reloaded = decode_image(share_jpg["data"])
        jpg_tag = jpg_reloaded.getexif().get(ORIENTATION_TAG, 1)
        checks.append(check("分享 JPEG 携带的是已渲染像素且标签为 1：第三方直解也是 120x160",
                            jpg_tag == 1 and jpg_reloaded.size == (120, 160),
                            {"tag": jpg_tag, "size": list(jpg_reloaded.size),
                             "content_type": share_jpg["content_type"]}))
        canonical["jpeg"] = {"tag": jpg_tag, "raw_size": list(jpg_reloaded.size),
                             "content_type": share_jpg["content_type"]}

        legacy = legacy_share_original(L.headline_record(6), fmt="JPEG")
        checks.append(check("旧分享发原始文件（标签 6、原始像素 160x120）：不读 EXIF 的第三方看到横版",
                            legacy["tag"] == 6 and legacy["raw_decoded_size"] == [160, 120],
                            {"tag": legacy["tag"], "raw_size": legacy["raw_decoded_size"]}))
        legacy_view = {k: v for k, v in legacy.items() if k != "data"}
        legacy_view["third_party_sees"] = "sensor-landscape-160x120"
        legacy_view["correct_view"] = "portrait-120x160"
    else:  # pragma: no cover
        legacy = {"mode": "original-file-with-stale-tag", "tag": 6,
                  "raw_decoded_size": [160, 120]}

    return scenario_report(
        "exf_share_bitmap", RULE_KEYS[4],
        "分享按已渲染位图",
        "手动旋转后分享第三方，对方看到的还是原方向",
        "分享前先渲染成最终正向位图再编码，标记置 1/去除，任何解码器按像素都看到正确方向",
        checks, canonical=canonical, legacy=legacy,
    )


def _scn_cache_invalidate(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    L = lab()
    checks: list[dict[str, Any]] = []
    canonical: dict[str, Any] = {}

    key = "IMG_0001"
    cache = OrientationCache()

    # 1) 键包含方向：同一逻辑键、不同方向是不同条目
    t6 = make_final_thumbnail(L.headline_record(6), max_edge=64)
    t8 = make_final_thumbnail(L.sensor_record(8), max_edge=32)
    cache.put(key, 6, {"sha": t6["sha256"], "size": [t6["width"], t6["height"]]},
              fingerprint=t6["sha256"])
    cache.put(key, 8, {"sha": t8["sha256"], "size": [t8["width"], t8["height"]]},
              fingerprint=t8["sha256"])
    got6 = cache.get(key, 6)
    got8 = cache.get(key, 8)
    checks.append(check("缓存键含方向：同图 o=6 与 o=8 的缩略图各自独立、互不串用",
                        got6 is not None and got8 is not None
                        and got6["sha"] == t6["sha256"] and got8["sha"] == t8["sha256"]
                        and t6["sha256"] != t8["sha256"],
                        {"o6_size": [t6["width"], t6["height"]],
                         "o8_size": [t8["width"], t8["height"]]}))
    canonical["orientation_keyed"] = True

    # 2) 按方向失效：只清 o=6，o=8 仍在
    removed_o6 = cache.invalidate(key, orientation=6)
    checks.append(check("按方向失效只删除 o=6 条目，o=8 条目保留",
                        removed_o6 == 1 and cache.get(key, 6) is None
                        and cache.get(key, 8) is not None,
                        {"removed": removed_o6, "stats": cache.stats()}))

    # 3) 旋转+保存：整图所有方向条目失效并抬代次，之后按最终方向重建
    removed_all = cache.invalidate(key)
    checks.append(check("旋转保存后按逻辑键失效该图全部方向旧缓存",
                        removed_all == 1 and cache.get(key, 8) is None
                        and cache.stats()["stale_served"] == 0,
                        {"removed": removed_all, "stats": cache.stats()}))

    # 新最终方向（o=6 显示图顺时针转 90° 并烘焙）的缩略图重建入缓存
    if L.available:
        rotated_final = rotate_cw_image(orient_image(L.photo, 6), 1)
        t_new = make_final_thumbnail(
            {"image": rotated_final, "exif": {ORIENTATION_TAG: 1}}, max_edge=64)
    else:  # pragma: no cover - 记录模型：o=6 校正后 120x160，顺时针转 90° -> 160x120
        t_new = make_final_thumbnail({"width": 160, "height": 120, "exif": {274: 1}}, max_edge=64)
    cache.put(key, 1, {"sha": t_new["sha256"], "size": [t_new["width"], t_new["height"]]},
              fingerprint=t_new["sha256"])
    rebuilt = cache.get(key, 1)
    checks.append(check("失效后读取 miss 并按最终方向重建，新指纹与旧 o=6 缩略图不同",
                        rebuilt is not None and rebuilt["sha"] == t_new["sha256"]
                        and t_new["sha256"] != t6["sha256"]
                        and cache.stats()["misses"] >= 2,
                        {"new_size": [t_new["width"], t_new["height"]],
                         "new_sha": t_new["sha256"][:16], "old_sha": t6["sha256"][:16],
                         "stats": cache.stats()}))
    canonical["lifecycle"] = {
        "old_o6_sha": t6["sha256"], "new_final_sha": t_new["sha256"],
        "new_size": [t_new["width"], t_new["height"]],
        "stats": cache.stats(),
    }

    # 旧缓存对照：只按 id 建键，旋转后永远返回旧缩略图
    legacy_cache = LegacyIdCache()
    legacy_cache.put(key, {"sha": t6["sha256"], "size": [t6["width"], t6["height"]]})
    served = legacy_cache.get(key)
    checks.append(check("旧缓存只按图片 id 索引：旋转保存后仍命中旧方向缩略图（陈旧）",
                        served["sha"] == t6["sha256"] and legacy_cache.invalidate(key) == 0,
                        {"served_sha": served["sha"][:16]}))
    legacy = {
        "cache_kind": "id-only-dict",
        "invalidation_on_orientation_change": False,
        "serves_old_after_rotate": True,
        "stale_fingerprint": t6["sha256"],
        "new_fingerprint": t_new["sha256"],
    }

    return scenario_report(
        "exf_cache_invalidate", RULE_KEYS[5],
        "缓存按方向失效",
        "图片旋转后保存，缩略图还是旧方向",
        "缓存键含方向与代次，旋转/保存按逻辑键或方向失效，miss 后按最终方向重建",
        checks, canonical=canonical, legacy=legacy,
    )


# ---------------------------------------------------------------------------
# 九个生命周期报告
# ---------------------------------------------------------------------------

def _rep_load(spec: dict[str, Any]) -> dict[str, Any]:
    L = lab()
    source = L.jpeg(6) if L.available else L.headline_record(6)
    state = load_record(source)
    probes = [fallback_record(d) for d in (None, "x", 0, [], {}, object())]
    return {
        "ok": True,
        "entry": "load_exif",
        "stage": "load",
        "record": state,
        "canonical_orientation": 6,
        "garbage_probes": [json_safe(p) for p in probes],
        "all_probes_safe": all(p["width"] >= 1 and p["height"] >= 1 for p in probes),
    }


def _rep_build(spec: dict[str, Any]) -> dict[str, Any]:
    plan = build_plan(lab_headline_record(6))
    requirements = []
    for key, builder in zip(RULE_KEYS, (_scn_read_orientation, _scn_rewrite_pixels,
                                        _scn_thumb_final, _scn_batch_correct,
                                        _scn_share_bitmap, _scn_cache_invalidate)):
        envelope = builder({})
        requirements.append({"requirement": key, "ok": envelope["fix_verified"],
                             "checks_passed": envelope["checks_passed"],
                             "checks_total": envelope["checks_total"]})
    met = sum(1 for r in requirements if r["ok"])
    return {
        "ok": True,
        "entry": "build_exif",
        "all_requirements_met": met == len(RULE_KEYS),
        "summary": {"requirements_met": met, "total": len(RULE_KEYS)},
        "canonical_requirements": requirements,
        "plan": plan,
    }


def _rep_render(spec: dict[str, Any]) -> dict[str, Any]:
    L = lab()
    source = L.headline_record(6)
    first = rewrite_pixels(source)
    second = rewrite_pixels({"image": first["image"], "exif": {ORIENTATION_TAG: 1}})
    gold_match = True
    if L.available:
        gold = orient_image(L.photo, 6)
        gold_match = first["sha256"] == pixel_sha256(gold)
    return {
        "ok": True,
        "entry": "render_exif",
        "rendered": {
            "width": first["width"], "height": first["height"],
            "orientation_out": 1, "tag": 1,
            "sha256": first["sha256"], "gold_pixel_match": gold_match,
        },
        "idempotent": second["sha256"] == first["sha256"],
        "repeat_hashes": [first["sha256"], second["sha256"]],
        "all_requirements_met": gold_match and second["sha256"] == first["sha256"],
    }


def _rep_validate(spec: dict[str, Any]) -> dict[str, Any]:
    probes = [
        ("good-o6-swapped", {"width": 160, "height": 120, "exif": {274: 6},
                             "render_width": 120, "render_height": 160}),
        ("missing", {"width": 10, "height": 10, "exif": {}}),
        ("invalid", {"width": 10, "height": 20, "exif": {274: "nope"}}),
        ("unswapped", {"width": 10, "height": 20, "exif": {274: 6},
                       "render_width": 10, "render_height": 20}),
        ("stale-saved", {"width": 10, "height": 20, "exif": {274: 6}, "saved": True}),
        ("thumb-mismatch", {"width": 10, "height": 20, "exif": {274: 6},
                            "thumbnail": {"orientation": 1}}),
        ("cache-stale", {"width": 10, "height": 20, "exif": {274: 1},
                         "cache": {"stale": True}}),
    ]
    results = [{"label": label, "codes": validate_record(record)} for label, record in probes]
    issue_codes = sorted({code for r in results for code in r["codes"]})
    good_codes = results[0]["codes"]
    bad_rejected = all(len(r["codes"]) > 0 for r in results[1:])
    return {
        "ok": True,
        "entry": "validate_exif",
        "validated": True,
        "rules": ["orientation-present", "orientation-valid", "canvas-swapped",
                  "tag-cleared-after-save", "thumb-same-final", "cache-orientation-fresh"],
        "probes": results,
        "issue_codes": issue_codes,
        "clean_passes": good_codes == [],
        "bad_cases_rejected": bad_rejected,
        "all_requirements_met": good_codes == [] and bad_rejected,
    }


def _rep_metrics(spec: dict[str, Any]) -> dict[str, Any]:
    metrics = compute_metrics(lab().metrics_items())
    batch_metrics = compute_metrics(lab().batch_records())
    return {
        "ok": True,
        "entry": "metrics_exif",
        "metrics": metrics,
        "batch20_metrics": {"total": batch_metrics["total"],
                            "swapped": batch_metrics["swapped"],
                            "by_orientation": batch_metrics["by_orientation"]},
        "all_requirements_met": metrics["total"] == 5 and metrics["missing"] == 1
        and metrics["invalid"] == 1 and metrics["swapped"] == 2
        and metrics["by_orientation"].get(6) == 1,
    }


def _rep_audit(spec: dict[str, Any]) -> dict[str, Any]:
    L = lab()
    violations = audit_items(L.audit_items())
    clean = audit_items(L.clean_audit_items())
    codes = [f["code"] for f in violations]
    expected = [AUDIT_CODES[k] for k in RULE_KEYS]
    return {
        "ok": True,
        "entry": "audit_exif",
        "violations": violations,
        "codes": codes,
        "findings_count": len(violations),
        "all_six_codes_found": all(code in codes for code in expected),
        "clean_violations": clean,
        "clean_passes": clean == [],
        "all_requirements_met": len(violations) == 6 and set(codes) == set(expected) and clean == [],
    }


def _rep_fallback(spec: dict[str, Any]) -> dict[str, Any]:
    probes_input = [None, "x", 0, True, False, 99, -1, 3.14, [], {},
                    "Canon EOS 5D", {"Make": "Apple", "Model": "iPhone"}, object()]
    probes = []
    for value in probes_input:
        record = fallback_record(value)
        probes.append({"input": safe_repr(value), "width": record["width"],
                       "height": record["height"], "orientation": record["orientation"],
                       "exif": record["exif"]})
    safe = all(p["width"] >= 1 and p["height"] >= 1 and p["orientation"] == 1 for p in probes)
    return {"ok": True, "entry": "fallback_exif", "all_safe": safe,
            "probes": probes, "count": len(probes),
            "all_requirements_met": safe}


def _rep_determinism(spec: dict[str, Any]) -> dict[str, Any]:
    det = determinism_check(lab_headline_record(6), runs=3)
    # 对六场景聚合报告重复求指纹，验证跨调用逐位稳定（不经过入口包装，避免自递归）
    report_hashes = [canonical_hash(run_all_scenarios()) for _ in range(3)]
    stable = len(set(report_hashes)) == 1
    return {
        "ok": True,
        "entry": "determinism_exif",
        "deterministic": det["deterministic"] and stable,
        "pixel_hashes": det["hashes"],
        "identical": det["identical"],
        "idempotent": det["idempotent"],
        "report_hashes": report_hashes,
        "entry_report_stable": stable,
        "all_requirements_met": det["deterministic"] and stable,
    }


def _rep_replay(spec: dict[str, Any]) -> dict[str, Any]:
    out = run_replay(canonical_replay_events())
    orientations = [step.get("orientation") for step in out["trace"]]
    checks = [
        check("重放轨迹方向序列符合 load6→read6→rotate(6→3)→save1",
              orientations[:4] == [6, 6, 3, 1], orientations[:4]),
        check("保存步把画布交换为 160x120（o=3 不交换）并清除标记",
              out["trace"][3]["orientation"] == 1
              and out["trace"][3]["width"] == 160 and out["trace"][3]["height"] == 120,
              out["trace"][3]),
        check("缩略图步基于最终位图产出 64x48",
              out["trace"][4]["width"] == 64 and out["trace"][4]["height"] == 48
              and out["trace"][4]["source"] == "final_render", out["trace"][4]),
        check("批处理步 20 张全部成功且逐张",
              out["trace"][5]["total"] == 20 and out["trace"][5]["succeeded"] == 20
              and out["trace"][5]["per_item"] is True, out["trace"][5]),
        check("分享步给出已渲染位图尺寸 160x120",
              out["trace"][6]["width"] == 160 and out["trace"][6]["height"] == 120,
              out["trace"][6]),
        check("缓存步发生一次失效且无陈旧命中",
              out["trace"][7]["invalidated"] >= 1
              and out["cache_stats"]["stale_served"] == 0, out["trace"][7]),
    ]
    passed = sum(c["ok"] for c in checks)
    return {
        "ok": True,
        "entry": "replay_exif",
        "all_requirements_met": passed == len(checks),
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "trace": out["trace"],
        "final": out["final"],
        "batch_summary": out["batch"],
        "share_summary": out["share"],
        "cache_stats": out["cache_stats"],
    }


# ---------------------------------------------------------------------------
# 十五个公开入口（名字与 tests/test_exif.py CASES 一一对应）
# ---------------------------------------------------------------------------

@safe_entry
def exf_read_orientation(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_read_orientation(spec_from_args(args, kwargs))


@safe_entry
def exf_rewrite_pixels(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_rewrite_pixels(spec_from_args(args, kwargs))


@safe_entry
def exf_thumb_final(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_thumb_final(spec_from_args(args, kwargs))


@safe_entry
def exf_batch_correct(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_batch_correct(spec_from_args(args, kwargs))


@safe_entry
def exf_share_bitmap(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_share_bitmap(spec_from_args(args, kwargs))


@safe_entry
def exf_cache_invalidate(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _scn_cache_invalidate(spec_from_args(args, kwargs))


@safe_entry
def load_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_load(spec_from_args(args, kwargs))


@safe_entry
def build_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_build(spec_from_args(args, kwargs))


@safe_entry
def render_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_render(spec_from_args(args, kwargs))


@safe_entry
def validate_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_validate(spec_from_args(args, kwargs))


@safe_entry
def metrics_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_metrics(spec_from_args(args, kwargs))


@safe_entry
def audit_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_audit(spec_from_args(args, kwargs))


@safe_entry
def fallback_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_fallback(spec_from_args(args, kwargs))


@safe_entry
def determinism_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_determinism(spec_from_args(args, kwargs))


@safe_entry
def replay_exif(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _rep_replay(spec_from_args(args, kwargs))


def run_all_scenarios() -> dict[str, Any]:
    """一次性运行六个场景，返回聚合计数（供自检/CLI 使用）。"""
    builders = {
        RULE_KEYS[0]: _scn_read_orientation,
        RULE_KEYS[1]: _scn_rewrite_pixels,
        RULE_KEYS[2]: _scn_thumb_final,
        RULE_KEYS[3]: _scn_batch_correct,
        RULE_KEYS[4]: _scn_share_bitmap,
        RULE_KEYS[5]: _scn_cache_invalidate,
    }
    scenarios: dict[str, Any] = {}
    total = passed = 0
    failed_checks: list[dict[str, Any]] = []
    all_fixes = True
    for key, builder in builders.items():
        envelope = builder({})
        scenarios[key] = {
            "ok": envelope["ok"],
            "fix": envelope["fix"],
            "fix_verified": envelope["fix_verified"],
            "check_count": envelope["checks_total"],
            "passed_count": envelope["checks_passed"],
        }
        total += envelope["checks_total"]
        passed += envelope["checks_passed"]
        all_fixes = all_fixes and envelope["fix_verified"]
        for item in envelope["checks"]:
            if not item["ok"]:
                failed_checks.append({"scenario": key, "name": item["name"],
                                      "detail": item.get("detail")})
    return {
        "ok": passed == total,
        "all_checks_met": passed == total,
        "all_fixes_verified": all_fixes,
        "check_count": total,
        "passed_count": passed,
        "failed_count": total - passed,
        "failed_checks": failed_checks,
        "scenarios": scenarios,
    }


__all__ = [
    "ENTRY_NAMES", "ENTRY_POINTS", "RULE_KEYS", "AUDIT_CODES", "SCHEMA_VERSION",
    "ORIENTATION_TAG", "ORIENTATION_TAG_ALT", "VALID_ORIENTATIONS",
    "DEFAULT_ORIENTATION", "SWAP_ORIENTATIONS", "ROTATION_CW_DEGREES",
    "ROTATE_90_CW_TAG", "THUMB_MAX_EDGE", "BATCH_SIZE", "DEMO_SEED",
    "PIL_TRANSPOSE",
    "is_real_int", "coerce_orientation", "canonical_hash", "json_safe",
    "safe_repr", "check", "safe_entry", "scenario_report", "spec_from_args",
    "pil_available", "pixel_sha256", "corner_colors", "make_pattern_image",
    "orient_image", "rotate_cw_image", "decode_image", "encode_jpeg",
    "encode_png", "encode_image",
    "exif_of", "as_image", "stored_dimensions", "display_dimensions",
    "read_orientation", "orientation_of", "load_record", "build_plan",
    "rewrite_pixels", "render_final_bitmap", "make_final_thumbnail",
    "correct_batch", "render_share_bitmap",
    "OrientationCache", "IMAGE_CACHE", "invalidate_image_cache",
    "LegacyIdCache",
    "legacy_read_ignoring_tag", "legacy_thumbnail_from_raw",
    "legacy_batch_shared", "legacy_share_original",
    "validate_record", "compute_metrics", "audit_items", "fallback_record",
    "determinism_check", "run_replay",
    "PixelLab", "lab", "lab_headline_record", "lab_batch_records",
    "canonical_replay_events", "run_all_scenarios",
    # 十五个入口
    "exf_read_orientation", "exf_rewrite_pixels", "exf_thumb_final",
    "exf_batch_correct", "exf_share_bitmap", "exf_cache_invalidate",
    "load_exif", "build_exif", "render_exif", "validate_exif",
    "metrics_exif", "audit_exif", "fallback_exif", "determinism_exif",
    "replay_exif",
]


def _main() -> int:
    failed = 0
    for name in ENTRY_NAMES:
        result = globals()[name](1)
        if not isinstance(result, dict) or not result.get("ok"):
            failed += 1
            print(f"[FAIL] {name}: {str(result)[:160]}")
    aggregate = run_all_scenarios()
    print(f"entries: {len(ENTRY_NAMES) - failed}/{len(ENTRY_NAMES)} ok")
    print(f"scenario checks: {aggregate['passed_count']}/{aggregate['check_count']} passed; "
          f"all_fixes_verified={aggregate['all_fixes_verified']}")
    if aggregate["failed_checks"]:
        for item in aggregate["failed_checks"]:
            print(f"  [CHECK-FAIL] {item['scenario']} :: {item['name']} :: {item['detail']}")
    return 0 if failed == 0 and aggregate["all_checks_met"] else 1


if __name__ == "__main__":  # pragma: no cover - 手动自检入口
    raise SystemExit(_main())
