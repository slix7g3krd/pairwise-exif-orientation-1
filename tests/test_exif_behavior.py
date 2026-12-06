"""pairwise-exif-orientation 六项修复的行为回归测试。

两层覆盖：
1. 十五个入口 ``fn(1)`` 的证据信封契约（ok / fix_verified / checks /
   legacy / canonical）与垃圾输入容错、JSON 可序列化；
2. 用真实 Pillow 图像与临时文件逐条核对六条方针的像素级不变量：
   读取按标记、导出按像素重写、缩略图按最终方向、批处理逐张、
   分享按已渲染位图、缓存按方向失效。
"""

import io
import json

import pytest

from mobile import exif as mod

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageOps  # noqa: E402

SCENARIOS = [
    "exf_read_orientation",
    "exf_rewrite_pixels",
    "exf_thumb_final",
    "exf_batch_correct",
    "exf_share_bitmap",
    "exf_cache_invalidate",
]


def _tagged(image, orientation):
    tagged = image.copy()
    tagged.getexif()[mod.ORIENTATION_TAG] = orientation
    return tagged


# ---------------------------------------------------------------------------
# 0. 入口信封契约
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_envelope_verified(name):
    result = getattr(mod, name)(1)
    assert isinstance(result, dict)
    assert result["ok"] is True
    assert result["fix_verified"] is True
    assert result["checks_passed"] == result["checks_total"]
    assert result["checks_total"] >= 3
    assert all(item["ok"] for item in result["checks"])
    assert result["legacy"]  # 旧实现缺陷证据必须存在
    assert result["canonical"]  #  canonical 演示证据必须存在


def test_run_all_scenarios_aggregates_all_checks():
    report = mod.run_all_scenarios()
    assert report["all_checks_met"] is True
    assert report["all_fixes_verified"] is True
    assert report["passed_count"] == report["check_count"]
    assert report["failed_checks"] == []
    assert set(report["scenarios"]) == set(mod.RULE_KEYS)
    for key, summary in report["scenarios"].items():
        assert summary["ok"] is True
        assert summary["passed_count"] == summary["check_count"]


@pytest.mark.parametrize("name", mod.ENTRY_NAMES)
def test_entry_one_is_ok_and_json_serializable(name):
    result = getattr(mod, name)(1)
    assert isinstance(result, dict) and result["ok"] is True
    # 严格 JSON（不依赖 default=str），自检脚本要能把报告序列化回传
    encoded = json.dumps(result, ensure_ascii=False)
    assert json.loads(encoded) is not None
    assert mod.canonical_hash(result)


@pytest.mark.parametrize("name", mod.ENTRY_NAMES)
@pytest.mark.parametrize("junk", [None, 0, 1, True, False, "", "garbage", 3.14,
                                  [], [1, 2], {}, {"pages": 5}, {"groups": "x"},
                                  {"x": object()}, object()])
def test_entries_tolerate_garbage(name, junk):
    result = getattr(mod, name)(junk)
    assert isinstance(result, dict)
    json.dumps(result, ensure_ascii=False, default=str)
    mod.canonical_hash(result)


# ---------------------------------------------------------------------------
# 1. 读取按方向标记
# ---------------------------------------------------------------------------

def test_read_orientation_from_real_jpeg_files_and_bytes(tmp_path):
    img = mod.make_pattern_image(96, 64, seed=7)
    for orientation in range(1, 9):
        data = mod.encode_jpeg(img, orientation)
        path = tmp_path / f"o{orientation}.jpg"
        path.write_bytes(data)
        assert mod.read_orientation(path) == orientation
        assert mod.read_orientation(data) == orientation
        assert mod.read_orientation({mod.ORIENTATION_TAG: orientation}) == orientation
    assert mod.read_orientation({"Orientation": 8}) == 8
    assert mod.read_orientation(6) == 6


@pytest.mark.parametrize("dirty", [None, "Canon EOS 5D", "Apple iPhone", 0, 9, -1,
                                    True, False, 3.0, "", [], {}, object()])
def test_read_orientation_dirty_falls_back_to_one(dirty):
    assert mod.read_orientation(dirty) == 1
    assert mod.read_orientation({"Model": "Canon EOS 5D"}) == 1


# ---------------------------------------------------------------------------
# 2. 导出按像素重写
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", range(1, 9))
def test_rewrite_pixels_matches_exif_transpose_gold(orientation):
    img = mod.make_pattern_image(96, 64, seed=5)
    record = {"width": 96, "height": 64,
              "exif": {mod.ORIENTATION_TAG: orientation}, "image": img}
    result = mod.rewrite_pixels(record)

    gold = ImageOps.exif_transpose(_tagged(img, orientation))
    assert result["orientation_out"] == 1
    assert (result["width"], result["height"]) == gold.size
    assert result["sha256"] == mod.pixel_sha256(gold)

    reloaded = Image.open(io.BytesIO(result["data"]))
    reloaded.load()
    assert reloaded.getexif().get(mod.ORIENTATION_TAG, 1) == 1
    assert reloaded.size == gold.size


def test_rewrite_writes_file_tag_one_and_is_idempotent(tmp_path):
    img = mod.make_pattern_image(160, 120, seed=9)
    out = tmp_path / "export.jpg"
    result = mod.rewrite_pixels(
        {"image": img, "width": 160, "height": 120,
         "exif": {mod.ORIENTATION_TAG: 6}}, out)
    assert out.exists() and out.stat().st_size > 0
    reloaded = Image.open(out)
    reloaded.load()
    assert reloaded.getexif().get(mod.ORIENTATION_TAG, 1) == 1
    assert reloaded.size == (120, 160)

    again = mod.rewrite_pixels({"image": result["image"],
                                "exif": {mod.ORIENTATION_TAG: 1}})
    assert again["sha256"] == result["sha256"]
    assert (again["width"], again["height"]) == (120, 160)


def test_rewrite_preserves_other_exif_tags():
    img = mod.make_pattern_image(32, 16, seed=1)
    result = mod.rewrite_pixels({
        "image": img, "width": 32, "height": 16,
        "exif": {mod.ORIENTATION_TAG: 6, mod.DATETIME_TAG: "2026:12:07 10:00:00"}})
    reloaded = Image.open(io.BytesIO(result["data"]))
    assert reloaded.getexif().get(mod.DATETIME_TAG) == "2026:12:07 10:00:00"


def test_stale_tag_after_export_causes_double_rotation():
    img = mod.make_pattern_image(160, 120, seed=9)
    once = mod.orient_image(img, 6)
    assert once.size == (120, 160)
    # 旧导出：显示像素已正向，却保留标签 6；二次打开再应用一次 6
    double = mod.orient_image(once, 6)
    assert double.size == (160, 120)
    assert mod.pixel_sha256(double) != mod.pixel_sha256(once)
    stale_bytes = mod.encode_jpeg(once, 6)
    assert mod.read_orientation(stale_bytes) == 6
    # 修复后的重写结果只转一次且标签为 1
    fixed = mod.rewrite_pixels({"image": img, "exif": {274: 6}})
    assert fixed["sha256"] == mod.pixel_sha256(once)


# ---------------------------------------------------------------------------
# 3. 缩略图按最终方向
# ---------------------------------------------------------------------------

def test_thumbnail_built_from_final_oriented_bitmap():
    img = mod.make_pattern_image(160, 120, seed=23)
    thumb = mod.make_final_thumbnail(
        {"image": img, "width": 160, "height": 120,
         "exif": {mod.ORIENTATION_TAG: 6}}, max_edge=64)
    assert (thumb["width"], thumb["height"]) == (48, 64)
    assert thumb["source"] == "final_render"
    assert thumb["orientation"] == 1
    assert abs(thumb["aspect"] - 0.75) < 1e-6

    gold_final = ImageOps.exif_transpose(_tagged(img, 6))
    expected = gold_final.resize((48, 64), Image.Resampling.LANCZOS)
    assert thumb["sha256"] == mod.pixel_sha256(expected)


def test_thumbnail_after_user_rotation_uses_new_final_direction():
    img = mod.make_pattern_image(160, 120, seed=23)
    rotated = mod.rotate_cw_image(mod.orient_image(img, 6), 1)
    assert rotated.size == (160, 120)
    thumb = mod.make_final_thumbnail(
        {"image": rotated, "exif": {mod.ORIENTATION_TAG: 1}}, max_edge=64)
    assert (thumb["width"], thumb["height"]) == (64, 48)
    assert abs(thumb["aspect"] - 4 / 3) < 1e-5


def test_legacy_raw_thumbnail_has_stale_orientation_aspect():
    img = mod.make_pattern_image(160, 120, seed=23)
    fixed = mod.make_final_thumbnail(
        {"image": img, "exif": {mod.ORIENTATION_TAG: 6}}, max_edge=64)
    legacy = mod.legacy_thumbnail_from_raw(
        {"image": img, "exif": {mod.ORIENTATION_TAG: 6}}, max_edge=64)
    assert (legacy["width"], legacy["height"]) == (64, 48)
    assert abs(legacy["aspect"] - fixed["aspect"]) > 0.3


# ---------------------------------------------------------------------------
# 4. 批处理按逐张校正
# ---------------------------------------------------------------------------

def test_batch_corrects_twenty_images_per_item_and_writes(tmp_path):
    lab = mod.lab()
    items = lab.batch_records()
    out_dir = tmp_path / "export"
    report = mod.correct_batch(items, output_dir=out_dir)

    assert report["total"] == 20
    assert report["succeeded"] == 20
    assert report["failed"] == 0
    assert report["per_item"] is True
    assert [it["orientation_in"] for it in report["items"]] == lab.batch_orientations

    files = sorted(out_dir.iterdir())
    assert len(files) == 20
    for index, path in enumerate(files):
        image = Image.open(path)
        image.load()
        orientation = lab.batch_orientations[index]
        assert image.getexif().get(mod.ORIENTATION_TAG, 1) == 1
        assert image.size == mod.display_dimensions(160, 120, orientation)


def test_batch_continues_after_garbage_items():
    lab = mod.lab()
    report = mod.correct_batch([
        lab.sensor_record(6), None, "no/such/image-xyz.jpg",
        {"width": 0, "height": 0, "exif": {}}, 123,
    ])
    assert report["total"] == 5
    assert report["failed"] == 0
    assert len(report["items"]) == 5
    assert all(it["ok"] for it in report["items"])


def test_legacy_shared_batch_only_fixes_matching_first_orientation():
    lab = mod.lab()
    legacy = mod.legacy_batch_shared(lab.batch_records())
    assert legacy["shared_orientation"] == 6
    assert legacy["aligned"] == 3
    assert legacy["misaligned"] == 17
    fixed = mod.correct_batch(lab.batch_records())
    assert all(it["ok"] for it in fixed["items"])


# ---------------------------------------------------------------------------
# 5. 分享按已渲染位图
# ---------------------------------------------------------------------------

def test_share_payload_is_rendered_bitmap_without_orientation_dependency():
    img = mod.make_pattern_image(160, 120, seed=23)
    record = {"image": img, "width": 160, "height": 120,
              "exif": {mod.ORIENTATION_TAG: 6}}

    png_share = mod.render_share_bitmap(record, fmt="PNG")
    assert png_share["content_type"] == "image/png"
    assert png_share["raw_decoded_size"] == [120, 160]
    assert png_share["pixel_exact"] is True
    decoded = Image.open(io.BytesIO(png_share["data"]))
    decoded.load()
    gold = ImageOps.exif_transpose(_tagged(img, 6))
    assert mod.pixel_sha256(decoded) == mod.pixel_sha256(gold)

    jpg_share = mod.render_share_bitmap(record, fmt="JPEG")
    jpg = Image.open(io.BytesIO(jpg_share["data"]))
    jpg.load()
    assert jpg.size == (120, 160)
    assert jpg.getexif().get(mod.ORIENTATION_TAG, 1) == 1

    legacy = mod.legacy_share_original(record, fmt="JPEG")
    assert legacy["tag"] == 6
    assert legacy["raw_decoded_size"] == [160, 120]


# ---------------------------------------------------------------------------
# 6. 缓存按方向失效
# ---------------------------------------------------------------------------

def test_orientation_cache_keys_by_direction_and_invalidates():
    cache = mod.OrientationCache()
    cache.put("IMG_001", 6, "thumb-o6", fingerprint="h6")
    cache.put("IMG_001", 8, "thumb-o8", fingerprint="h8")
    assert cache.get("IMG_001", 6) == "thumb-o6"
    assert cache.get("IMG_001", 8) == "thumb-o8"

    assert cache.invalidate("IMG_001", orientation=6) == 1
    assert cache.get("IMG_001", 6) is None
    assert cache.get("IMG_001", 8) == "thumb-o8"

    assert cache.invalidate("IMG_001") == 1
    assert cache.get("IMG_001", 8) is None
    assert cache.stats()["stale_served"] == 0

    cache.put("IMG_001", 1, "thumb-final", fingerprint="h1")
    assert cache.get("IMG_001", 1) == "thumb-final"


def test_id_only_legacy_cache_serves_stale_after_rotation():
    legacy_cache = mod.LegacyIdCache()
    legacy_cache.put("IMG_001", {"sha256": "old-direction"})
    assert legacy_cache.get("IMG_001")["sha256"] == "old-direction"
    assert legacy_cache.invalidate("IMG_001") == 0


def test_invalidate_image_cache_helper_uses_given_cache():
    cache = mod.OrientationCache()
    cache.put("k", 6, "v")
    result = mod.invalidate_image_cache("k", cache=cache)
    assert result["removed"] == 1
    assert cache.get("k", 6) is None


# ---------------------------------------------------------------------------
# 生命周期管线入口
# ---------------------------------------------------------------------------

def test_build_reports_six_requirements():
    report = mod.build_exif(1)
    assert report["all_requirements_met"] is True
    assert report["summary"] == {"requirements_met": 6, "total": 6}
    assert all(item["ok"] for item in report["canonical_requirements"])
    assert report["plan"]["orientation"] == 6
    assert report["plan"]["swap"] is True
    assert (report["plan"]["width"], report["plan"]["height"]) == (64, 96) or \
        (report["plan"]["width"], report["plan"]["height"]) == (120, 160)


def test_validate_detects_all_problem_codes():
    report = mod.validate_exif(1)
    assert report["validated"] is True
    assert report["clean_passes"] is True
    assert report["bad_cases_rejected"] is True
    codes = set(report["issue_codes"])
    assert {"orientation-missing", "orientation-invalid", "canvas-not-swapped",
            "stale-tag-after-save", "thumb-mismatch", "cache-orientation-stale"} <= codes
    assert mod.validate_record({"width": 10, "height": 20,
                                "exif": {274: 6}, "render_width": 20,
                                "render_height": 10}) == []


def test_metrics_counts():
    report = mod.metrics_exif(1)
    metrics = report["metrics"]
    assert metrics["total"] == 5
    assert metrics["missing"] == 1
    assert metrics["invalid"] == 1
    assert metrics["swapped"] == 2
    assert metrics["by_orientation"] == {1: 1, 6: 1, 8: 1}
    assert report["all_requirements_met"] is True


def test_audit_flags_exactly_six_legacy_codes_and_clean_set_passes():
    report = mod.audit_exif(1)
    assert report["findings_count"] == 6
    assert report["all_six_codes_found"] is True
    assert report["codes"] == [mod.AUDIT_CODES[key] for key in mod.RULE_KEYS]
    assert report["clean_passes"] is True
    assert report["clean_violations"] == []
    assert report["all_requirements_met"] is True


def test_fallback_always_safe():
    report = mod.fallback_exif(1)
    assert report["all_safe"] is True
    assert report["count"] == len(report["probes"])
    for probe in report["probes"]:
        assert probe["width"] >= 1 and probe["height"] >= 1
        assert probe["orientation"] == 1


def test_determinism_reports_stable_hashes():
    report = mod.determinism_exif(1)
    assert report["deterministic"] is True
    assert report["identical"] is True
    assert report["idempotent"] is True
    assert report["entry_report_stable"] is True
    assert len(set(report["pixel_hashes"])) == 1
    assert len(set(report["report_hashes"])) == 1


def test_replay_custom_sequence_trace():
    out = mod.run_replay([
        {"op": "load", "image": {"width": 100, "height": 200, "exif": {274: 1}}},
        {"op": "rotate"},                 # 1 -> 6
        {"op": "save"},                   # 烘焙 o=6：画布交换为 200x100，标记清 1
        {"op": "load", "image": {"width": 100, "height": 200, "exif": {274: 6}}},
        {"op": "share", "fmt": "PNG"},
    ])
    assert [step["orientation"] for step in out["trace"]] == [1, 6, 1, 6, 6]
    saved = out["trace"][2]
    assert (saved["width"], saved["height"]) == (200, 100)
    assert saved["orientation"] == 1


def test_replay_canonical_lifecycle_report():
    report = mod.replay_exif(1)
    assert report["all_requirements_met"] is True
    assert report["checks_passed"] == report["checks_total"] == 6
    orientations = [step.get("orientation") for step in report["trace"]]
    assert orientations[:4] == [6, 6, 3, 1]
    assert report["batch_summary"]["succeeded"] == 20
    assert report["cache_stats"]["stale_served"] == 0
