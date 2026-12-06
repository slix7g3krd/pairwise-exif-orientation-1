import pytest
import mobile.exif as mod

CASES = [
    ("exf_read_orientation", (1,)),
    ("exf_rewrite_pixels", (1,)),
    ("exf_thumb_final", (1,)),
    ("exf_batch_correct", (1,)),
    ("exf_share_bitmap", (1,)),
    ("exf_cache_invalidate", (1,)),
    ("load_exif", (1,)),
    ("build_exif", (1,)),
    ("render_exif", (1,)),
    ("validate_exif", (1,)),
    ("metrics_exif", (1,)),
    ("audit_exif", (1,)),
    ("fallback_exif", (1,)),
    ("determinism_exif", (1,)),
    ("replay_exif", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
