import json
import math
from scripts.utils.strict_json import dumps_strict, restore_nonfinite


def test_nonfinite_roundtrip_preserves_missing_and_infinite_values():
    original = {"values": [None, float("nan"), float("inf"), -float("inf"), 1.25]}
    encoded = dumps_strict(original)
    parsed = json.loads(encoded, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    restored = restore_nonfinite(parsed)
    assert restored["values"][0] is None
    assert math.isnan(restored["values"][1])
    assert restored["values"][2:] == [float("inf"), -float("inf"), 1.25]
    assert "_nonfinite_values" not in restored


def test_finite_json_has_no_extra_fields():
    assert json.loads(dumps_strict({"value": 2})) == {"value": 2}


def test_reserved_metadata_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        dumps_strict({"_nonfinite_values": []})


def test_json_keys_follow_standard_encoding():
    assert json.loads(dumps_strict({"nested": {None: 1, True: 2, 3: 4}})) == {
        "nested": {"null": 1, "true": 2, "3": 4}
    }
