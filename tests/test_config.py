import json

from voxbridge import config


def test_round_trip():
    cfg = config.Config(translate=False, source="mic", device_name="Micro été")
    config.save(cfg)
    assert config.load() == cfg


def test_damaged_or_foreign_values_fall_back_to_defaults(home):
    path = home / "config.json"
    path.write_text("{broken")
    assert config.load() == config.Config()
    path.write_text(json.dumps({"translate": "yes", "source": "radio", "unknown": 1}))
    assert config.load() == config.Config()
