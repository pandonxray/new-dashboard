from src.metric_metadata import resolve_metric_metadata


def test_metric_metadata_applies_source_defaults_and_family_overrides():
    fei = resolve_metric_metadata("manual", "FEI07", label="FEI 07")
    spread = resolve_metric_metadata("portfolios", "FEI_MOPJ_07", label="FEI-MOPJ 07")
    downstream = resolve_metric_metadata("downstream", "下游综合利润")

    assert fei["unit"] == "美元/吨"
    assert fei["source_label"] == "Manual外盘"
    assert spread["unit"] == "美元/吨"
    assert downstream["unit"] == "元/吨"
    assert downstream["frequency"] == "工作日"


def test_metric_metadata_supports_frequency_specific_lag_tolerance():
    inventory = resolve_metric_metadata("manual", "港口库存")

    assert inventory["frequency"] == "周度"
    assert inventory["lag_tolerance_days"] == 9
