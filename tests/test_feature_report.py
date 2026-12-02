"""Label-free feature prevalence report."""

import numpy as np

from scripts.feature_report import build_report


def test_build_report_sections():
    rng = np.random.default_rng(0)
    per_person = {}
    for pid in ("P001", "P002"):
        f = rng.normal(size=(50, 37)).astype(np.float32)
        f[:, 30] = rng.integers(0, 3, 50)
        f[:, 34:] = rng.integers(0, 2, (50, 3))
        f[:10, [20, 21, 22, 23, 29]] = np.nan     # roll undefined
        f[5:15, [32, 33]] = np.nan                 # no dominant rhythm
        per_person[pid] = f
    cuts = np.nanpercentile(np.concatenate(list(per_person.values()))[:, :34], [20, 40, 60, 80], axis=0)
    report = build_report(per_person, cuts)
    assert "2 training people, 100 windows" in report
    assert "There is a still period." in report
    assert "| 30 | The number of movement peaks is .... |" in report
    assert "## Levels" in report
    assert "## Undefined features" in report and "Wrist roll is undefined." in report
    assert "## Levels" not in build_report(per_person, None)
    assert "| 20.0% |" in report                    # 10 of 50 windows per person without roll
