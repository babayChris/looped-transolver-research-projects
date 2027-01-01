import numpy as np
import pytest
from scripts.analyze_direct_sharing import paired_draws, summarize


def fixture_data():
    plan = dict(blocks=[8,4,2,1], seeds=[1,2,3], draws=[100,101], splits={"test":[30,38]},
                bootstrap={"replicates":1000,"seed":42})
    records = {(k,s):dict(permutation_sha256=str(s), final_rng_sha256=str(12+s), updates=42,
                          expanded=85, unique=5+k*10, condition_embedding=1, active_parameters=4+k*10,
                          seconds=12.4, sequence=[i%k for i in range(8)])
               for s in plan["seeds"] for k in plan["blocks"]}
    base = np.arange(1., 1+3*2*8).reshape(3,2,8)
    return np.stack([base,base*1.01,base*.96,base*1.04]), plan, records


def test_relative_change_paired_seeds_and_cases():
    errors, plan, records = fixture_data()
    rows = summarize(errors, plan, records)
    assert [r["outcome"] for r in rows] == ["reference","retained","retained","exceeds margin"]
    assert rows[2]["pattern"] == "ABABABAB"
    assert rows[2]["reduction"] == pytest.approx(1 - 25/85)
    for k in ("relative_change", "change_low", "change_high"):
        np.testing.assert_allclose([r[k] for r in rows], [0, .01, -.04, .04], atol=1e-14)


def test_identical_evaluation_draws_do_not_narrow_intervals():
    errors, *_ = fixture_data()
    np.testing.assert_allclose(paired_draws(errors, 20, 41),
                               paired_draws(np.repeat(errors, 3, axis=2), 20, 41))


def test_mismatched_training_and_nonfinite_cases_rejected():
    errors, plan, records = fixture_data()
    records[4,2]["permutation_sha256"] = "other"
    with pytest.raises(ValueError, match="permutation"):
        summarize(errors, plan, records)
    errors[0,0,0,0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        paired_draws(errors,20,42)
