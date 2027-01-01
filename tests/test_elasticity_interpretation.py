import numpy as np
import pytest
import torch

pytest.importorskip("timm")
pytest.importorskip("tqdm")
from scripts.probe_elasticity import fit_probes
from scripts.patch_elasticity import swap
from scripts.analyze_layers import summarize


def test_site_baseline_and_visible_stress_deviation():
    rng=np.random.default_rng(234)
    n_train=24
    n=32
    xy=rng.normal(size=(1,4,2))
    z=rng.normal(size=(n,4,1))
    h=np.tile(xy,(9,n,1,1))
    h[2:,:,:,:1]+=z
    truth=12*xy[:,:,:1]+3*z
    sse,denom,example,signal=fit_probes(h,truth,n_train,step=7)
    skill=1-sse.sum(1)/denom.sum(0)
    assert np.allclose(skill[:2],0,atol=1e-12)
    assert skill[2,0]>.9999 and skill[10,0]>.9999
    # Update 3 is zero despite the signal remaining in its output state.
    assert abs(skill[11,0])<1e-10
    moved=truth.copy()
    moved[n_train:]+=50
    _,_,other,shifted=fit_probes(h,moved,n_train,step=9)
    np.testing.assert_allclose(example,other,atol=1e-11)
    np.testing.assert_allclose(shifted,signal+50)


def test_state_and_update_transfers_are_distinct_and_local():
    fixed=torch.tensor([1,3])
    source=[torch.full((2,5,3),v) for v in (2.,5.)]
    donor=[torch.full((2,5,3),v) for v in (10.,17.)]
    for delta,expected in ((True,9.),(False,17.)):
        out=swap(source,donor,fixed,0,delta)
        assert torch.all(out[:,fixed]==expected)
        assert torch.all(out[:,[0,2,4]]==5)
        assert torch.all(source[1]==5) and torch.all(donor[1]==17)


def test_paired_bootstrap_ratios_use_same_geometry_and_seed_counts():
    baseline=np.arange(1.,22.).reshape(3,7,1)
    summary=summarize(np.concatenate([baseline*.31,-baseline],-1),baseline)
    for record,value in zip(summary,(.31,-1.)):
        np.testing.assert_allclose(list(record.values()),value,atol=1e-12)
