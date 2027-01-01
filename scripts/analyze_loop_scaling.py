"""Regenerate scaling diagnostics from the project summaries and captured loop trajectories."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/test-time-looping/scaling'


def load(file):
    return json.loads(file.read_text())


def width_check():
    root = ROOT / 'output/darcy32-parameters'
    sweep = load(root/'five-widths.json')
    result = {}
    widths = [4, 8, 16, 32, 64]
    for arm in ['S1x4', 'U1', 'U4']:
        xs = np.array([sweep['widths'][str(w)][arm]['parameters'] for w in widths])
        cases = np.array([[load(root/f'w{w}/heldout/{arm}-seed{s}.json')['per_case']
                           for s in sweep['seeds']] for w in widths])
        assert cases.shape == (5,3,200)
        ys = cases.mean((1,2))
        np.testing.assert_allclose(ys, [sweep['widths'][str(w)][arm]['mean_error'] for w in widths])
        x = np.log(xs)
        weights = (x-x.mean())/np.sum((x-x.mean())**2)
        def exponent(y):
            return float(-np.log(y) @ weights)
        rng = np.random.default_rng(0)
        slopes = []
        for _ in range(5000):
            i,j = rng.integers(3,size=3), rng.integers(200,size=200)
            slopes.append(exponent(cases[:, i[:,None], j].mean((1,2))))
        rmse = {}
        for form in ['power', 'log_linear', 'flat']:
            predictions = []
            for i in range(len(xs)):
                mask = np.arange(len(xs)) != i
                if form == 'power':
                    p = np.exp(np.polyval(np.polyfit(x[mask],np.log(ys[mask]),1), x[i]))
                elif form == 'log_linear':
                    p = np.polyval(np.polyfit(x[mask],ys[mask],1),x[i])
                else:
                    p = ys[mask].mean()
                predictions.append(p)
            rmse[form] = float(np.sqrt(np.mean((np.array(predictions)-ys)**2)))
        result[arm] = dict(parameters=xs.tolist(), mean_error=ys.tolist(), alpha=exponent(ys),
                           alpha_ci=np.percentile(slopes,[2.5,97.5]).tolist(), leave_width_out_rmse=rmse)
    return result


def loop_check():
    old = load(OUT.parent/'lt1-lt4.json')
    new = load(OUT.parent/'followups/conditioning/summary.json')
    result = {}
    for arm in ('LRI','LRI-W','AC'):
        old_arm = 'LRI' if arm == 'AC' else arm
        f = old['flops'][old_arm] if arm != 'AC' else load(OUT.parent/'followups/conditioning/flops.json')[arm]
        slope = f['2']-f['1']
        base = f['1']-slope
        assert all(v == base+int(k)*slope for k,v in f.items())
        stats = dict(fixed_flops=base, step_flops=slope)
        for level in ['c4_g33', 'c32_g33']:
            curve = new['levels'][level]['mean_error'][arm] if arm=='AC' else old['mean_error'][arm][level]
            k = np.array([1,2,4,8])
            power, intercept = np.polyfit(np.log(k),np.log([curve[str(i)] for i in k]),1)
            stats[level] = dict(fit_1_to_8_alpha=-power, predicted_32=np.exp(intercept)*32**power,
                                actual=curve, relative_change_8_to_32=curve['32']/curve['8']-1)
        result[arm]=stats
    return result


def late_check(file):
    meta = load(file.with_suffix('.json'))
    out = {}
    with np.load(file) as traces:
        for k in traces.files:
            v = traces[k].astype(float)
            assert v.shape == (3,32,256,5) and np.isfinite(v).all()
            y = v.mean((0,1))
            fit_steps = np.arange(16,65)
            test_steps = np.arange(65,257)
            train = np.log(y[fit_steps-1,2])
            pred = {name: np.exp(np.polyval(np.polyfit(fn(fit_steps),train,1), fn(test_steps)))
                    for name,fn in [('power',np.log),('exponential',lambda x:x)]}
            pred['reciprocal'] = 1/test_steps
            truth = y[test_steps-1,2]
            mape = {name: float(abs(values/truth-1).mean()) for name,values in pred.items()}
            slopes = np.polyfit(np.log(test_steps), np.log(y[64:,:4]), 1)[0]
            # Paired endpoint change, not an assumption of 192 independent observations.
            vals = v[:,:,[63,255],2]
            rng = np.random.default_rng(0)
            s = rng.integers(3,size=(5000,3))
            i = rng.integers(32,size=(5000,32))
            boot = vals[s[:,:,None],i[:,None,:]].mean((1,2))
            beta = np.log(boot[:,0]/boot[:,1])/np.log(4)
            out[k] = dict(metrics=meta['fields'], mean={int(t):y[t-1].tolist() for t in (4,8,16,32,64,128,256)},
                          late_loglog_slopes=slopes.tolist(), change_factor_64_to_256=(y[255]/y[63]).tolist(),
                          beta_endpoints=float(np.log(y[63,2]/y[255,2])/np.log(4)),
                          beta_endpoints_ci=np.percentile(beta,[2.5,97.5]).tolist(),
                          relative_update_mape_65_to_256=mape)
    return out


if __name__=='__main__':
    results = dict(width=width_check(),loops=loop_check(),noise_off=late_check(OUT/'traces.npz'),
                   noise_on=late_check(OUT/'traces_noise.npz'))
    (OUT/'scaling.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
