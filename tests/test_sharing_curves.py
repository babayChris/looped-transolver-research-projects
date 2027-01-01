"""Check log parsing, agreement with the validated merge and diagnostic outputs."""
import csv
import hashlib
import json

import numpy as np
import pytest

from scripts import sharing_curves as curves


LOG = ("warning from torch\n\r  0%| | [train_loss=9.9]Epoch 0 train loss: 1.12345678, "
       "val loss mse: 1.0, val loss l2re: 0.57\n\r"
       " 25%| | [val_loss_l2re=0.57]Epoch 1 train loss: 5.234e-1\n"
       "Epoch 2 train loss: 0.4, val loss mse: 0.25, val loss l2re: 0.34\n"
       "Epoch 3 train loss: 0.3, val loss mse: 0.21, val loss l2re: 0.22\n"
       "Time elapsed: 174.00 seconds\n")
FINAL = dict(train_loss=.3, val_loss_mse=.21, val_loss_l2re=.22)


def test_full_precision_and_validation_schedule():
    result = curves.parse_log(LOG, 4, 2, FINAL)
    np.testing.assert_array_equal(result[:, 0], [1.12345678, .5234, .4, .3])
    assert np.isnan(result[1, 1:]).all()
    np.testing.assert_array_equal(result[[0, 2, 3], 2], [.57, .34, .22])


@pytest.mark.parametrize("text", [
    LOG + LOG, LOG.split("Epoch 3")[0], LOG.replace("Epoch 1", "Epoch 2"),
    LOG.replace("5.234e-1", "nan"), LOG.replace("5.234e-1", "-1"),
    LOG.replace("0.57\n", "inf\n"), LOG.replace(", val loss mse: 0.25, val loss l2re: 0.34", ""),
    LOG.replace("5.234e-1", "0.4, val loss mse: 0.2, val loss l2re: 0.3"),
    LOG.replace(", val loss l2re: 0.34", ""), LOG.replace("Epoch 0", "Epoch 1"),
])
def test_invalid_progressions(text):
    with pytest.raises(ValueError):
        curves.parse_log(text, 4, 2, FINAL)


@pytest.mark.parametrize("field", curves.METRICS)
def test_final_trainer_record_must_agree(field):
    with pytest.raises(ValueError, match="trainer JSON"):
        curves.parse_log(LOG, 4, 2, {**FINAL, field: FINAL[field] + .000001})


def synthetic_jobs(tmp):
    """All 12 histories, using an analytic example with exactly 51 validation points."""
    def write(path, data):
        text = data if isinstance(data, str) else json.dumps(data)
        path.write_text(text)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    output = tmp / "analysis"
    output.mkdir()
    plan = dict(epochs=500, seeds=[0, 1, 2], val_iter=10, blocks=[8, 4, 2, 1])
    workers, folders, merged = [], [], {}
    for s in plan["seeds"]:
        folder = tmp / f"seed{s}"
        folder.mkdir()
        folders.append(folder)
        checks = {"design.json": write(folder / "design.json", {"actual_worker_seed": s})}
        for k in plan["blocks"]:
            lines = []
            for e in range(500):
                loss = (1 + s / 10) * (1 / (1 + e) + .04 / k)
                line = f"[train_loss=9]Epoch {e} train loss: {loss}"
                if e % 10 == 0 or e == 499:
                    l2 = .6 * loss**.5
                    line += f", val loss mse: {loss}, val loss l2re: {l2}"
                lines.append(line)
            tag = f"k{k}_s{s}"
            record = {"trainer_log": dict(train_loss=loss, val_loss_mse=loss, val_loss_l2re=l2)}
            checks[tag + ".log"] = write(folder / (tag + ".log"), "\n\r".join(lines))
            checks[tag + ".json"] = write(folder / (tag + ".json"), record)
            merged[tag + ".json"] = write(output / (tag + ".json"), record)
        workers.append(dict(actual_worker_seed=s, results_sha256=checks))
    merged["design.json"] = write(output / "design.json", dict(workers=workers, plan=plan))
    write(output / "results_sha256.json", merged)
    return folders[::-1], output


def test_full_planned_output(tmp_path):
    pytest.importorskip("matplotlib")
    inputs, output = synthetic_jobs(tmp_path)
    curves.write_curves(inputs, output)
    with (output / "curves.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 2000
    assert [int(r["epoch"]) for r in data[:500]] == list(range(500))
    assert [int(r["epoch"]) for r in data[:500] if r["val_mse_mean"]] == [*range(0, 500, 10), 499]
    assert data[1]["val_relative_l2_mean"] == ""
    assert float(data[0]["train_mse_mean"]) == pytest.approx(1.005 * 1.1)
    assert float(data[0]["train_mse_seed_0"]) == pytest.approx(1.005)
    assert float(data[0]["val_relative_l2_seed_2"]) == pytest.approx(.6 * (1.005 * 1.2)**.5)
    assert (output / "curves.png").read_bytes().startswith(b"\x89PNG")


def test_modified_log_rejected_before_writing(tmp_path):
    inputs, output = synthetic_jobs(tmp_path)
    (inputs[0] / "k8_s2.log").write_text(LOG)
    with pytest.raises(ValueError, match="Digest"):
        curves.write_curves(inputs, output)
    assert not list(output.glob("curves.*"))
