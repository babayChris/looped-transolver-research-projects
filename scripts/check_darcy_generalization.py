"""Frozen-checkpoint generalization audit on previously unused official Darcy32 cases."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.data import load_dataset, sha256
from looped_transolver.experiment import evaluate, paired_bootstrap, write_json
from looped_transolver.reference_benchmark import RUN, WIDTHS, CONFIG, DEVICE
from looped_transolver.research_models import Reference


def main():
    torch.set_num_threads(4)
    data = load_dataset(ROOT / CONFIG["data"], include_test=True, train_cases=384, test_start=400, test_cases=600)
    assert data["manifest"]["test_source_indices"] == list(range(400, 1000))
    # Recover the binary coefficient from train-only pointwise standardization.
    def masks(split):
        raw = data[split][0][:,:,2:] * data["normalization"]["a_std"] + data["normalization"]["a_mean"]
        return (raw.squeeze(-1).numpy() > 1.5)
    train, fresh = masks("train"), masks("test")
    distance = cdist(fresh, train, metric="hamming").min(axis=1)
    grids = fresh.reshape(-1,32,32)
    boundaries = ((grids[:,1:] != grids[:,:-1]).sum(axis=(1,2)) +
                  (grids[:,:,1:] != grids[:,:,:-1]).sum(axis=(1,2))) / (2*31*32)
    errors = {}
    for family,width in WIDTHS.items():
        errors[family] = {s:[] for s in ("train","val","previous","test")}
        for seed in CONFIG["seeds"]:
            directory = RUN/f"{family}-{seed}"
            prior = json.loads((directory/"heldout.json").read_text())
            assert prior["checkpoint_sha256"] == sha256(directory/"best.pt")
            model = Reference(family,width).to(DEVICE)
            model.load_state_dict(torch.load(directory/"best.pt",map_location=DEVICE,weights_only=True))
            errors[family]["previous"].append(prior["per_case"])
            for split in ("train","val","test"):
                loader = DataLoader(TensorDataset(*data[split]),batch_size=8)
                # All three references are deterministic in evaluation mode.
                result = evaluate(model,loader,data["normalization"],DEVICE,[1001])
                errors[family][split].append(result["per_case"])
    summary = {f:{s:float(np.mean(err)) for s,err in splits.items()} for f,splits in errors.items()}
    fno,unet = [np.asarray(errors[f]["test"]) for f in ("FNO","U-Net")]
    diagnostics = {}
    for name,feature in (("nearest_train_hamming",distance),("interface_fraction",boundaries)):
        bins = np.array_split(np.argsort(feature,kind="stable"),4)
        diagnostics[name] = [dict(n=len(idx),minimum=float(feature[idx].min()),maximum=float(feature[idx].max()),
                                  unet=float(unet[:,idx].mean()),fno=float(fno[:,idx].mean())) for idx in bins]
    report=dict(means=summary, fresh_unet_vs_fno=paired_bootstrap(fno,unet), quartiles=diagnostics,
                train_duplicates_in_fresh=int((distance==0).sum()), unique_fresh=len(np.unique(fresh,axis=0)),
                fresh_indices=[400,999], errors_by_seed_and_case=errors)
    write_json(ROOT/"output/darcy-generalization.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="errors_by_seed_and_case"},indent=2))


if __name__=="__main__":
    main()
