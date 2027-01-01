"""Build a portable HTML report using a Markdown narrative and local measurement CSV."""
from pathlib import Path
import csv
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/"docs/test-time-looping"
OUT=ROOT/"output/test-time-looping/sharing/layers"


def interactive():
    data={}
    with (OUT/"ablation.csv").open() as stream:
        for r in csv.DictReader(stream):
            action=r['intervention']
            v=data.setdefault(r['blocks'],{}).setdefault(r['metric'],{}).setdefault(action,[])
            expected=0 if action=="intact" else len(v)+1
            assert expected==int(r['call'])
            v.append([float(r[key])*100 for key in ("mean","low","high")])
    assert set(data)=={"8","4","2","1"}
    for model in data.values():
        assert len(model)==4
        for metric in model.values():
            assert sorted(map(len,metric.values()))==[1,8,8,8,8]
    return (DOCS/"layer-interaction.html").read_text().replace("__ABLATION_JSON__",json.dumps(data,allow_nan=False))


def main():
    html=subprocess.check_output(["pandoc","layer-results.md","--from=gfm","--to=html5",
           "--standalone","--embed-resources","--metadata","pagetitle=Inside Transolver++ · Block sensitivity and stress",
           "--metadata","lang=en","--include-in-header=allocation-style.html"],text=True,cwd=DOCS)
    assert html.count("<!--EXPLORER-->")==1
    (DOCS/"layer-results.html").write_text(html.replace("<!--EXPLORER-->",interactive()))


if __name__=="__main__":
    main()
