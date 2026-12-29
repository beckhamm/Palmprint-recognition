import json

from palmprint.data import index_tongji
from palmprint.recognizer import PalmRecognizer
from palmprint.run import run


def test_end_to_end_on_synthetic(synth_root, tmp_path):
    m = run(index_tongji(synth_root), tmp_path, variants=("small",), weights=None, few_shot=(1, 3))
    assert m["palms"] == 6 and m["probe_images"] == 18
    cc = m["results"]["CompCode (Gabor, 2004 baseline)"]
    assert cc["rank1"] >= 0.8  # synthetic palms are easy; this is a wiring check, not a benchmark
    assert {f.name for f in (tmp_path / "figures").iterdir()} >= {"cmc.png", "det.png", "few_shot.png", "samples.png"}
    assert json.loads((tmp_path / "metrics.json").read_text())["few_shot"][0]["images_per_palm"] == 1


def test_recognizer_api(synth_root):
    s = index_tongji(synth_root)
    gal = [x for x in s if x.session == 1]
    prb = [x for x in s if x.session == 2][:3]
    rec = PalmRecognizer("small", weights=None).enroll([x.path for x in gal], [x.identity for x in gal])
    out = rec.identify([x.path for x in prb], top=2)
    assert len(out) == 3 and all(len(r) == 2 for r in out)
