"""Write the benchmark results (reports/metrics.json) into README.md between the RESULTS markers."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports" / "metrics.json").read_text())
res = m["results"]
best = max(res, key=lambda k: (res[k]["rank1"], -res[k]["eer"]))

lines = [
    f"Cross-session protocol on **{m['palms']} palms**: {m['gallery_images']:,} enrolment images (session 1), "
    f"{m['probe_images']:,} test images taken on another day (session 2). Produced by the "
    "[`Benchmark`](.github/workflows/benchmark.yml) workflow on a GitHub-hosted CPU runner "
    f"({m['total_minutes']} min end to end).",
    "",
    "| Method | Rank-1 | Rank-5 | EER | TAR @ FAR 0.1% |",
    "|---|---|---|---|---|",
]
for name, r in res.items():
    b = "**" if name == best else ""
    lines.append(f"| {b}{name}{b} | {b}{100 * r['rank1']:.2f}%{b} | {100 * r['rank5']:.2f}% | "
                 f"{100 * r['eer']:.2f}% | {100 * r['tar@far=1e-3']:.2f}% |")
lines += ["", f"**Enrolment images needed** ({m.get('few_shot_features', 'best MobileNetV3 features')}):", "",
          "| Images per palm | Cosine template rank-1 | Linear SVM rank-1 |", "|---|---|---|"]
for r in m["few_shot"]:
    svm = f"{100 * r['svm_rank1']:.2f}%" if "svm_rank1" in r else "–"
    lines.append(f"| {r['images_per_palm']} | {100 * r['cosine_rank1']:.2f}% | {svm} |")
lines += [
    "",
    '<p align="center">',
    '  <img src="reports/figures/cmc.png" width="48%">',
    '  <img src="reports/figures/det.png" width="48%">',
    "</p>",
    '<p align="center">',
    '  <img src="reports/figures/few_shot.png" width="44%">',
    '  <img src="reports/figures/samples.png" width="40%">',
    "</p>",
]
readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
block = "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n<!-- RESULTS:END -->"
readme.write_text(re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda _: block, text, flags=re.S),
                  encoding="utf-8")
print(f"README updated; best: {best}")
