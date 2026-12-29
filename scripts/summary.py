"""Render reports/metrics.json as a Markdown table (used for the GitHub Actions job summary)."""
import json
import sys

m = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "reports/metrics.json"))
print(f"### Palmprint benchmark: {m['palms']} palms, {m['gallery_images']} gallery / "
      f"{m['probe_images']} probe images\n")
print("| Method | Rank-1 | Rank-5 | EER | TAR @ FAR 0.1% |\n|---|---|---|---|---|")
for name, r in m["results"].items():
    print(f"| {name} | {100 * r['rank1']:.2f}% | {100 * r['rank5']:.2f}% | {100 * r['eer']:.2f}% | "
          f"{100 * r['tar@far=1e-3']:.2f}% |")
print("\n| Enrolment images per palm | Cosine rank-1 | SVM rank-1 |\n|---|---|---|")
for r in m["few_shot"]:
    svm = f"{100 * r['svm_rank1']:.2f}%" if "svm_rank1" in r else "n/a"
    print(f"| {r['images_per_palm']} | {100 * r['cosine_rank1']:.2f}% | {svm} |")
print(f"\nRuntime: {m['total_minutes']} min")
