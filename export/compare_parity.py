import sys
import numpy as np
import torch

ref = torch.load(sys.argv[1])
if "--write-ids" in sys.argv:
    path = sys.argv[sys.argv.index("--write-ids") + 1]
    open(path, "w").write("\n".join(" ".join(map(str, r["token_ids"])) for r in ref) + "\n")
    print(f"wrote {len(ref)} prompts to {path}")
    sys.exit(0)

got = np.fromfile(sys.argv[2], dtype=np.float32).reshape(len(ref), -1)
n_vocab = len(ref[0]["next_token_logits"])
worst_diff, worst_cos, mism = 0.0, 1.0, 0
print(f"{'prompt':34s} {'max|diff|':>9s} {'cosine':>8s} {'top1':>6s}")
for i, r in enumerate(ref):
    a, b = r["next_token_logits"].numpy(), got[i][:n_vocab]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    d = float(np.abs(a - b).max()); ok = int(a.argmax()) == int(b.argmax())
    worst_diff, worst_cos, mism = max(worst_diff, d), min(worst_cos, cos), mism + (not ok)
    print(f"{r['prompt'][:32]!r:34s} {d:9.4f} {cos:8.5f} {str(ok):>6s}")
print(f"\nworst max|diff| {worst_diff:.4f} | worst cosine {worst_cos:.5f} | top-1 mismatches {mism}/{len(ref)}")
