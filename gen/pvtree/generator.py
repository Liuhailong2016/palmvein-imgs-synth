
import argparse, json
import numpy as np
from pathlib import Path

def _proj_view(rng, H, W):
    D = np.clip(rng.normal(2.0, 0.6, size=(H, W)), 0, 5).astype(np.float32)
    M = (rng.random((H, W)) > 0.85).astype(np.uint8)
    I = (M * (1.0 / (1.0 + D * 0.25))).astype(np.float32)
    I = (np.clip(I, 0, 1) * 255).astype(np.uint8)
    return I, D, M

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-id", type=int, default=200)
    ap.add_argument("--views", type=int, default=5)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    splits_path = Path("data")/ "splits.json"; splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val_dev": [], "test_unseen": []}

    H = W = args.size
    for pid in range(args.num_id):
        split = "train" if pid < int(args.num_id*0.8) else ("val_dev" if pid < int(args.num_id*0.9) else "test_unseen")
        for v in range(args.views):
            I, D, M = _proj_view(rng, H, W)
            rec = {"path": f"{pid:06d}_{v:02d}.npz", "pid": pid, "vid": v, "domain": int(rng.integers(0, 3)), "split": split}
            np.savez_compressed(out/rec["path"], I=I, D=D, M=M, pid=pid, vid=v, domain=rec["domain"])
            splits[split].append({"path": str((out/rec["path"]).as_posix()), "pid": pid, "vid": v, "domain": rec["domain"]})

    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    print(f"Generated {args.num_id*args.views} samples to {out}. Splits at {splits_path}")

if __name__ == "__main__":
    main()
