
import argparse, os, numpy as np

def find_threshold(scores, labels, target_far=1e-4):
    neg = scores[labels==0]
    if len(neg)==0: return None
    return float(np.quantile(neg, 1.0-target_far))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default="outputs/embeddings")
    ap.add_argument("--fars", nargs="+", type=float, default=[1e-3,1e-4])
    args = ap.parse_args(argv)

    # Build positive/negative pairs via cosine similarity within split (naive sampling)
    def cos(a,b): return (a*b).sum(-1)/ (np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1) + 1e-9)

    Z_val = np.load(os.path.join(args.emb_dir, "val_dev_emb.npy"))
    Y_val = np.load(os.path.join(args.emb_dir, "val_dev_lab.npy"))
    Z_te  = np.load(os.path.join(args.emb_dir, "test_unseen_emb.npy"))
    Y_te  = np.load(os.path.join(args.emb_dir, "test_unseen_lab.npy"))

    rng = np.random.default_rng(0)
    def sample_pairs(Z, Y, K=5000):
        N = len(Y); idx1 = rng.integers(0, N, K); idx2 = rng.integers(0, N, K)
        s = cos(Z[idx1], Z[idx2]); l = (Y[idx1]==Y[idx2]).astype(np.int32)
        return s, l

    s_val, l_val = sample_pairs(Z_val, Y_val, 10000)
    s_te,  l_te  = sample_pairs(Z_te,  Y_te,  20000)

    for far in args.fars:
        th = find_threshold(s_val, l_val, far)
        TAR = float((s_te[l_te==1] >= th).mean())
        FAR = float((s_te[l_te==0] >= th).mean())
        print({"FAR_target": far, "threshold": th, "TAR": TAR, "FAR_obs": FAR})

if __name__ == "__main__":
    main()
