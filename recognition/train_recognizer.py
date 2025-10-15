
import argparse, yaml, os, json
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from models.densenet_se_dropblock import DenseNet161_SE_DropBlock
from models.heads import ArcFace
from losses import CompositeLoss

class NPZDataset(Dataset):
    def __init__(self, root, split='train', channels=('I','D')):
        self.files = []
        all_files = [f for f in os.listdir(root) if f.endswith('.npz')]
        def pid_of(fn): return int(fn.split('_')[0])
        if split=='train': sel = [f for f in all_files if pid_of(f)%10<8]
        elif split=='val_dev': sel = [f for f in all_files if pid_of(f)%10==8]
        else: sel = [f for f in all_files if pid_of(f)%10==9]
        self.files = [os.path.join(root, f) for f in sel]
        self.channels = channels
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        z = np.load(self.files[idx])
        imgs = []
        for c in self.channels:
            if c in z.files:
                arr = z[c]
                if arr.dtype == np.uint8: arr = arr.astype(np.float32)/255.0
                imgs.append(arr[None])
        if not imgs:
            imgs = [z['I'][None].astype(np.float32)/255.0]
        x = np.concatenate(imgs, 0)
        pid = int(z['pid']) if 'pid' in z.files else 0
        return torch.from_numpy(x), torch.tensor(pid % 5000, dtype=torch.long)  # clamp classes

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/example_recognition.yaml")
    ap.add_argument("--stage", choices=["pretrain","finetune"], default="pretrain")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.cfg))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = cfg['data']['synth_roots'][0]
    chs = tuple(cfg['data']['channels'])

    # Data
    dl_train = DataLoader(NPZDataset(root, 'train', chs), batch_size=cfg['trainer']['batch_size'], shuffle=True, num_workers=cfg['data']['num_workers'])
    dl_val   = DataLoader(NPZDataset(root, 'val_dev', chs), batch_size=64, shuffle=False, num_workers=0)
    dl_test  = DataLoader(NPZDataset(root, 'test_unseen', chs), batch_size=64, shuffle=False, num_workers=0)

    # Model
    model = DenseNet161_SE_DropBlock(in_channels=len(chs), embedding_size=cfg['model']['embedding_dim']).to(device)
    head  = ArcFace(emb_size=cfg['model']['embedding_dim'], num_classes=5000, margin=cfg['model']['arcface']['margin'], scale=cfg['model']['arcface']['scale']).to(device)
    optim = torch.optim.Adam(list(model.parameters())+list(head.parameters()), lr=cfg['trainer']['lr'])
    lossf = CompositeLoss()

    # Train (pretrain only for min-run)
    model.train()
    for ep in range(cfg['trainer']['epochs_pretrain']):
        for x,y in dl_train:
            x,y = x.to(device), y.to(device)
            z = model(x); logits = head(z,y); loss = lossf(logits,y)
            optim.zero_grad(); loss.backward(); optim.step()
        print(f"epoch {ep+1}: loss={loss.item():.4f}")

    # Export embeddings for eval
    emb_dir = "outputs/embeddings"; os.makedirs(emb_dir, exist_ok=True)
    def dump_split(name, loader):
        model.eval(); Z=[]; Y=[]
        with torch.no_grad():
            for x,y in loader:
                x=x.to(device); z=model(x).cpu().numpy(); Z.append(z); Y.append(y.numpy())
        Z = np.concatenate(Z); Y = np.concatenate(Y)
        np.save(os.path.join(emb_dir, f"{name}_emb.npy"), Z)
        np.save(os.path.join(emb_dir, f"{name}_lab.npy"), Y)
        print(f"saved {name} embeddings to {emb_dir}")
    dump_split("val_dev", dl_val)
    dump_split("test_unseen", dl_test)

if __name__ == "__main__":
    main()
