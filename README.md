
# palmvein-synth-rec (minimum runnable)

This is a **minimum runnable** flat-layout repo:
1) `gen/pvtree/generator.py` creates a toy palm vein dataset (I,D,M) as `.npz` and `data/splits.json`.
2) `recognition/train_recognizer.py` trains a tiny CNN recognizer (ArcFace-style head optional) and exports embeddings for val/test.
3) `evaluation/eval_openset.py` loads embeddings and reports TAR@FAR.

## Quickstart
```bash
python -m gen.pvtree.generator --out outputs/p1 --num-id 200 --views 5
python -m recognition.train_recognizer configs/example_recognition.yaml --stage pretrain
python -m evaluation.eval_openset --emb-dir outputs/embeddings
```
