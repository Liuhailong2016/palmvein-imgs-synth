#!/usr/bin/env bash
python -m gen.pvtree.generator
python -m recognition.train_recognizer configs/example_recognition.yaml
python -m evaluation.eval_openset
