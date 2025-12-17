#!/bin/bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
# pip install -r requirements.txt
pip install pandas
pip install numpy
pip install scikit-learn
pip install matplotlib
pip install nvidia-cudnn-cu12==9.7.0.66
pip install cuda-toolkit[all]==12.8.0
pip install tf_nightly==2.21.0.dev20251105
pip install keras

