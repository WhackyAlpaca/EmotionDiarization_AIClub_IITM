#!/bin/bash
set -e

pip install speechtokenizer
pip install torchcodec==0.7.0
sudo apt-get update
sudo apt-get install -y ffmpeg
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install transformers speechbrain
