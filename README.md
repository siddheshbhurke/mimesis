---
title: Mimesis - Neural Style Transfer
emoji: 🎨
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
---

# Mimesis — Neural Style Transfer

A Flask-based neural style transfer demo using Adaptive Instance Normalization (AdaIN), a pretrained VGG encoder, and a trained decoder.

## Deployment

This repository is configured for Hugging Face Docker Spaces. The application listens on port 7860 and uses CPU-only PyTorch wheels.

- Build: Dockerfile
- Application: `NST_Code.app:app`
- Health check: `/health`
- Model checkpoints: `NST_Code/vgg_normalised.pth` and `NST_Code/experiment/final_exp/decoder_final.pth`

The free CPU runtime is intended for demonstrations. Inference can be slow, and the Space may sleep after inactivity. Uploaded/generated images are temporary and can be removed when the Space restarts.

## Local run

```bash
pip install torch==2.2.2 torchvision==0.17.2
pip install -r requirements-deploy.txt
gunicorn --bind 0.0.0.0:7860 --workers 1 --threads 2 --timeout 300 NST_Code.app:app
```
