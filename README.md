# Mimesis — Neural Style Transfer

A Flask-based neural style transfer demo using Adaptive Instance Normalization (AdaIN), a pretrained VGG encoder, and a trained decoder.

## Deployment (Google Cloud Run)

The repository includes a Dockerfile configured for Google Cloud Run. It uses CPU-only PyTorch wheels and listens on the port supplied by Cloud Run.

### Deploy from Google Cloud Shell

1. Create/select a Google Cloud project and enable billing.
2. Open Google Cloud Shell and clone this repository:
   ```bash
   git clone https://github.com/siddheshbhurke/mimesis.git
   cd mimesis
   ```
3. Enable the Cloud Run and Cloud Build APIs:
   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com
   ```
4. Deploy:
   ```bash
   gcloud run deploy mimesis \
     --source . \
     --region asia-south1 \
     --allow-unauthenticated \
     --memory 4Gi \
     --cpu 2 \
     --timeout 300 \
     --concurrency 1 \
     --max-instances 1 \
     --min 0
   ```
5. Accept the prompts. When deployment completes, Cloud Run prints the public service URL.

### Cost controls

Cloud Run has an always-free monthly allowance for request-based services, but a billing account is required and usage beyond the free tier can be charged. Cloud Build and Artifact Registry have separate quotas/pricing. Set a budget alert in Google Cloud Billing before deploying, and monitor usage. This project is CPU-only; no GPU is provisioned.

## Local run

Install CPU PyTorch matching the versions in the Dockerfile, then install the remaining dependencies:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
pip install -r requirements-deploy.txt
gunicorn --bind 0.0.0.0:8080 --workers 1 --threads 2 --timeout 300 NST_Code.app:app
```

## Runtime notes

- The model checkpoints must remain in the repository at `NST_Code/vgg_normalised.pth` and `NST_Code/experiment/final_exp/decoder_final.pth`.
- Uploaded and generated images are stored in the container's local filesystem. Cloud Run instances are ephemeral; files are not durable and may disappear after an instance stops.
- Free-tier CPU inference may be slow. The first style-transfer request also loads the model into memory.
- Upload size is capped at 10 MB per request.
