# Deploy Mimesis on Google Cloud Run

The Dockerfile in this repository is configured for Cloud Run and uses CPU-only PyTorch wheels.

## Prerequisites

- A Google Cloud account with a billing account enabled.
- Google Cloud Shell (or local Google Cloud CLI).
- A selected Google Cloud project.

## Deploy

Clone the public repository in Cloud Shell:

```bash
git clone https://github.com/siddheshbhurke/mimesis.git
cd mimesis
```

Select your project and enable the required APIs:

```bash
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com
```

Deploy in Mumbai:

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

Follow the prompts. Cloud Run prints the public service URL when deployment succeeds.

## Cost and operational limits

Cloud Run has an always-free monthly allowance for request-based services (2 million requests, 180,000 vCPU-seconds and 360,000 GiB-seconds). Billing must still be enabled. Usage above the allowance can be billed. Cloud Build and Artifact Registry have separate quotas/pricing, so configure a billing budget alert and monitor usage.

The service scales to zero when idle. The first request after inactivity may take longer. CPU inference can also be slow. The model loads on the first inference request.

Uploads and generated images are written to the container filesystem and are temporary. They can disappear when an instance stops or is replaced.

## Local container test

```bash
docker build -t mimesis .
docker run --rm -p 8080:8080 -e PORT=8080 mimesis
```

Open http://localhost:8080/ and check http://localhost:8080/health.
