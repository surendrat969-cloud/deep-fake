# 100% Free Deployment Guide

## Why Vercel Cannot Host the PyTorch ML Backend Alone
Vercel deploys the **React + Vite frontend** perfectly for free. However, **Vercel Python Serverless Functions** have a hard **250 MB bundle limit**, an ephemeral read-only filesystem, and short timeouts—so they cannot run PyTorch, OpenCV, PyAV, SciPy, and 3 Transformer models (~2 GB total).

To deploy **everything for free**, use this 3-service setup:
- **Frontend (React + Vite):** **Vercel** (free CDN + HTTPS)
- **Backend + ML Models (FastAPI + PyTorch + Audio + Video + PDF):** **Hugging Face Spaces Docker** (free 2 vCPU, **16 GB RAM**)
- **Database:** **Neon** (free managed PostgreSQL)

---

## Step 1 — Create Free PostgreSQL Database (Neon)
1. Sign up at https://neon.tech and create a free project.
2. Copy the connection string (starts with `postgresql://...`).
   - The backend automatically upgrades it to `postgresql+psycopg://...` and creates all tables on startup.

---

## Step 2 — Deploy Backend + All ML Models (Hugging Face Spaces, Free 16 GB RAM)
1. Sign up at https://huggingface.co and click **New Space**.
2. Choose:
   - **SDK:** `Docker` (Blank template)
   - **Hardware:** `CPU basic · 2 vCPU · 16 GB · Free`
   - **Visibility:** Public (or Private)
3. Push/connect your GitHub repo (`https://github.com/surendrat969-cloud/deep-fake`).
   - The root [Dockerfile](../Dockerfile) automatically installs CPU PyTorch, OpenCV, PyAV, SoundFile, SoXR, and downloads all 3 Apache-2.0 models at build time:
     - `dima806/deepfake_vs_real_image_detection` (`hf_vit_dima806`)
     - `prithivMLmods/Deep-Fake-Detector-v2-Model` (`hf_deepfake_detector`)
     - `Bisher/wav2vec2_ASV_deepfake_audio_detection` (`hf_wav2vec2_asvspoof`)
   - Exposes port **`7860`**.
4. In Space **Settings → Variables and secrets**, add:
   - `APP_ENV` = `production`
   - `DEBUG` = `false`
   - `SECRET_KEY` = *(generate a random 40+ character string)*
   - `DATABASE_URL` = *(your Neon PostgreSQL connection string)*
   - `CORS_ORIGINS` = `https://<your-vercel-app>.vercel.app` *(update after Step 3)*
   - `ADMIN_EMAIL` = *(your admin email)*
   - `ADMIN_PASSWORD` = *(strong password)*
5. Once running, verify your backend health endpoint:
   `https://<your-username>-<space-name>.hf.space/health`

*(No Redis required on the free tier — video frame analysis and bulk batches automatically run with FastAPI `BackgroundTasks`.)*

---

## Step 3 — Deploy Frontend (Vercel, Free)
1. Sign up at https://vercel.com and import **`surendrat969-cloud/deep-fake`**.
2. You can leave **Root Directory** blank (root [vercel.json](../vercel.json) handles the build automatically) **or** set Root Directory to `frontend` ([frontend/vercel.json](../frontend/vercel.json) handles SPA routing).
3. Add one **Environment Variable**:
   - `VITE_API_BASE_URL` = `https://<your-username>-<space-name>.hf.space/api/v1`
   *(Even if you omit `/api/v1`, the frontend client appends it automatically.)*
4. Click **Deploy**.
5. Copy your live `https://<your-vercel-app>.vercel.app` URL and paste it into `CORS_ORIGINS` on Hugging Face Spaces, then restart the Space.
