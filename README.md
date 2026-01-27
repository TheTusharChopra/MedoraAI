# 🏥 MedoraAI - Federated Medical Imaging Platform

A production-ready medical imaging inference system with **federated learning**, **radiologist review workflows**, and **privacy-preserving AI training**.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-34.131.184.2-blue)](http://34.131.184.2)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green.svg)](https://fastapi.tiangolo.com/)

---

## 🌟 Key Features

### 🔬 Medical AI Inference
- **15 Pre-trained Medical Models** covering multiple disease types:
  - Bone Fracture Detection (SigLIP)
  - Pneumonia Detection (CNN)
  - Brain Tumor Classification (MRI)
  - Skin Cancer Screening
  - Diabetic Retinopathy
  - Breast Cancer Detection
  - Lung Nodule Analysis
  - COVID-19 Detection
  - And more...
- Real-time inference with confidence scores
- Automatic model loading and GPU acceleration support

### 👨‍⚕️ Radiologist Review System
- Web-based review interface for medical professionals
- Confirm, correct, or skip AI predictions
- Ground truth collection for model improvement
- Review statistics and accuracy tracking

### 🔗 Federated Learning
- **Privacy-preserving training** - data never leaves the hospital
- Differential Privacy (ε=0.1) protection on gradients
- FedAvg aggregation algorithm
- Per-hospital gradient contributions
- Automatic model updates after review submissions

### 🔒 Security & Compliance
- JWT authentication (RS256)
- AES-256-GCM encryption
- HIPAA-compliant audit logging
- Rate limiting with Redis
- Role-based access control

---

## 🖼️ Screenshots

| Main Interface | Radiologist Review |
|:---:|:---:|
| Upload & analyze medical images | Review and correct AI predictions |

---

## 🚀 Quick Start

### Local Development

```bash
# Clone the repository
git clone https://github.com/TheTusharChopra/MedoraAI.git
cd MedoraAI

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your database credentials

# Run the server
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Access the application at `http://localhost:8000`

---

## ☁️ Google Cloud Deployment

### Prerequisites
- Google Cloud account with Compute Engine enabled
- `gcloud` CLI installed and configured

### Step 1: Create VM Instance
```bash
gcloud compute instances create medora \
  --zone=asia-south2-b \
  --machine-type=e2-standard-4 \
  --boot-disk-size=30GB \
  --image-family=debian-12 \
  --image-project=debian-cloud
```

### Step 2: Transfer Files
```bash
# Configure SSH
gcloud compute config-ssh

# Sync project files (excluding large model directories)
rsync -avz --exclude '.venv' --exclude 'venv' --exclude 'models/' \
  --exclude 'federated_data/' --exclude '.git' \
  . medora.asia-south2-b.<PROJECT_ID>:~/MedoraAI
```

### Step 3: Install Dependencies on VM
```bash
# SSH into VM
gcloud compute ssh medora --zone asia-south2-b

# Install system packages
sudo apt-get update && sudo apt-get install -y \
  python3-pip python3-venv postgresql postgresql-contrib nginx

# Setup PostgreSQL
sudo -u postgres psql -c "CREATE DATABASE medora_db;"
sudo -u postgres psql -c "CREATE USER medora_user WITH PASSWORD 'YourSecurePassword';"
sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE medora_db TO medora_user;"
sudo -u postgres psql medora_db -c "GRANT ALL ON SCHEMA public TO medora_user;"

# Setup application
cd ~/MedoraAI
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt gunicorn uvloop
```

### Step 4: Configure Environment
```bash
# Create .env file
cat > .env << EOF
DATABASE_URL=postgresql+psycopg2://medora_user:YourSecurePassword@localhost/medora_db
SECRET_KEY=your_production_secret_key
EOF
```

### Step 5: Setup Systemd Service
```bash
sudo tee /etc/systemd/system/medora.service << EOF
[Unit]
Description=Medora AI Server
After=network.target

[Service]
User=www-data
WorkingDirectory=/var/www/medora
Environment="PATH=/var/www/medora/venv/bin"
EnvironmentFile=/var/www/medora/.env
ExecStart=/var/www/medora/venv/bin/gunicorn -w 4 -k uvicorn.workers.UvicornWorker main:app --bind 0.0.0.0:8000
Restart=always

[Install]
WantedBy=multi-user.target
EOF

# Enable and start
sudo systemctl daemon-reload
sudo systemctl enable medora
sudo systemctl start medora
```

### Step 6: Configure Nginx
```bash
sudo tee /etc/nginx/sites-available/medora << EOF
server {
    listen 80;
    server_name _;
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
    }
}
EOF

sudo ln -sf /etc/nginx/sites-available/medora /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl restart nginx
```

### Access Your Deployment
```
http://<EXTERNAL_IP>
```

Get your external IP:
```bash
gcloud compute instances list --filter="name=medora" --format="get(networkInterfaces[0].accessConfigs[0].natIP)"
```

---

## 📡 API Endpoints

### Inference
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/inference` | Upload image for AI analysis |
| `GET` | `/api/v1/inference/{id}/status` | Check inference status |

### Radiologist Review
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/radiologist/pending-reviews` | Get pending reviews |
| `POST` | `/api/radiologist/submit-review` | Submit review decision |
| `GET` | `/api/radiologist/stats` | Get review statistics |

### Federated Learning
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/federated/stats` | Federated learning stats |
| `GET` | `/api/v1/federated/hospitals` | Connected hospitals |

### Health & Monitoring
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Swagger API documentation |

---

## 🗂️ Project Structure

```
MedoraAI/
├── main.py                 # FastAPI application entry point
├── config.py               # Configuration and model specs
├── api/
│   ├── routes.py           # Main API endpoints
│   ├── radiologist_routes.py # Review system endpoints
│   ├── federated_routes.py # Federated learning endpoints
│   └── auth_routes.py      # Authentication endpoints
├── models/
│   ├── model_manager.py    # Model loading and inference
│   └── weights/            # Pre-trained model weights
├── federated/
│   ├── fedavg.py           # Federated averaging algorithm
│   ├── differential_privacy.py # DP mechanisms
│   └── federated_storage.py # Gradient storage
├── static/
│   ├── index.html          # Main web interface
│   ├── radiologist_review.html # Review interface
│   └── federated.html      # Federated learning dashboard
└── docs/                   # Documentation
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | FastAPI, Python 3.11 |
| Database | PostgreSQL, SQLAlchemy |
| ML Framework | PyTorch, HuggingFace Transformers |
| Frontend | HTML5, CSS3, JavaScript |
| Deployment | Nginx, Gunicorn, Systemd |
| Cloud | Google Cloud Platform |

---

## 📊 Federated Learning Flow

```mermaid
sequenceDiagram
    participant H as Hospital
    participant R as Radiologist
    participant S as Server
    participant M as Model

    H->>S: Upload Image
    S->>M: Run Inference
    M-->>S: Prediction + Confidence
    S-->>H: Display Result
    R->>S: Review & Confirm/Correct
    S->>M: Compute Gradients (DP-protected)
    M->>S: Store Gradients
    S->>S: FedAvg Aggregation
    S->>M: Update Global Model
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Tushar Chopra**
- GitHub: [@TheTusharChopra](https://github.com/TheTusharChopra)

---

<p align="center">
  Made with ❤️ for healthcare AI
</p>
