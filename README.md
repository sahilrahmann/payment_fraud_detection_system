# Payment Fraud Detection System

A **Transformer-based payment fraud detection system** built with **PyTorch**, designed to learn transaction-level representations through foundation model pre-training and adapt efficiently using **LoRA (Low-Rank Adaptation)**.

The project demonstrates how modern **Transformer architectures**, originally popularized in NLP, can be applied to **financial fraud detection**, combining deep representation learning, parameter-efficient fine-tuning, and production-ready deployment components.

---

## What it Does

- Detects **fraudulent payment transactions** using a custom Transformer encoder  
- Pre-trains a **foundation model** to learn latent transaction patterns  
- Enables **parameter-efficient fine-tuning** with LoRA  
- Provides **real-time inference** and **batch prediction** via FastAPI  
- Includes a **Streamlit dashboard** for interactive analysis  

---

## Architecture

### 🧠 Model Layer
- Transformer encoder with multi-head self-attention  
- Binary classification head for fraud scoring  
- LoRA adapters for efficient fine-tuning  

**Data Flow:**
1. Input projection  
2. Positional encoding  
3. Transformer encoder blocks  
4. Classification head  

### 🌐 API Layer
- FastAPI-based inference service  
- Single & batch prediction endpoints  
- Health checks and embedding extraction  

### 🖥️ UI Layer
- Streamlit dashboard  
- Single & batch transaction analysis  
- Visualization of predictions and metrics  

---

## Key Components

- `src/model.py` – Transformer architecture  
- `src/train.py` – Foundation model pre-training  
- `src/finetune_lora.py` – LoRA fine-tuning  
- `src/data_loader.py` – Data preprocessing  
- `src/evaluate.py` – Evaluation & metrics  
- `api/app.py` – FastAPI service  
- `ui/streamlit_app.py` – Streamlit UI  
- `configs/model_config.yaml` – Configuration  

---

## Tech Stack

- PyTorch 2.0+
- Transformers (Hugging Face)
- PEFT (Parameter-Efficient Fine-Tuning)
- FastAPI
- Streamlit
- scikit-learn
- NumPy, Pandas
- Matplotlib, Seaborn, Plotly

---

## Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, recommended for training)
- 8GB+ RAM
- Kaggle API credentials (for dataset download)

---

## Quickstart

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Download Dataset
```bash
python src/download_data.py
```

### Train Foundation Model
```bash
python src/train.py
```

### Fine-tune with LoRA
```bash
python src/finetune_lora.py
```

### Evaluate Model
```bash
python src/evaluate.py
```

### Run API
```bash
uvicorn api.app:app --reload
```

### Launch UI
```bash
streamlit run ui/streamlit_app.py
```

---

## Configuration

Edit `configs/model_config.yaml` to customize model architecture and training:

```yaml
foundation_model:
  hidden_size: 256          # Transformer hidden dimension
  num_attention_heads: 8    # Multi-head attention heads
  num_hidden_layers: 6      # Number of transformer blocks
  intermediate_size: 1024   # Feed-forward network size
  dropout: 0.1              # Dropout probability

pretraining:
  batch_size: 64
  learning_rate: 0.0001
  num_epochs: 10

finetuning:
  method: "lora"            # lora or full
  lora_r: 8                 # LoRA rank
  lora_alpha: 32            # LoRA scaling factor
  batch_size: 32
  learning_rate: 0.0002
  num_epochs: 5
```

---

### Environment Variables

Create `.env` file (optional):

```
MODEL_PATH=models/best_model.pt
DEVICE=cuda
LOG_LEVEL=INFO
```

---

## How to Run Tests

Currently, the project does not include automated tests. To verify functionality:

1. Run training script: `python src/train.py`
2. Check model outputs in `models/` directory
3. Test API endpoints: `curl http://localhost:8000/health`
4. Validate predictions via UI or API

---

## Project Structure

```
payment_fraud_detection_system/
├── api/
│   └── app.py                  # FastAPI inference service
├── archive/                    # Archived documentation
├── configs/
│   └── model_config.yaml       # Model configuration
├── data/
│   └── creditcard.csv          # Dataset (downloaded)
├── models/
│   ├── best_model.pt           # Best pre-trained model
│   ├── final_model.pt          # Final pre-trained model
│   ├── training_curves.png     # Training visualizations
│   └── finetuned/              # LoRA fine-tuned models
├── notebooks/                  # Jupyter notebooks (optional)
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── model.py                # Transformer architecture
│   ├── train.py                # Pre-training script
│   ├── finetune_lora.py        # LoRA fine-tuning
│   ├── evaluate.py             # Model evaluation
│   └── download_data.py        # Kaggle dataset downloader
├── ui/
│   └── streamlit_app.py        # Streamlit dashboard
├── .env.example                # Environment template
├── .gitignore
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Troubleshooting

### Model Not Found Error

**Problem**: `FileNotFoundError: No trained model found`

**Solution**: Train the model first:
```bash
python src/train.py
```

---

### Dataset Missing

**Problem**: `FileNotFoundError: No fraud dataset found in data/`

**Solution**: Download dataset using:
```bash
python src/download_data.py
```
Or manually download from Kaggle and place in `data/` directory.

---

### CUDA Out of Memory

**Problem**: `RuntimeError: CUDA out of memory`

**Solution**: Reduce batch size in `configs/model_config.yaml`:
```yaml
pretraining:
  batch_size: 32  # Reduce from 64
```

---

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'torch'`

**Solution**: Install all dependencies:
```bash
pip install -r requirements.txt
```

---

### API Connection Refused

**Problem**: Cannot connect to API at localhost:8000

**Solution**: Ensure API service is running:
```bash
python api/app.py
```

---

### Poor Model Performance

**Solutions**:
- Increase training epochs in config
- Adjust learning rate (try 1e-4 to 1e-5)
- Increase model capacity (hidden_size, num_layers)
- Apply class weights for imbalanced datasets
- Verify data preprocessing and normalization

---

## Roadmap / Future Improvements

- Implement model explainability using SHAP values for interpretable predictions
- Add automated testing suite with unit and integration tests
- Support for streaming inference via Kafka or Kinesis integration
- Multi-task learning for fraud detection and transaction categorization
- Model quantization for faster CPU inference
- Docker containerization for simplified deployment
- Continuous model monitoring and drift detection
- Automated retraining pipeline with MLflow tracking
- Support for additional fraud datasets and domains
- Graph neural network extension for transaction network analysis
