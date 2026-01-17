# OphthalmoGuard AI

> 🔬 **Early Detection of Eye Diseases through AI-Powered Fundus Analysis**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Mission

Democratize early detection of preventable eye diseases through accessible, explainable AI — turning routine fundus photographs into actionable clinical insights.

## 🩺 Supported Conditions

| Disease | Description | Detection Method |
|---------|-------------|------------------|
| **Diabetic Retinopathy** | Damage to retinal blood vessels from diabetes | 5-class severity grading |
| **Glaucoma** | Optic nerve damage from elevated eye pressure | Binary risk classification |
| **Cataracts** | Clouding of the eye's natural lens | 4-grade severity assessment |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended)
- 16GB RAM minimum

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ophthalmoguard-ai.git
cd ophthalmoguard-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Run Training

```bash
# Train on APTOS dataset
python -m src.models.train --config configs/train_config.yaml
```

### Start API Server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## 📁 Project Structure

```
ophthalmoguard-ai/
├── configs/           # Training and deployment configurations
├── data/              # Dataset storage (DVC tracked)
├── docs/              # Documentation
├── models/            # Model checkpoints
├── notebooks/         # Jupyter notebooks for EDA
├── src/
│   ├── data/          # Data loading and preprocessing
│   ├── models/        # Model architectures and training
│   ├── api/           # FastAPI backend
│   └── utils/         # Utility functions
├── tests/             # Unit and integration tests
└── deployment/        # Docker and Kubernetes configs
```

## 🧠 Model Architecture

- **Backbone**: EfficientNet-B4 (pretrained on ImageNet)
- **Multi-task heads**: Separate classification heads for each condition
- **Explainability**: Grad-CAM attention visualization

## 📊 Performance Targets

| Metric | Target | Status |
|--------|--------|--------|
| DR AUC-ROC | ≥ 0.92 | 🔄 In Progress |
| DR Sensitivity | ≥ 95% | 🔄 In Progress |
| Inference Time | < 2 sec | 🔄 In Progress |

## 🔒 Privacy & Compliance

- HIPAA/GDPR compliant data handling
- End-to-end encryption
- Audit logging for all data access
- De-identification of training data

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

*Built with ❤️ for preventing preventable blindness*
