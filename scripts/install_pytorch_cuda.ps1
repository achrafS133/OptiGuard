# Install CUDA-enabled PyTorch for OptiGuard (Windows, Python 3.11, RTX 20xx/30xx)
# Requires NVIDIA driver + GPU visible in nvidia-smi

Write-Host "Checking GPU..."
nvidia-smi

Write-Host "`nInstalling torch + torchvision (CUDA 12.4 wheels)..."
python -m pip uninstall torch torchvision -y
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "`nVerifying CUDA..."
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
