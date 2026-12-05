@echo off
setlocal
cd /d "%~dp0"
echo [1/4] Creating Python 3.11 venv in .venv_5060ti
py -3.11 -m venv .venv_5060ti
if errorlevel 1 (
  echo ERROR: Install Python 3.11 x64 and ensure the py launcher is present.
  exit /b 1
)
set "P=.venv_5060ti\Scripts\python.exe"
"%P%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
echo [2/4] Installing PyTorch with CUDA 12.8 ^(RTX 50-series support^)
"%P%" -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
echo [3/4] Installing model inference dependencies
"%P%" -m pip install "transformers==4.51.3" "accelerate>=1.3,<2" "bitsandbytes>=0.48.2,<0.50" "huggingface-hub>=0.30,<1.0" "peft>=0.15,<1.0" safetensors sentencepiece einops
if errorlevel 1 exit /b 1
echo [4/4] Testing GPU and 4-bit dependencies
"%P%" -c "import torch,bitsandbytes,transformers; print('torch=',torch.__version__,'cuda=',torch.version.cuda,'gpu=',torch.cuda.get_device_name(0)); assert torch.cuda.is_available(); print('sm=',torch.cuda.get_device_capability(0)); print('bnB=',bitsandbytes.__version__); x=torch.randn(256,256,device='cuda'); print('GPU matmul=', (x@x).shape)"
if errorlevel 1 (
  echo ERROR: CUDA/Blackwell smoke test failed. Do NOT run model evaluation yet.
  exit /b 1
)
echo Setup completed. See README_WINDOWS_5060TI_KO.md
