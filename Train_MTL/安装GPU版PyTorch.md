# 🔧 安装 GPU 版本的 PyTorch

## 问题诊断

✅ **你有 GPU**: NVIDIA T600 Laptop GPU (4GB 显存)  
✅ **CUDA 驱动**: 12.8  
❌ **PyTorch 版本**: CPU 版本（不支持 GPU）

## 解决方案

### 方法一：使用 pip 安装（推荐）

根据你的 CUDA 12.8，安装对应的 PyTorch：

```bash
# CUDA 12.1/12.2/12.3/12.4/12.5/12.6/12.7/12.8 都兼容
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 方法二：如果上面不行，尝试 CUDA 11.8 版本

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 方法三：使用 conda（如果你用 conda 环境）

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

## 验证安装

安装完成后，运行：

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

应该输出：
```
CUDA available: True
GPU name: NVIDIA T600 Laptop GPU
```

## 然后重新训练

```bash
python train_raw_mtl.py --epochs 30 --batch_size 64
```

应该会显示：
```
✅ 检测到 GPU: NVIDIA T600 Laptop GPU
📱 使用设备: cuda
   显存: 4.00 GB
```
