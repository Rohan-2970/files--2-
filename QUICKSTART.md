# Quick Start Guide

## Installation

1. **Clone or download the repository**
```bash
# If you have the files locally, navigate to the directory
cd self-pruning-network
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install torch torchvision matplotlib numpy
```

## Running the Code

### Basic Execution
```bash
python self_pruning_network.py
```

This will:
- Download CIFAR-10 dataset automatically (if not present)
- Train 3 models with different lambda values (0.0001, 0.001, 0.01)
- Generate gate distribution plots
- Print detailed results and statistics

### Expected Runtime
- **With GPU**: ~15-20 minutes total (5-7 min per lambda)
- **With CPU**: ~2-3 hours total (40-60 min per lambda)

## Output Files

After running, you'll get:
1. **Gate distribution plots**: 
   - `gate_distribution_lambda_0.0001.png`
   - `gate_distribution_lambda_0.001.png`
   - `gate_distribution_lambda_0.01.png`

2. **Console output** with:
   - Training progress for each epoch
   - Final accuracy and sparsity for each lambda
   - Summary table comparing all experiments
   - Per-layer pruning statistics

## Customizing the Experiments

Edit the `main()` function in `self_pruning_network.py`:

```python
# Try different lambda values
lambda_values = [0.0001, 0.001, 0.01]  # Modify these

# Adjust training parameters
result = train_with_lambda(
    lambda_sparsity=lambda_val,
    num_epochs=30,        # Increase for better results
    batch_size=128,       # Adjust based on GPU memory
    learning_rate=0.001,  # Tune if needed
    device=device
)
```

## Quick Test (5 minutes)

To quickly verify the code works:

```python
# In self_pruning_network.py, modify main():
lambda_values = [0.001]  # Test only one lambda
# In train_with_lambda call:
num_epochs=5  # Reduced epochs for quick test
```

## Understanding the Output

### Console Output Example
```
================================================================================
Training with λ = 0.001
================================================================================

Loading CIFAR-10 dataset...
Initializing model...
Total parameters: 1,738,250

Starting training for 30 epochs...

Epoch 1/30:
  Batch [0/391] Total Loss: 2.3456 | Class Loss: 2.3012 | Sparsity Loss: 1450.2345
  Batch [100/391] Total Loss: 2.1234 | Class Loss: 2.0567 | Sparsity Loss: 1398.4512
  ...
  Train Loss: 2.0123 | Test Acc: 35.67% | Sparsity: 12.34%

Epoch 2/30:
  ...
```

### Results Table
```
Lambda      Test Accuracy     Sparsity Level (%)    Active/Total Weights
----------------------------------------------------------------------------
0.0001      68.45             22.31                 1,350,234 / 1,738,250
0.001       65.23             58.76                 716,891 / 1,738,250
0.01        58.91             81.24                 326,145 / 1,738,250
```

## Troubleshooting

### Out of Memory Error
```python
# Reduce batch size
batch_size=64  # or even 32
```

### Slow Training
```python
# Reduce epochs for testing
num_epochs=10

# Or use smaller network
model = SelfPruningNet(hidden_sizes=[256, 128, 64])
```

### CUDA Not Available
The code automatically falls back to CPU. To check:
```python
import torch
print(torch.cuda.is_available())  # Should print True if GPU is available
```

## Interpreting Results

### Good Results Indicators:
1. **Test accuracy** decreases as lambda increases ✓
2. **Sparsity** increases as lambda increases ✓
3. **Gate distribution plots** show bimodal distribution (spike at 0, cluster at 1) ✓
4. **Training converges** without nan/inf losses ✓

### What to Look For:
- **λ = 0.0001**: Accuracy ~65-70%, Sparsity ~20-30%
- **λ = 0.001**: Accuracy ~60-65%, Sparsity ~50-65%
- **λ = 0.01**: Accuracy ~55-60%, Sparsity ~75-85%

## Next Steps

After running the basic code:
1. Read the detailed analysis in `README.md`
2. Experiment with different lambda values
3. Try different network architectures
4. Implement the bonus improvements suggested in README.md

## Getting Help

Common issues:
- **ModuleNotFoundError**: Install missing packages with pip
- **CUDA errors**: Make sure PyTorch is installed with CUDA support
- **Memory errors**: Reduce batch size or use CPU
- **Slow performance**: Use GPU or reduce epochs/model size

## Code Structure

```
self_pruning_network.py
├── PrunableLinear          # Custom layer with gates
├── SelfPruningNet          # Full network
├── train_epoch()           # Training loop
├── evaluate()              # Testing loop
├── plot_gate_distribution()# Visualization
├── train_with_lambda()     # Full training run
└── main()                  # Experiment orchestration
```

Each component is self-contained and well-documented.
