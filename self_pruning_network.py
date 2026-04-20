"""
Self-Pruning Neural Network Implementation
Tredence Analytics - AI Engineering Internship Case Study

This script implements a neural network that learns to prune itself during training
by using learnable gate parameters that control which weights remain active.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
import time


class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gating mechanism for self-pruning.
    
    This layer maintains both standard weight parameters and gate_scores that
    determine which weights are active. Gates are computed using sigmoid activation
    and multiplied element-wise with weights during the forward pass.
    
    Args:
        in_features (int): Size of input features
        out_features (int): Size of output features
        bias (bool): If True, adds a learnable bias (default: True)
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(PrunableLinear, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight parameter (same as nn.Linear)
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Gate scores - learnable parameters that control pruning
        # Same shape as weight tensor
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Optional bias parameter
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        # Initialize parameters
        self.reset_parameters()
    
    def reset_parameters(self):
        """
        Initialize weights using Kaiming uniform initialization and gate_scores to 1.0
        (so all gates start open and the network must learn to close unnecessary ones)
        """
        # Initialize weights using standard Kaiming initialization
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        
        # Initialize gate_scores to positive values (before sigmoid)
        # Starting with 2.0 gives sigmoid(2.0) ≈ 0.88, meaning most gates start open
        nn.init.constant_(self.gate_scores, 2.0)
        
        # Initialize bias if present
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
        
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        # Apply sigmoid to gate_scores to get values in [0, 1]
        gates = torch.sigmoid(self.gate_scores)
        
        # Element-wise multiplication of weights with gates
        # This creates "pruned" weights where gates near 0 effectively remove connections
        pruned_weights = self.weight * gates
        
        # Standard linear transformation using pruned weights
        # Equivalent to: output = x @ pruned_weights.T + bias
        output = F.linear(x, pruned_weights, self.bias)
        
        return output
    
    def get_gates(self) -> torch.Tensor:
        """
        Returns the current gate values (after sigmoid).
        Useful for analysis and visualization.
        """
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)
    
    def count_active_weights(self, threshold: float = 1e-2) -> Tuple[int, int]:
        """
        Count the number of active (non-pruned) weights.
        
        Args:
            threshold: Gate values below this are considered pruned
        
        Returns:
            Tuple of (active_weights, total_weights)
        """
        gates = self.get_gates()
        active = (gates >= threshold).sum().item()
        total = gates.numel()
        return active, total


class SelfPruningNet(nn.Module):
    """
    A feed-forward neural network for CIFAR-10 with self-pruning capability.
    
    Architecture:
    - Input: 3x32x32 images (flattened to 3072)
    - Hidden layers with PrunableLinear and ReLU activations
    - Output: 10 classes (CIFAR-10)
    
    Args:
        hidden_sizes: List of hidden layer sizes (default: [512, 256, 128])
    """
    
    def __init__(self, hidden_sizes: List[int] = [512, 256, 128]):
        super(SelfPruningNet, self).__init__()
        
        # CIFAR-10: 3 channels x 32x32 pixels = 3072 input features
        input_size = 3 * 32 * 32
        num_classes = 10
        
        # Build the network layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(PrunableLinear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        # Final classification layer
        layers.append(PrunableLinear(prev_size, num_classes))
        
        self.layers = nn.ModuleList(layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32)
        
        Returns:
            Output logits of shape (batch_size, 10)
        """
        # Flatten the input images
        x = x.view(x.size(0), -1)
        
        # Pass through all layers
        for layer in self.layers:
            x = layer(x)
        
        return x
    
    def get_all_gates(self) -> List[torch.Tensor]:
        """
        Collect gate values from all PrunableLinear layers.
        
        Returns:
            List of gate tensors from each PrunableLinear layer
        """
        gates = []
        for layer in self.layers:
            if isinstance(layer, PrunableLinear):
                gates.append(layer.get_gates())
        return gates
    
    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        Compute the L1 sparsity penalty on all gates.
        
        The L1 norm encourages sparsity by pushing gate values toward zero.
        
        Returns:
            Scalar tensor representing the sum of all gate values
        """
        gates = self.get_all_gates()
        # Sum all gate values across all layers
        sparsity_loss = sum(gate.sum() for gate in gates)
        return sparsity_loss
    
    def get_sparsity_stats(self, threshold: float = 1e-2) -> dict:
        """
        Calculate sparsity statistics across all layers.
        
        Args:
            threshold: Gate values below this are considered pruned
        
        Returns:
            Dictionary with total and per-layer sparsity statistics
        """
        stats = {
            'total_active': 0,
            'total_weights': 0,
            'layer_stats': []
        }
        
        for i, layer in enumerate(self.layers):
            if isinstance(layer, PrunableLinear):
                active, total = layer.count_active_weights(threshold)
                stats['total_active'] += active
                stats['total_weights'] += total
                sparsity_pct = 100.0 * (1.0 - active / total)
                stats['layer_stats'].append({
                    'layer': i,
                    'active': active,
                    'total': total,
                    'sparsity_pct': sparsity_pct
                })
        
        # Calculate overall sparsity
        if stats['total_weights'] > 0:
            stats['overall_sparsity_pct'] = 100.0 * (1.0 - stats['total_active'] / stats['total_weights'])
        else:
            stats['overall_sparsity_pct'] = 0.0
        
        return stats


def train_epoch(model: nn.Module, 
                device: torch.device,
                train_loader: DataLoader, 
                optimizer: optim.Optimizer,
                lambda_sparsity: float,
                epoch: int) -> Tuple[float, float, float]:
    """
    Train the model for one epoch.
    
    Args:
        model: The neural network model
        device: Device to train on (CPU or CUDA)
        train_loader: DataLoader for training data
        optimizer: Optimizer for updating parameters
        lambda_sparsity: Regularization coefficient for sparsity loss
        epoch: Current epoch number (for logging)
    
    Returns:
        Tuple of (avg_total_loss, avg_classification_loss, avg_sparsity_loss)
    """
    model.train()
    
    total_loss_sum = 0.0
    classification_loss_sum = 0.0
    sparsity_loss_sum = 0.0
    num_batches = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        output = model(data)
        
        # Classification loss (Cross-Entropy)
        classification_loss = F.cross_entropy(output, target)
        
        # Sparsity loss (L1 penalty on gates)
        sparsity_loss = model.compute_sparsity_loss()
        
        # Total loss
        total_loss = classification_loss + lambda_sparsity * sparsity_loss
        
        # Backward pass and optimization
        total_loss.backward()
        optimizer.step()
        
        # Accumulate losses
        total_loss_sum += total_loss.item()
        classification_loss_sum += classification_loss.item()
        sparsity_loss_sum += sparsity_loss.item()
        num_batches += 1
        
        # Log progress
        if batch_idx % 100 == 0:
            print(f'  Batch [{batch_idx}/{len(train_loader)}] '
                  f'Total Loss: {total_loss.item():.4f} | '
                  f'Class Loss: {classification_loss.item():.4f} | '
                  f'Sparsity Loss: {sparsity_loss.item():.4f}')
    
    # Calculate averages
    avg_total_loss = total_loss_sum / num_batches
    avg_classification_loss = classification_loss_sum / num_batches
    avg_sparsity_loss = sparsity_loss_sum / num_batches
    
    return avg_total_loss, avg_classification_loss, avg_sparsity_loss


def evaluate(model: nn.Module, 
             device: torch.device,
             test_loader: DataLoader) -> float:
    """
    Evaluate the model on test data.
    
    Args:
        model: The neural network model
        device: Device to evaluate on
        test_loader: DataLoader for test data
    
    Returns:
        Test accuracy as a percentage
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    accuracy = 100.0 * correct / total
    return accuracy


def plot_gate_distribution(model: nn.Module, 
                           lambda_value: float,
                           save_path: str = 'gate_distribution.png'):
    """
    Plot the distribution of final gate values.
    
    Args:
        model: Trained model
        lambda_value: Lambda value used for training (for title)
        save_path: Path to save the plot
    """
    # Collect all gate values
    all_gates = []
    for gates in model.get_all_gates():
        all_gates.extend(gates.cpu().numpy().flatten())
    
    all_gates = np.array(all_gates)
    
    # Create histogram
    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=100, edgecolor='black', alpha=0.7)
    plt.xlabel('Gate Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distribution of Gate Values (λ = {lambda_value})', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add vertical line at threshold
    plt.axvline(x=1e-2, color='red', linestyle='--', linewidth=2, label='Pruning Threshold (0.01)')
    plt.legend()
    
    # Add statistics text
    below_threshold = np.sum(all_gates < 1e-2)
    total = len(all_gates)
    sparsity_pct = 100.0 * below_threshold / total
    
    stats_text = f'Pruned: {below_threshold}/{total} ({sparsity_pct:.2f}%)\n'
    stats_text += f'Mean: {all_gates.mean():.4f}\n'
    stats_text += f'Std: {all_gates.std():.4f}'
    
    plt.text(0.98, 0.97, stats_text,
             transform=plt.gca().transAxes,
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f'\nGate distribution plot saved to: {save_path}')
    plt.close()


def train_with_lambda(lambda_sparsity: float,
                     num_epochs: int = 50,
                     batch_size: int = 128,
                     learning_rate: float = 0.001,
                     device: torch.device = None) -> dict:
    """
    Complete training run for a specific lambda value.
    
    Args:
        lambda_sparsity: Regularization coefficient for sparsity
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        device: Device to train on
    
    Returns:
        Dictionary with training results
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f'\n{"="*80}')
    print(f'Training with λ = {lambda_sparsity}')
    print(f'{"="*80}\n')
    
    # Data loading
    print('Loading CIFAR-10 dataset...')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, 
                                     download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, 
                                    download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=2)
    
    # Model initialization
    print('Initializing model...')
    model = SelfPruningNet(hidden_sizes=[512, 256, 128]).to(device)
    
    # Count initial parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print(f'\nStarting training for {num_epochs} epochs...\n')
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        print(f'Epoch {epoch}/{num_epochs}:')
        
        # Train
        train_loss, class_loss, sparse_loss = train_epoch(
            model, device, train_loader, optimizer, lambda_sparsity, epoch
        )
        
        # Evaluate
        test_acc = evaluate(model, device, test_loader)
        
        # Get sparsity stats
        stats = model.get_sparsity_stats(threshold=1e-2)
        
        print(f'  Train Loss: {train_loss:.4f} | Test Acc: {test_acc:.2f}% | '
              f'Sparsity: {stats["overall_sparsity_pct"]:.2f}%\n')
    
    training_time = time.time() - start_time
    
    # Final evaluation
    final_accuracy = evaluate(model, device, test_loader)
    final_stats = model.get_sparsity_stats(threshold=1e-2)
    
    print(f'\n{"="*80}')
    print(f'Training completed in {training_time:.2f} seconds')
    print(f'Final Test Accuracy: {final_accuracy:.2f}%')
    print(f'Final Sparsity Level: {final_stats["overall_sparsity_pct"]:.2f}%')
    print(f'Active Weights: {final_stats["total_active"]:,} / {final_stats["total_weights"]:,}')
    print(f'{"="*80}\n')
    
    # Plot gate distribution
    plot_filename = f'gate_distribution_lambda_{lambda_sparsity}.png'
    plot_gate_distribution(model, lambda_sparsity, save_path=plot_filename)
    
    # Print per-layer statistics
    print('\nPer-Layer Sparsity:')
    print('-' * 60)
    for layer_stat in final_stats['layer_stats']:
        print(f"Layer {layer_stat['layer']}: "
              f"{layer_stat['active']:,} / {layer_stat['total']:,} active "
              f"({layer_stat['sparsity_pct']:.2f}% pruned)")
    print('-' * 60)
    
    return {
        'lambda': lambda_sparsity,
        'test_accuracy': final_accuracy,
        'sparsity_level': final_stats['overall_sparsity_pct'],
        'active_weights': final_stats['total_active'],
        'total_weights': final_stats['total_weights'],
        'training_time': training_time,
        'layer_stats': final_stats['layer_stats']
    }


def main():
    """
    Main function to run experiments with different lambda values.
    """
    print('\n' + '='*80)
    print('Self-Pruning Neural Network - CIFAR-10 Classification')
    print('Tredence Analytics - AI Engineering Internship Case Study')
    print('='*80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\nUsing device: {device}')
    
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'CUDA Version: {torch.version.cuda}')
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Lambda values to test (low, medium, high)
    lambda_values = [0.0001, 0.001, 0.01]
    
    # Store results
    all_results = []
    
    # Train with each lambda value
    for lambda_val in lambda_values:
        result = train_with_lambda(
            lambda_sparsity=lambda_val,
            num_epochs=30,  # Reduced for faster experimentation
            batch_size=128,
            learning_rate=0.001,
            device=device
        )
        all_results.append(result)
    
    # Print summary table
    print('\n' + '='*80)
    print('SUMMARY OF RESULTS')
    print('='*80)
    print(f'\n{"Lambda":<12} {"Test Accuracy":<18} {"Sparsity Level (%)":<20} {"Active/Total Weights":<25}')
    print('-' * 80)
    
    for result in all_results:
        print(f"{result['lambda']:<12.4f} "
              f"{result['test_accuracy']:<18.2f} "
              f"{result['sparsity_level']:<20.2f} "
              f"{result['active_weights']:,} / {result['total_weights']:,}")
    
    print('-' * 80)
    
    print('\n✓ All experiments completed successfully!')
    print('✓ Check the generated PNG files for gate distribution visualizations')
    print('✓ Review the output above for detailed results\n')


if __name__ == '__main__':
    main()
