"""
Advanced Experiments and Analysis
Extended implementation for deeper insights into self-pruning networks

This script provides additional analysis tools:
1. Learning curves visualization
2. Layer-wise pruning analysis
3. Weight magnitude vs gate value correlation
4. Progressive pruning strategy
5. Comparison with baseline (no pruning)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
import json

# Import from main file
from self_pruning_network import (
    PrunableLinear, SelfPruningNet, train_epoch, evaluate
)


def plot_learning_curves(train_losses: List[float],
                         test_accuracies: List[float],
                         sparsity_levels: List[float],
                         lambda_value: float,
                         save_path: str = 'learning_curves.png'):
    """
    Plot training loss, test accuracy, and sparsity over epochs.
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    
    # Training loss
    ax1.plot(epochs, train_losses, 'b-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title(f'Training Loss over Time (λ={lambda_value})')
    ax1.grid(True, alpha=0.3)
    
    # Test accuracy
    ax2.plot(epochs, test_accuracies, 'g-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title(f'Test Accuracy over Time (λ={lambda_value})')
    ax2.grid(True, alpha=0.3)
    
    # Sparsity
    ax3.plot(epochs, sparsity_levels, 'r-', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Sparsity (%)')
    ax3.set_title(f'Network Sparsity over Time (λ={lambda_value})')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f'Learning curves saved to: {save_path}')
    plt.close()


def analyze_weight_gate_correlation(model: SelfPruningNet,
                                    save_path: str = 'weight_gate_correlation.png'):
    """
    Analyze correlation between weight magnitudes and gate values.
    """
    weight_magnitudes = []
    gate_values = []
    
    for layer in model.layers:
        if isinstance(layer, PrunableLinear):
            weights = layer.weight.data.cpu().numpy().flatten()
            gates = layer.get_gates().cpu().numpy().flatten()
            
            weight_magnitudes.extend(np.abs(weights))
            gate_values.extend(gates)
    
    weight_magnitudes = np.array(weight_magnitudes)
    gate_values = np.array(gate_values)
    
    # Create scatter plot with density
    plt.figure(figsize=(10, 8))
    plt.hexbin(weight_magnitudes, gate_values, gridsize=50, cmap='YlOrRd', mincnt=1)
    plt.colorbar(label='Count')
    plt.xlabel('Weight Magnitude', fontsize=12)
    plt.ylabel('Gate Value', fontsize=12)
    plt.title('Correlation between Weight Magnitude and Gate Value', fontsize=14)
    
    # Add threshold lines
    plt.axhline(y=0.01, color='blue', linestyle='--', linewidth=2, label='Gate threshold')
    plt.legend()
    
    # Calculate correlation
    correlation = np.corrcoef(weight_magnitudes, gate_values)[0, 1]
    plt.text(0.02, 0.98, f'Correlation: {correlation:.4f}',
             transform=plt.gca().transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
             fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f'Weight-gate correlation plot saved to: {save_path}')
    plt.close()
    
    return correlation


def plot_layer_wise_sparsity(model: SelfPruningNet,
                             save_path: str = 'layer_wise_sparsity.png'):
    """
    Visualize sparsity across different layers.
    """
    layer_names = []
    sparsity_percentages = []
    
    for i, layer in enumerate(model.layers):
        if isinstance(layer, PrunableLinear):
            active, total = layer.count_active_weights(threshold=1e-2)
            sparsity = 100.0 * (1.0 - active / total)
            layer_names.append(f'Layer {i}\n({layer.in_features}→{layer.out_features})')
            sparsity_percentages.append(sparsity)
    
    # Create bar plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(layer_names)), sparsity_percentages, 
                   color='steelblue', edgecolor='black', linewidth=1.5)
    
    # Color bars based on sparsity level
    for i, (bar, sparsity) in enumerate(zip(bars, sparsity_percentages)):
        if sparsity < 30:
            bar.set_color('lightgreen')
        elif sparsity < 60:
            bar.set_color('gold')
        else:
            bar.set_color('lightcoral')
    
    plt.xlabel('Layer', fontsize=12)
    plt.ylabel('Sparsity (%)', fontsize=12)
    plt.title('Layer-wise Sparsity Distribution', fontsize=14)
    plt.xticks(range(len(layer_names)), layer_names)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, sparsity) in enumerate(zip(bars, sparsity_percentages)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{sparsity:.1f}%',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f'Layer-wise sparsity plot saved to: {save_path}')
    plt.close()


def train_with_monitoring(lambda_sparsity: float,
                         num_epochs: int = 50,
                         device: torch.device = None) -> Dict:
    """
    Train model with detailed monitoring and visualization.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f'\nDetailed Training with λ = {lambda_sparsity}\n')
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, 
                                     download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, 
                                    download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    
    # Model
    model = SelfPruningNet(hidden_sizes=[512, 256, 128]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Tracking
    train_losses = []
    test_accuracies = []
    sparsity_levels = []
    
    # Training loop
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, _, _ = train_epoch(
            model, device, train_loader, optimizer, lambda_sparsity, epoch
        )
        
        # Evaluate
        test_acc = evaluate(model, device, test_loader)
        
        # Sparsity
        stats = model.get_sparsity_stats(threshold=1e-2)
        sparsity = stats['overall_sparsity_pct']
        
        # Record
        train_losses.append(train_loss)
        test_accuracies.append(test_acc)
        sparsity_levels.append(sparsity)
        
        if epoch % 5 == 0:
            print(f'Epoch {epoch}/{num_epochs}: '
                  f'Loss={train_loss:.4f}, Acc={test_acc:.2f}%, Sparsity={sparsity:.2f}%')
    
    # Generate visualizations
    plot_learning_curves(train_losses, test_accuracies, sparsity_levels, 
                        lambda_sparsity, f'learning_curves_lambda_{lambda_sparsity}.png')
    
    analyze_weight_gate_correlation(model, 
                                   f'weight_gate_correlation_lambda_{lambda_sparsity}.png')
    
    plot_layer_wise_sparsity(model, 
                            f'layer_wise_sparsity_lambda_{lambda_sparsity}.png')
    
    return {
        'lambda': lambda_sparsity,
        'final_accuracy': test_accuracies[-1],
        'final_sparsity': sparsity_levels[-1],
        'train_losses': train_losses,
        'test_accuracies': test_accuracies,
        'sparsity_levels': sparsity_levels
    }


def compare_with_baseline(num_epochs: int = 30):
    """
    Compare pruned network with unpruned baseline.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print('\n' + '='*80)
    print('Baseline Comparison: Pruned vs Unpruned')
    print('='*80 + '\n')
    
    # Train baseline (λ=0, no pruning)
    print('Training baseline (no pruning)...')
    baseline_result = train_with_monitoring(
        lambda_sparsity=0.0,
        num_epochs=num_epochs,
        device=device
    )
    
    # Train pruned version
    print('\nTraining pruned network...')
    pruned_result = train_with_monitoring(
        lambda_sparsity=0.001,
        num_epochs=num_epochs,
        device=device
    )
    
    # Comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, num_epochs + 1)
    
    # Accuracy comparison
    ax1.plot(epochs, baseline_result['test_accuracies'], 'b-', 
            linewidth=2, label='Baseline (no pruning)')
    ax1.plot(epochs, pruned_result['test_accuracies'], 'r-', 
            linewidth=2, label=f'Pruned (λ={pruned_result["lambda"]})')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy: Baseline vs Pruned', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Sparsity comparison
    ax2.plot(epochs, baseline_result['sparsity_levels'], 'b-', 
            linewidth=2, label='Baseline')
    ax2.plot(epochs, pruned_result['sparsity_levels'], 'r-', 
            linewidth=2, label='Pruned')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Sparsity (%)', fontsize=12)
    ax2.set_title('Sparsity: Baseline vs Pruned', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('baseline_comparison.png', dpi=150)
    print('\nBaseline comparison saved to: baseline_comparison.png')
    plt.close()
    
    # Summary
    print('\n' + '='*80)
    print('COMPARISON SUMMARY')
    print('='*80)
    print(f'\nBaseline (No Pruning):')
    print(f'  Final Accuracy: {baseline_result["final_accuracy"]:.2f}%')
    print(f'  Final Sparsity: {baseline_result["final_sparsity"]:.2f}%')
    print(f'\nPruned Network:')
    print(f'  Final Accuracy: {pruned_result["final_accuracy"]:.2f}%')
    print(f'  Final Sparsity: {pruned_result["final_sparsity"]:.2f}%')
    print(f'\nAccuracy Drop: {baseline_result["final_accuracy"] - pruned_result["final_accuracy"]:.2f}%')
    print(f'Model Size Reduction: {pruned_result["final_sparsity"]:.2f}%')
    print('='*80 + '\n')


def analyze_gate_evolution(num_epochs: int = 50):
    """
    Track how individual gates evolve during training.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, 
                                     download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    
    # Model
    model = SelfPruningNet(hidden_sizes=[256, 128]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lambda_sparsity = 0.001
    
    # Track specific gates (sample 100 random gates)
    layer_idx = 0
    for i, layer in enumerate(model.layers):
        if isinstance(layer, PrunableLinear):
            layer_idx = i
            break
    
    sample_size = 100
    total_gates = model.layers[layer_idx].gate_scores.numel()
    sample_indices = np.random.choice(total_gates, size=sample_size, replace=False)
    
    gate_history = {idx: [] for idx in sample_indices}
    
    print(f'\nTracking evolution of {sample_size} gates over {num_epochs} epochs...\n')
    
    # Training with gate tracking
    for epoch in range(1, num_epochs + 1):
        train_epoch(model, device, train_loader, optimizer, lambda_sparsity, epoch)
        
        # Record gate values
        gates_flat = model.layers[layer_idx].get_gates().cpu().numpy().flatten()
        for idx in sample_indices:
            gate_history[idx].append(gates_flat[idx])
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}/{num_epochs} completed')
    
    # Plot gate evolution
    plt.figure(figsize=(12, 8))
    
    epochs = range(1, num_epochs + 1)
    
    # Plot all tracked gates
    for idx, history in gate_history.items():
        final_value = history[-1]
        if final_value < 0.01:
            plt.plot(epochs, history, 'r-', alpha=0.1, linewidth=0.5)
        else:
            plt.plot(epochs, history, 'b-', alpha=0.1, linewidth=0.5)
    
    # Add custom legend
    plt.plot([], [], 'r-', linewidth=2, label='Pruned gates (final < 0.01)')
    plt.plot([], [], 'b-', linewidth=2, label='Active gates (final ≥ 0.01)')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Gate Value', fontsize=12)
    plt.title(f'Evolution of {sample_size} Individual Gates During Training (λ={lambda_sparsity})', 
             fontsize=14)
    plt.axhline(y=0.01, color='black', linestyle='--', linewidth=2, label='Pruning threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gate_evolution.png', dpi=150)
    print('\nGate evolution plot saved to: gate_evolution.png\n')
    plt.close()


if __name__ == '__main__':
    print('\n' + '='*80)
    print('Advanced Self-Pruning Network Analysis')
    print('='*80)
    
    print('\n[1/3] Running detailed training with monitoring...')
    result = train_with_monitoring(lambda_sparsity=0.001, num_epochs=30)
    
    print('\n[2/3] Comparing with baseline (no pruning)...')
    compare_with_baseline(num_epochs=20)
    
    print('\n[3/3] Analyzing gate evolution...')
    analyze_gate_evolution(num_epochs=30)
    
    print('\n' + '='*80)
    print('✓ All advanced analyses completed!')
    print('✓ Check the generated PNG files for detailed visualizations')
    print('='*80 + '\n')
