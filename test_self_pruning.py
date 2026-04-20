"""
Unit Tests for Self-Pruning Neural Network
Tests core functionality and edge cases

Run with: python test_self_pruning.py
"""

import torch
import torch.nn as nn
import numpy as np
import unittest

from self_pruning_network import PrunableLinear, SelfPruningNet


class TestPrunableLinear(unittest.TestCase):
    """Test suite for PrunableLinear layer."""
    
    def setUp(self):
        """Set up test fixtures."""
        torch.manual_seed(42)
        self.layer = PrunableLinear(10, 5)
    
    def test_initialization(self):
        """Test proper initialization of parameters."""
        # Check parameter shapes
        self.assertEqual(self.layer.weight.shape, (5, 10))
        self.assertEqual(self.layer.gate_scores.shape, (5, 10))
        self.assertEqual(self.layer.bias.shape, (5,))
        
        # Check that parameters are registered
        param_names = [name for name, _ in self.layer.named_parameters()]
        self.assertIn('weight', param_names)
        self.assertIn('gate_scores', param_names)
        self.assertIn('bias', param_names)
    
    def test_forward_shape(self):
        """Test forward pass output shape."""
        batch_size = 32
        x = torch.randn(batch_size, 10)
        output = self.layer(x)
        
        self.assertEqual(output.shape, (batch_size, 5))
    
    def test_gradient_flow(self):
        """Test that gradients flow through both weights and gates."""
        x = torch.randn(4, 10)
        output = self.layer(x)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertIsNotNone(self.layer.gate_scores.grad)
        self.assertIsNotNone(self.layer.bias.grad)
        
        # Check that gradients are non-zero
        self.assertTrue(torch.any(self.layer.weight.grad != 0))
        self.assertTrue(torch.any(self.layer.gate_scores.grad != 0))
    
    def test_gate_values_range(self):
        """Test that gate values are in [0, 1] range."""
        gates = self.layer.get_gates()
        
        self.assertTrue(torch.all(gates >= 0))
        self.assertTrue(torch.all(gates <= 1))
    
    def test_pruning_effect(self):
        """Test that setting gate_scores to -inf effectively zeros output."""
        x = torch.randn(4, 10)
        
        # Normal forward pass
        output_normal = self.layer(x)
        
        # Force all gates to close
        with torch.no_grad():
            self.layer.gate_scores.fill_(-100)  # sigmoid(-100) ≈ 0
        
        output_pruned = self.layer(x)
        
        # Output should be close to just the bias
        expected = self.layer.bias.unsqueeze(0).expand(4, -1)
        self.assertTrue(torch.allclose(output_pruned, expected, atol=1e-5))
    
    def test_count_active_weights(self):
        """Test active weight counting."""
        # Set some gates to zero
        with torch.no_grad():
            # Half below threshold, half above
            self.layer.gate_scores[:, :5] = -10  # sigmoid(-10) ≈ 0
            self.layer.gate_scores[:, 5:] = 10   # sigmoid(10) ≈ 1
        
        active, total = self.layer.count_active_weights(threshold=1e-2)
        
        self.assertEqual(total, 50)  # 5 * 10
        self.assertAlmostEqual(active, 25, delta=2)  # Approximately half
    
    def test_no_bias(self):
        """Test layer works without bias."""
        layer_no_bias = PrunableLinear(10, 5, bias=False)
        x = torch.randn(4, 10)
        output = layer_no_bias(x)
        
        self.assertEqual(output.shape, (4, 5))
        self.assertIsNone(layer_no_bias.bias)


class TestSelfPruningNet(unittest.TestCase):
    """Test suite for SelfPruningNet."""
    
    def setUp(self):
        """Set up test fixtures."""
        torch.manual_seed(42)
        self.model = SelfPruningNet(hidden_sizes=[128, 64])
    
    def test_initialization(self):
        """Test model architecture."""
        # Count PrunableLinear layers
        prunable_layers = [layer for layer in self.model.layers 
                          if isinstance(layer, PrunableLinear)]
        
        # Should have 3 PrunableLinear layers (input->128, 128->64, 64->10)
        self.assertEqual(len(prunable_layers), 3)
        
        # Check layer sizes
        self.assertEqual(prunable_layers[0].in_features, 3072)  # 32*32*3
        self.assertEqual(prunable_layers[0].out_features, 128)
        self.assertEqual(prunable_layers[-1].out_features, 10)  # CIFAR-10 classes
    
    def test_forward_shape(self):
        """Test forward pass with CIFAR-10 sized input."""
        batch_size = 16
        x = torch.randn(batch_size, 3, 32, 32)
        output = self.model(x)
        
        self.assertEqual(output.shape, (batch_size, 10))
    
    def test_sparsity_loss_computation(self):
        """Test sparsity loss computation."""
        sparsity_loss = self.model.compute_sparsity_loss()
        
        # Should be a scalar
        self.assertEqual(sparsity_loss.dim(), 0)
        
        # Should be positive
        self.assertGreater(sparsity_loss.item(), 0)
    
    def test_sparsity_stats(self):
        """Test sparsity statistics calculation."""
        stats = self.model.get_sparsity_stats(threshold=1e-2)
        
        # Check required keys
        self.assertIn('total_active', stats)
        self.assertIn('total_weights', stats)
        self.assertIn('overall_sparsity_pct', stats)
        self.assertIn('layer_stats', stats)
        
        # Check values are reasonable
        self.assertGreaterEqual(stats['total_active'], 0)
        self.assertLessEqual(stats['total_active'], stats['total_weights'])
        self.assertGreaterEqual(stats['overall_sparsity_pct'], 0)
        self.assertLessEqual(stats['overall_sparsity_pct'], 100)
    
    def test_get_all_gates(self):
        """Test collecting gates from all layers."""
        gates = self.model.get_all_gates()
        
        # Should have 3 gate tensors
        self.assertEqual(len(gates), 3)
        
        # All should be tensors
        for gate in gates:
            self.assertIsInstance(gate, torch.Tensor)
    
    def test_gradient_flow_through_network(self):
        """Test gradients flow through entire network."""
        x = torch.randn(8, 3, 32, 32)
        target = torch.randint(0, 10, (8,))
        
        output = self.model(x)
        loss = nn.functional.cross_entropy(output, target)
        
        # Add sparsity loss
        sparsity_loss = self.model.compute_sparsity_loss()
        total_loss = loss + 0.001 * sparsity_loss
        
        total_loss.backward()
        
        # Check gradients exist in all PrunableLinear layers
        for layer in self.model.layers:
            if isinstance(layer, PrunableLinear):
                self.assertIsNotNone(layer.weight.grad)
                self.assertIsNotNone(layer.gate_scores.grad)
    
    def test_sparsity_increases_with_lambda(self):
        """Test that higher lambda leads to more sparsity (simplified test)."""
        # This is a conceptual test - in practice would need actual training
        # Here we just check that sparsity loss increases with more open gates
        
        # Set all gates to near 1
        for layer in self.model.layers:
            if isinstance(layer, PrunableLinear):
                with torch.no_grad():
                    layer.gate_scores.fill_(10)
        
        high_gate_loss = self.model.compute_sparsity_loss()
        
        # Set all gates to near 0
        for layer in self.model.layers:
            if isinstance(layer, PrunableLinear):
                with torch.no_grad():
                    layer.gate_scores.fill_(-10)
        
        low_gate_loss = self.model.compute_sparsity_loss()
        
        # More open gates should have higher sparsity loss
        self.assertGreater(high_gate_loss.item(), low_gate_loss.item())


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and potential issues."""
    
    def test_zero_division_in_sparsity_stats(self):
        """Test that sparsity calculation handles edge cases."""
        model = SelfPruningNet(hidden_sizes=[10])
        
        # Force all gates above threshold
        for layer in model.layers:
            if isinstance(layer, PrunableLinear):
                with torch.no_grad():
                    layer.gate_scores.fill_(10)
        
        stats = model.get_sparsity_stats(threshold=1e-2)
        
        # Should not raise errors
        self.assertEqual(stats['overall_sparsity_pct'], 0.0)
    
    def test_very_small_network(self):
        """Test with minimal network size."""
        small_model = SelfPruningNet(hidden_sizes=[10])
        x = torch.randn(2, 3, 32, 32)
        output = small_model(x)
        
        self.assertEqual(output.shape, (2, 10))
    
    def test_large_batch_size(self):
        """Test with large batch."""
        model = SelfPruningNet(hidden_sizes=[64])
        x = torch.randn(512, 3, 32, 32)
        output = model(x)
        
        self.assertEqual(output.shape, (512, 10))
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme gate values."""
        layer = PrunableLinear(10, 5)
        
        # Test with extreme gate_scores
        with torch.no_grad():
            layer.gate_scores.fill_(100)  # Very large
        
        gates_large = layer.get_gates()
        self.assertTrue(torch.all(torch.isfinite(gates_large)))
        
        with torch.no_grad():
            layer.gate_scores.fill_(-100)  # Very small
        
        gates_small = layer.get_gates()
        self.assertTrue(torch.all(torch.isfinite(gates_small)))


class TestTrainingCompatibility(unittest.TestCase):
    """Test compatibility with training procedures."""
    
    def test_optimizer_compatibility(self):
        """Test that model works with common optimizers."""
        model = SelfPruningNet(hidden_sizes=[32])
        
        # Test with different optimizers
        optimizers = [
            torch.optim.Adam(model.parameters(), lr=0.001),
            torch.optim.SGD(model.parameters(), lr=0.01),
            torch.optim.RMSprop(model.parameters(), lr=0.001)
        ]
        
        for optimizer in optimizers:
            x = torch.randn(4, 3, 32, 32)
            target = torch.randint(0, 10, (4,))
            
            optimizer.zero_grad()
            output = model(x)
            loss = nn.functional.cross_entropy(output, target)
            loss.backward()
            optimizer.step()
            
            # Should complete without errors
            self.assertTrue(True)
    
    def test_device_transfer(self):
        """Test model can be moved to different devices."""
        model = SelfPruningNet(hidden_sizes=[32])
        
        # Test CPU
        model_cpu = model.to('cpu')
        x_cpu = torch.randn(2, 3, 32, 32)
        output_cpu = model_cpu(x_cpu)
        self.assertEqual(output_cpu.device.type, 'cpu')
        
        # Test CUDA if available
        if torch.cuda.is_available():
            model_cuda = model.to('cuda')
            x_cuda = torch.randn(2, 3, 32, 32).to('cuda')
            output_cuda = model_cuda(x_cuda)
            self.assertEqual(output_cuda.device.type, 'cuda')


def run_tests():
    """Run all test suites."""
    print('\n' + '='*80)
    print('Running Unit Tests for Self-Pruning Neural Network')
    print('='*80 + '\n')
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test cases
    suite.addTests(loader.loadTestsFromTestCase(TestPrunableLinear))
    suite.addTests(loader.loadTestsFromTestCase(TestSelfPruningNet))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestTrainingCompatibility))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print('\n' + '='*80)
    print('Test Summary')
    print('='*80)
    print(f'Tests run: {result.testsRun}')
    print(f'Successes: {result.testsRun - len(result.failures) - len(result.errors)}')
    print(f'Failures: {len(result.failures)}')
    print(f'Errors: {len(result.errors)}')
    print('='*80 + '\n')
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
