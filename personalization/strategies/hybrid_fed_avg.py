"""
Hybrid Federated Averaging Strategy

Combines FedAvg with:
1. Local Batch Normalization (FedBN) - handles feature distribution shift
2. Divergence-based Aggregation Weighting - fair participation

Reference: 
- Li et al., "Federated Learning on Non-IID Features via Local Batch Normalization" (ICLR 2021)
- Paper: Benchmarking and Extending FLamby on Personalization Methods
"""

import torch
import torch.nn as nn
from typing import List, Callable, Dict, Optional, Tuple
import numpy as np
from copy import deepcopy


class HybridFedAvg:
    """
    Hybrid Federated Averaging combining FedBN and divergence-based aggregation.
    
    This strategy:
    1. Performs local training on each client's data
    2. Keeps batch normalization layers locally (FedBN approach)
    3. Weights aggregation based on data distribution divergence
    4. Aggregates only shared parameters
    
    Parameters:
    -----------
    training_dataloaders : List[torch.utils.data.DataLoader]
        Data loaders for each client
    model : nn.Module
        The federated model (should have get_shared_parameters method)
    loss : nn.Module or Callable
        Loss function
    optimizer_class : type
        Optimizer class (e.g., torch.optim.SGD)
    learning_rate : float
        Learning rate for local training
    num_updates : int
        Number of local training steps per round
    nrounds : int
        Total number of federated rounds
    use_divergence_weighting : bool
        Whether to use divergence-based aggregation weighting
    divergence_metric : str
        Type of divergence metric ("l2", "cosine", "wasserstein", "mmd")
    device : str
        Device to run on ("cpu" or "cuda")
    """
    
    def __init__(
        self,
        training_dataloaders: List[torch.utils.data.DataLoader],
        model: nn.Module,
        loss: nn.Module,
        optimizer_class: type = torch.optim.SGD,
        learning_rate: float = 0.01,
        num_updates: int = 100,
        nrounds: int = 100,
        use_divergence_weighting: bool = True,
        divergence_metric: str = "l2",
        device: str = "cpu",
    ):
        self.training_dataloaders = training_dataloaders
        self.model = model.to(device)
        self.loss = loss
        self.optimizer_class = optimizer_class
        self.learning_rate = learning_rate
        self.num_updates = num_updates
        self.nrounds = nrounds
        self.use_divergence_weighting = use_divergence_weighting
        self.divergence_metric = divergence_metric
        self.device = device
        self.num_clients = len(training_dataloaders)
        
        # Store global model for divergence computation
        self.global_model_params = None
        
        # Track metrics
        self.round_losses = []
        self.client_weights = {}
    
    def local_train(
        self,
        client_id: int,
        local_epochs: int = 1,
    ) -> Tuple[Dict, float]:
        """
        Perform local training on a client.
        
        Parameters:
        -----------
        client_id : int
            Client identifier
        local_epochs : int
            Number of local training epochs
            
        Returns:
        --------
        Tuple[Dict, float]
            Updated model state dict and training loss
        """
        dataloader = self.training_dataloaders[client_id]
        client_model = deepcopy(self.model)
        
        # Get only shared parameters for optimization
        if hasattr(client_model, 'get_shared_parameters'):
            shared_params = client_model.get_shared_parameters()
            optimizer = self.optimizer_class(shared_params, lr=self.learning_rate)
        else:
            optimizer = self.optimizer_class(client_model.parameters(), lr=self.learning_rate)
        
        client_model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(local_epochs):
            for batch_idx, (X, y) in enumerate(dataloader):
                if batch_idx >= self.num_updates:
                    break
                
                X, y = X.to(self.device), y.to(self.device)
                
                # Skip batches with size 1 to avoid batch norm issues
                if X.shape[0] == 1:
                    continue
                
                optimizer.zero_grad()
                outputs = client_model(X)
                loss = self.loss(outputs, y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(1, num_batches)
        return client_model.state_dict(), avg_loss
    
    def compute_client_divergence(
        self,
        client_id: int,
        global_model: nn.Module,
        client_model: nn.Module,
    ) -> float:
        """
        Compute divergence metric for a client.
        
        Uses gradient-based divergence between local and global models.
        
        Parameters:
        -----------
        client_id : int
            Client identifier
        global_model : nn.Module
            Global model
        client_model : nn.Module
            Locally trained client model
            
        Returns:
        --------
        float
            Computed divergence value
        """
        if self.divergence_metric == "l2":
            divergence = 0.0
            global_params = list(global_model.parameters())
            client_params = list(client_model.parameters())
            
            for g_p, c_p in zip(global_params, client_params):
                divergence += torch.norm(g_p - c_p).item() ** 2
            
            return torch.sqrt(torch.tensor(divergence)).item()
        
        elif self.divergence_metric == "cosine":
            global_vec = torch.cat([p.flatten() for p in global_model.parameters()])
            client_vec = torch.cat([p.flatten() for p in client_model.parameters()])
            
            similarity = torch.nn.functional.cosine_similarity(
                global_vec.unsqueeze(0),
                client_vec.unsqueeze(0)
            )
            return (1 - similarity).item()
        
        else:
            # Default to equal weighting
            return 1.0 / self.num_clients
    
    def aggregate_models(
        self,
        client_models: List[Tuple[nn.Module, float]],
    ) -> nn.Module:
        """
        Aggregate client models with optional divergence-based weighting.
        
        Parameters:
        -----------
        client_models : List[Tuple[nn.Module, float]]
            List of (client_model, divergence) tuples
            
        Returns:
        --------
        nn.Module
            Aggregated global model
        """
        aggregated_model = deepcopy(self.model)
        
        # Compute aggregation weights
        if self.use_divergence_weighting:
            divergences = [div for _, div in client_models]
            # Inverse weighting: lower divergence -> higher weight
            eps = 1e-8
            inverse_divs = [1.0 / (d + eps) for d in divergences]
            sum_inverse = sum(inverse_divs)
            weights = [inv_div / sum_inverse for inv_div in inverse_divs]
        else:
            weights = [1.0 / self.num_clients] * self.num_clients
        
        # Store weights for logging
        self.client_weights = {i: w for i, w in enumerate(weights)}
        
        # Aggregate shared parameters only
        if hasattr(aggregated_model, 'get_shared_parameters'):
            # Only aggregate shared parameters
            aggregated_state = aggregated_model.state_dict()
            
            # Initialize aggregated parameters to zero
            for key in aggregated_state:
                if 'bn' not in key:  # Skip batch norm parameters
                    aggregated_state[key] = torch.zeros_like(aggregated_state[key])
            
            # Weighted aggregation
            for client_model, weight in zip([m for m, _ in client_models], weights):
                client_state = client_model.state_dict()
                for key in aggregated_state:
                    if 'bn' not in key:  # Only aggregate non-BN parameters
                        aggregated_state[key] += weight * client_state[key]
            
            aggregated_model.load_state_dict(aggregated_state, strict=False)
        else:
            # Fallback: standard FedAvg aggregation
            aggregated_state = aggregated_model.state_dict()
            
            for key in aggregated_state:
                aggregated_state[key] = torch.zeros_like(aggregated_state[key])
            
            for client_model, weight in zip([m for m, _ in client_models], weights):
                client_state = client_model.state_dict()
                for key in aggregated_state:
                    aggregated_state[key] += weight * client_state[key]
            
            aggregated_model.load_state_dict(aggregated_state)
        
        return aggregated_model
    
    def run(self) -> Tuple[nn.Module, Dict]:
        """
        Run the hybrid federated learning algorithm.
        
        Returns:
        --------
        Tuple[nn.Module, Dict]
            Final aggregated model and metrics dictionary
        """
        print(f"Starting Hybrid FedAvg with {self.num_clients} clients for {self.nrounds} rounds")
        print(f"Using divergence weighting: {self.use_divergence_weighting}")
        print(f"Divergence metric: {self.divergence_metric}")
        
        global_model = deepcopy(self.model)
        metrics = {
            "round_losses": [],
            "client_weights_history": [],
            "divergences": []
        }
        
        for round_num in range(self.nrounds):
            # Local training phase
            client_models_with_loss = []
            client_models_for_aggregation = []
            divergences = []
            
            for client_id in range(self.num_clients):
                # Load global model to client
                client_model = deepcopy(global_model)
                
                # Local training
                state_dict, loss = self.local_train(
                    client_id,
                    local_epochs=1
                )
                client_model.load_state_dict(state_dict)
                
                # Compute divergence
                divergence = self.compute_client_divergence(
                    client_id,
                    global_model,
                    client_model
                )
                divergences.append(divergence)
                
                client_models_for_aggregation.append((client_model, divergence))
                client_models_with_loss.append((client_model, loss))
            
            # Aggregation phase
            global_model = self.aggregate_models(client_models_for_aggregation)
            
            # Record metrics
            avg_loss = np.mean([loss for _, loss in client_models_with_loss])
            self.round_losses.append(avg_loss)
            metrics["round_losses"].append(avg_loss)
            metrics["client_weights_history"].append(dict(self.client_weights))
            metrics["divergences"].append(divergences)
            
            if (round_num + 1) % max(1, self.nrounds // 10) == 0:
                avg_divergence = np.mean(divergences)
                print(
                    f"Round {round_num + 1}/{self.nrounds}: "
                    f"Loss={avg_loss:.4f}, Avg Divergence={avg_divergence:.4f}"
                )
        
        print("Hybrid FedAvg training completed!")
        return global_model, metrics
