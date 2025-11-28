"""
FedBN Models - Federated Batch Normalization

Models that maintain local batch normalization layers to handle
feature distribution shifts between clients while learning a shared
global model for other parameters.

Reference: Li et al. "Federated Learning on Non-IID Features via Local 
Batch Normalization" (ICLR 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FedBNHeartDiseaseBaseline(nn.Module):
    """
    FedBN-enhanced baseline model for Heart Disease prediction.
    
    This model maintains global batch normalization parameters during 
    aggregation, allowing each client to use its own normalization 
    statistics locally while contributing a shared global model.
    
    Parameters:
    -----------
    input_dim : int
        Input feature dimension (default: 13 for Heart Disease)
    output_dim : int
        Output dimension (default: 1 for binary classification)
    hidden_dim : int
        Hidden dimension for the hidden layer (default: 64)
    use_batch_norm : bool
        Whether to use batch normalization (default: True)
    """
    
    def __init__(self, input_dim=13, output_dim=1, hidden_dim=64, use_batch_norm=True):
        super(FedBNHeartDiseaseBaseline, self).__init__()
        self.use_batch_norm = use_batch_norm
        
        # Shared global layers (will be aggregated)
        self.shared_fc1 = nn.Linear(input_dim, hidden_dim)
        self.shared_fc2 = nn.Linear(hidden_dim, output_dim)
        
        # Local batch normalization layers (NOT aggregated)
        if self.use_batch_norm:
            self.bn1 = nn.BatchNorm1d(input_dim, track_running_stats=False)
            self.bn2 = nn.BatchNorm1d(hidden_dim, track_running_stats=False)
    
    def forward(self, x):
        """
        Forward pass with local batch normalization.
        
        Parameters:
        -----------
        x : torch.Tensor
            Input features of shape (batch_size, input_dim)
            
        Returns:
        --------
        torch.Tensor
            Output predictions
        """
        if self.use_batch_norm and self.training:
            # Only apply batch norm during training
            x = self.bn1(x)
        
        x = self.shared_fc1(x)
        x = F.relu(x)
        
        if self.use_batch_norm and self.training:
            # Only apply batch norm during training
            x = self.bn2(x)
        
        x = self.shared_fc2(x)
        return torch.sigmoid(x)
    
    def get_shared_parameters(self):
        """Get only the shared (aggregatable) parameters."""
        return [p for name, p in self.named_parameters() if 'bn' not in name]
    
    def get_local_parameters(self):
        """Get only the local (non-aggregatable) batch norm parameters."""
        return [p for name, p in self.named_parameters() if 'bn' in name]


class FedBNTCGABaseline(nn.Module):
    """
    FedBN-enhanced baseline model for TCGA-BRCA cancer classification.
    
    This model combines shared dense layers with local batch normalization
    for handling feature distribution shifts in cancer genomic data.
    
    Parameters:
    -----------
    input_size : int
        Input feature dimension (default: 39 for TCGA-BRCA)
    output_dim : int
        Output dimension (default: 1 for binary classification)
    hidden_dim : int
        Hidden dimension (default: 128)
    use_batch_norm : bool
        Whether to use batch normalization (default: True)
    """
    
    def __init__(self, input_size=39, output_dim=1, hidden_dim=128, use_batch_norm=True):
        super(FedBNTCGABaseline, self).__init__()
        self.use_batch_norm = use_batch_norm
        
        # Shared global layers
        self.shared_fc1 = nn.Linear(input_size, hidden_dim)
        self.shared_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.shared_fc3 = nn.Linear(hidden_dim // 2, output_dim)
        
        # Local batch normalization layers
        if self.use_batch_norm:
            self.bn1 = nn.BatchNorm1d(input_size, track_running_stats=False)
            self.bn2 = nn.BatchNorm1d(hidden_dim, track_running_stats=False)
            self.bn3 = nn.BatchNorm1d(hidden_dim // 2, track_running_stats=False)
    
    def forward(self, x):
        """Forward pass with local batch normalization."""
        if self.use_batch_norm and self.training:
            x = self.bn1(x)
        
        x = self.shared_fc1(x)
        x = F.relu(x)
        
        if self.use_batch_norm and self.training:
            x = self.bn2(x)
        
        x = self.shared_fc2(x)
        x = F.relu(x)
        
        if self.use_batch_norm and self.training:
            x = self.bn3(x)
        
        x = self.shared_fc3(x)
        return x  # Output logits for TCGA
    
    def get_shared_parameters(self):
        """Get only the shared (aggregatable) parameters."""
        return [p for name, p in self.named_parameters() if 'bn' not in name]
    
    def get_local_parameters(self):
        """Get only the local (non-aggregatable) batch norm parameters."""
        return [p for name, p in self.named_parameters() if 'bn' in name]


class FedBNIXISegmentation(nn.Module):
    """
    FedBN-enhanced model for IXI brain MRI segmentation.
    
    Uses a simple convolutional architecture with local batch normalization
    for medical image segmentation tasks.
    
    Parameters:
    -----------
    in_channels : int
        Number of input channels (default: 1 for grayscale MRI)
    out_channels : int
        Number of output classes (default: 3 for brain segmentation)
    use_batch_norm : bool
        Whether to use batch normalization (default: True)
    """
    
    def __init__(self, in_channels=1, out_channels=3, use_batch_norm=True):
        super(FedBNIXISegmentation, self).__init__()
        self.use_batch_norm = use_batch_norm
        
        # Shared convolutional encoder
        self.shared_conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.shared_conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.shared_conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Shared decoder
        self.shared_deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.shared_deconv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.shared_out = nn.Conv2d(32, out_channels, kernel_size=1)
        
        # Local batch normalization layers
        if self.use_batch_norm:
            self.bn1 = nn.BatchNorm2d(32, track_running_stats=False)
            self.bn2 = nn.BatchNorm2d(64, track_running_stats=False)
            self.bn3 = nn.BatchNorm2d(128, track_running_stats=False)
            self.bn_deconv1 = nn.BatchNorm2d(64, track_running_stats=False)
            self.bn_deconv2 = nn.BatchNorm2d(32, track_running_stats=False)
    
    def forward(self, x):
        """Forward pass with local batch normalization."""
        # Encoder
        x = self.shared_conv1(x)
        if self.use_batch_norm and self.training:
            x = self.bn1(x)
        x = F.relu(x)
        
        x = self.shared_conv2(x)
        if self.use_batch_norm and self.training:
            x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        
        x = self.shared_conv3(x)
        if self.use_batch_norm and self.training:
            x = self.bn3(x)
        x = F.relu(x)
        
        # Decoder
        x = self.shared_deconv1(x)
        if self.use_batch_norm and self.training:
            x = self.bn_deconv1(x)
        x = F.relu(x)
        
        x = self.shared_deconv2(x)
        if self.use_batch_norm and self.training:
            x = self.bn_deconv2(x)
        x = F.relu(x)
        
        x = self.shared_out(x)
        return x  # Output logits
    
    def get_shared_parameters(self):
        """Get only the shared (aggregatable) parameters."""
        return [p for name, p in self.named_parameters() if 'bn' not in name]
    
    def get_local_parameters(self):
        """Get only the local (non-aggregatable) batch norm parameters."""
        return [p for name, p in self.named_parameters() if 'bn' in name]
