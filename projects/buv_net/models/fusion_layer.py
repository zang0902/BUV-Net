# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossViewAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            # dropout=dropout,
            batch_first=True  # Input shape is (B, L, D)
        )
        self.norm = nn.LayerNorm(embed_dim)
        # self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value):
        """
        Args:
            query: (B, Lq, D) - Query of current view
            key_value: (B, L_kv, D) - Key and value concatenated from other views
        """
        attn_output, _ = self.attention(
            query=query,
            key=key_value,
            value=key_value
        )
        # attn_output = self.dropout(attn_output)
        output = self.norm(attn_output + query)
        return output

class CvaFusionLayer(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_heads=4):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        # self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        
        # Cross-view cross-attention layer
        self.cross_view_attention = CrossViewAttention(
            embed_dim=out_dim,
            num_heads=num_heads,
            # dropout=dropout
        )
        
        # Final attention weight generation layer
        self.final_attention = nn.Linear(out_dim, 1)

    def forward(self, x):
        B, N_views, N_segs, D = x.size()
        
        # Split views: each view shape is (B, N_segs, D)
        views = [x[:, i] for i in range(N_views)]  # List length is N_views

        # Process each view with fully connected layers
        processed_views = []
        for view in views:
            # processed = self.fc2(self.dropout(self.fc1(view)))  # (B, N_segs, out_dim)
            processed = self.fc2(self.fc1(view))  # (B, N_segs, out_dim)
            processed_views.append(processed)

        # Perform cross-view attention for each view (using other views as key/value)
        cross_attn_outputs = []
        for i in range(N_views):
            # Current view as query
            query = processed_views[i]  # (B, N_segs, out_dim)

            # Other views concatenated as key and value
            other_views = [v for j, v in enumerate(processed_views) if j != i]
            key_value = torch.cat(other_views, dim=1)  # (B, (N_views-1)*N_segs, out_dim)
            
            # Cross-view attention computation
            attn_output = self.cross_view_attention(
                query=query,
                key_value=key_value
            )  # (B, N_segs, out_dim)
            cross_attn_outputs.append(attn_output)
        

        # Concatenate attention outputs from all views
        all_attn = torch.cat(cross_attn_outputs, dim=1)  # (B, N_views*N_segs, out_dim)

        # Generate final attention weights
        attention_scores = self.final_attention(all_attn)  # (B, N_views*N_segs, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)

        # Weighted sum to get final output
        x = (all_attn * attention_weights).sum(dim=1)  # (B, out_dim)
        
        return x

class CvaFusionModel(nn.Module):
    # CrossViewAttention
    def __init__(self, in_dim, hidden_dim, out_dim, num_classes, num_heads=4):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.fusion_layer = CvaFusionLayer(
            in_dim, hidden_dim, in_dim, num_heads,
        )
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.act = nn.ReLU()
        # self.dropout = nn.Dropout(0.2)
        self.ln2 = nn.LayerNorm(in_dim)
        self.fc2 = nn.Linear(out_dim, num_classes)
    
    def forward(self, x):
        x = self.ln(x)
        res = x.view(x.size(0), -1, x.size(-1)).sum(dim=1)
        x = self.fusion_layer(x)
        x = self.ln2(x + res)
        x = self.fc1(x)
        x = self.act(x)
        # x = self.dropout(x)
        x = self.fc2(x)
        return x

class PreFusionLayer(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(PreFusionLayer, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        B, N_views, N_segs, D = x.size()
        x = x.view(B, N_views * N_segs, D)  # B, L, D 
        x = self.fc1(x)
        x = self.fc2(x)

        # Average multiple clips scores
        x = torch.mean(x, dim=1)
        return x
    
class ImprovedPreFusionLayer(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(ImprovedPreFusionLayer, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

        # New: Multi-head attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=out_dim, 
            num_heads=4,  # Adjustable parameter, e.g., 2/4/8
            dropout=0.1
        )
        # New: Secondary attention weight generation layer
        self.final_attention = nn.Linear(out_dim, 1)

    def forward(self, x):
        B, N_views, N_segs, D = x.size()
        x = x.view(B, N_views * N_segs, D)  # B, L, D 
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)

        # Concatenate attention outputs from all views
        x_perm = x.permute(1, 0, 2)  # (L, B, out_dim)
        attn_output, _ = self.attention(x_perm, x_perm, x_perm)   # Self attention
        x_attn = attn_output.permute(1, 0, 2)  # (B, L, out_dim)
        # Generate final attention weights
        attention_scores = self.final_attention(x_attn)  # (B, N_views*N_segs, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)

        # Weighted sum to get final output
        x = (x_attn * attention_weights).sum(dim=1)  # (B, out_dim)

        return x

# Define model
class FusionModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_classes):
        super(FusionModel, self).__init__()
        self.fusion_layer = PreFusionLayer(in_dim, hidden_dim, out_dim)
        self.act = nn.ReLU()
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x):
        x = self.fusion_layer(x)
        x = self.act(x)
        x = self.fc(x)
        return x

class ImprovedFusionModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_classes):
        super(ImprovedFusionModel, self).__init__()
        self.fusion_layer = ImprovedPreFusionLayer(in_dim, hidden_dim, out_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x):
        x = self.fusion_layer(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc(x)
        return x

def build_from_cfg(cfg, registry, default_args=None):
    """
    Create model instance from configuration dictionary.

    Args:
        cfg (dict): Configuration dictionary containing model type and parameters.
        registry (dict): Registry containing all available model classes.
        default_args (dict, optional): Default parameters. Defaults to None.

    Returns:
        nn.Module: Created model instance.
    """
    if default_args is None:
        default_args = {}

    # Get model class type
    cfg = dict(cfg)
    model_type = cfg.pop('type')
    if model_type not in registry:
        raise ValueError(f"Model type {model_type} not found in registry.")

    # Get model class
    model_cls = registry[model_type]

    # Merge default arguments and configuration arguments
    final_args = {**default_args, **cfg}

    # Create model instance
    model = model_cls(**final_args)
    return model


if __name__ == '__main__':
    # Parameter settings (based on your actual configuration)
    BATCH_SIZE = 4
    MAX_VIEW_NUM = 5
    N_SEGS = 10
    FEATURE_DIM = 768
    HIDDEN_DIM = 512
    OUT_DIM = 256
    NUM_CLASSES = 2

    # Randomly generate input data
    x = torch.randn(BATCH_SIZE, MAX_VIEW_NUM, N_SEGS, FEATURE_DIM)  # (B, 5, 10, 768)

    print("Input shape:", x.shape)

    # Build model
    model = CvaFusionModel(
        in_dim=FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        out_dim=OUT_DIM,
        num_classes=NUM_CLASSES,
        num_heads=4
    )

    print("Model built")

    # Forward propagation
    with torch.no_grad():
        output = model(x)

    print("Output shape:", output.shape)  # Should be (B, num_classes) = (4, 2)

    # Simple verification
    assert output.shape == (BATCH_SIZE, NUM_CLASSES), f"Wrong output shape: {output.shape}"
    print("✅ Model forward propagation test passed!")