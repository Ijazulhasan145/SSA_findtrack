import torch
import torch.nn.functional as F

def compute_ssa_scores(image_features_list, top_k=None):
    """
    Computes the Soft Semantic Alignment (SSA) consistency score for each candidate frame.
    
    Args:
        image_features_list (list of torch.Tensor): List of Alpha-CLIP image embeddings.
            Each tensor is expected to be of shape [1, D].
        top_k (int, optional): If provided, computes the mean of the top K similarities 
            (excluding self-similarity). If None, computes global mean.
            
    Returns:
        ssa_scores (torch.Tensor): A 1D tensor of shape [N] containing the consistency score 
            for each candidate. Values are typically in the range [-1, 1].
    """
    if not image_features_list:
        return torch.tensor([])

    # Stack features into shape [N, D]
    feats = torch.stack(image_features_list, dim=0).squeeze(1)
    
    # Normalize features to compute cosine similarity safely 
    # (Note: Alpha-CLIP already normalizes these, but doing it again ensures stability)
    feats = F.normalize(feats, p=2, dim=1)
    
    # Compute pairwise cosine similarity matrix [N, N]
    # sim_matrix[i, j] = cos_sim(feats[i], feats[j])
    sim_matrix = torch.matmul(feats, feats.t())
    
    if top_k is not None:
        N = sim_matrix.size(0)
        # Exclude self-similarity by setting the diagonal to -1
        mask = torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
        sim_matrix_no_self = sim_matrix.clone()
        sim_matrix_no_self.masked_fill_(mask, -1.0)
        
        # Determine actual k (cannot exceed available other frames)
        actual_k = min(top_k, N - 1)
        if actual_k > 0:
            topk_vals, _ = torch.topk(sim_matrix_no_self, k=actual_k, dim=1)
            ssa_scores = torch.mean(topk_vals, dim=1)
        else:
            # Fallback if only 1 frame is available
            ssa_scores = torch.mean(sim_matrix, dim=1)
    else:
        # Global mean (baseline SSA)
        ssa_scores = torch.mean(sim_matrix, dim=1)
    
    return ssa_scores
