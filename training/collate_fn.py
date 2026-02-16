import torch
from torch.utils.data._utils.collate import default_collate

def custom_collate_fn(batch):
    """
    Custom collate function that handles None values in batch.
    Only stacks modalities if ALL samples in the batch have that modality.
    This ensures batch consistency.
    """
    result = {}
    
    # Get all keys from first sample
    keys = batch[0].keys()
    
    for key in keys:
        values = [sample[key] for sample in batch]
        
        # Special handling for label - should always be present
        if key == "label":
            result[key] = torch.stack(values)
            continue
        
        # Skip if key ends with "_indices" (internal use)
        if key.endswith("_indices"):
            continue
        
        # Check if all values are None
        if all(v is None for v in values):
            result[key] = None
        # Check if all values are present (not None)
        elif all(v is not None for v in values):
            # All values are present - can stack normally
            if isinstance(values[0], dict):
                # For text tokens (dict), collate each key separately
                result[key] = {}
                for sub_key in values[0].keys():
                    result[key][sub_key] = torch.stack([v[sub_key] for v in values])
            else:
                # Regular tensor stacking
                try:
                    result[key] = torch.stack(values)
                except RuntimeError as e:
                    # If shapes don't match, set to None
                    result[key] = None
        else:
            # Mixed case: some None, some not - set to None to maintain batch consistency
            # This means we only process batches where all samples have the same modality
            result[key] = None
    
    return result
