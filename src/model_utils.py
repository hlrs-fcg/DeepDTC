import torch
import numpy as np

#function to save a (trained) model to a specified path
def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

#this function loads a model and sets it to evaluation mode
#arguments can be passed to the model if it allows for.
def load_model(model_class, path, device=None, **model_kwargs):
    """
    Load model from path with a flexible architecture.
    
    Args:
        model_class: Class of the model to instantiate (e.g., simpleConvNnOrtho).
        path: Path to the .pth file.
        device: Optional torch device. If None, will infer.
        model_kwargs: Additional kwargs passed to model constructor (e.g., input_size).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(**model_kwargs)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model of type {model_class.__name__} loaded from {path}")
    return model

def denormalize_labels(normalized_preds, mean, std):
    return normalized_preds * torch.tensor(std, dtype=normalized_preds.dtype).to(normalized_preds.device) + \
           torch.tensor(mean, dtype=normalized_preds.dtype).to(normalized_preds.device)
