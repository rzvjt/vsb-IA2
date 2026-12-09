import torch
import torch.nn as nn


class ParkingModel(nn.Module):
    """Base for all spot classifiers: one logit output, 1 = occupied."""

    def load(self, path):
        """Load weights saved by the training notebooks and switch to eval mode."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.load_state_dict(state)
        return self.eval()
