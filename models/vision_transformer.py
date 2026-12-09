"""Exercise 6: Vision Transformer trained from scratch on 224x224 RGB spots."""
import torch
import torch.nn as nn

from .base import ParkingModel


class CustomVisionTransformer(ParkingModel):
    def __init__(self, patch_size=16, embedding_length=768, img_size=224, layer_count=3):
        super().__init__()
        self.patch_size = patch_size
        self.embedding_length = embedding_length
        self.patch_count = (img_size // patch_size) ** 2

        # Split image into patches and embed each one
        self.patch_layer = nn.Conv2d(3, embedding_length, kernel_size=patch_size, stride=patch_size)

        # CLS token + learned positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_length))
        self.positional_embedding = nn.Parameter(
            torch.randn(1, self.patch_count + 1, embedding_length)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_length,
            nhead=12,
            dim_feedforward=embedding_length * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=layer_count, enable_nested_tensor=False
        )

        self.classification_head = nn.Sequential(
            nn.LayerNorm(embedding_length), nn.Linear(embedding_length, 1)
        )

    def forward(self, x):
        # (B, 3, H, W) -> (B, patches, embedding)
        x = self.patch_layer(x).flatten(2).transpose(1, 2)

        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) + self.positional_embedding

        x = self.transformer(x)
        return self.classification_head(x[:, 0])
