"""Exercise 7: GANs for generating occupied-spot training images.

DCGAN (64x64) and a lighter depthwise-separable variant (32x32).
"""
import torch.nn as nn


# Weight initialization from the DCGAN paper
def init_c(layer):
    nn.init.normal_(layer.weight.data, 0.0, 0.02)
    return layer


def init_bn(layer):
    nn.init.normal_(layer.weight.data, 1.0, 0.02)
    nn.init.constant_(layer.bias.data, 0)
    return layer


# ---------------------------------------------------------------- DCGAN (64x64)


class DCGANGenerator(nn.Module):
    """Latent vector -> 64x64 image."""

    def __init__(self, latent_vector_size, feature_map_size, color_channels):
        super().__init__()
        fm = feature_map_size
        self.network = nn.Sequential(
            # Latent vector to 4x4 feature map
            init_c(nn.ConvTranspose2d(latent_vector_size, 8 * fm, 4, 1, 0, bias=False)),
            init_bn(nn.BatchNorm2d(8 * fm)),
            nn.ReLU(True),
            # Upsampling blocks
            init_c(nn.ConvTranspose2d(8 * fm, 4 * fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(4 * fm)),
            nn.ReLU(True),
            init_c(nn.ConvTranspose2d(4 * fm, 2 * fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(2 * fm)),
            nn.ReLU(True),
            init_c(nn.ConvTranspose2d(2 * fm, fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(fm)),
            nn.ReLU(True),
            # Feature map to image
            init_c(nn.ConvTranspose2d(fm, color_channels, 4, 2, 1, bias=False)),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.network(x)


class DCGANDiscriminator(nn.Module):
    """64x64 image -> probability that it is real."""

    def __init__(self, color_channels, feature_map_size):
        super().__init__()
        fm = feature_map_size
        self.network = nn.Sequential(
            init_c(nn.Conv2d(color_channels, fm, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            init_c(nn.Conv2d(fm, 2 * fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(2 * fm)),
            nn.LeakyReLU(0.2, inplace=True),
            init_c(nn.Conv2d(2 * fm, 4 * fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(4 * fm)),
            nn.LeakyReLU(0.2, inplace=True),
            init_c(nn.Conv2d(4 * fm, 8 * fm, 4, 2, 1, bias=False)),
            init_bn(nn.BatchNorm2d(8 * fm)),
            nn.LeakyReLU(0.2, inplace=True),
            init_c(nn.Conv2d(8 * fm, 1, 4, 1, 0, bias=False)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------------- Tiny GAN (32x32)


class TinyGANDiscriminatorBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise: downsample, filter channels separately
            init_c(nn.Conv2d(in_c, in_c, 4, 2, 1, groups=in_c, bias=False)),
            init_bn(nn.BatchNorm2d(in_c)),
            nn.LeakyReLU(0.2, inplace=True),
            # Pointwise: mix channels
            init_c(nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)),
            init_bn(nn.BatchNorm2d(out_c)),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TinyGANGeneratorBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            # Depthwise: filter channels separately
            init_c(nn.Conv2d(in_c, in_c, 3, 1, 1, groups=in_c, bias=False)),
            init_bn(nn.BatchNorm2d(in_c)),
            nn.ReLU(True),
            # Pointwise: mix channels
            init_c(nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)),
            init_bn(nn.BatchNorm2d(out_c)),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.block(x)


class TinyGANGenerator(nn.Module):
    """Latent vector -> 32x32 image."""

    def __init__(self, latent_vector_size, feature_map_size, color_channels):
        super().__init__()
        fm = feature_map_size
        self.network = nn.Sequential(
            init_c(nn.ConvTranspose2d(latent_vector_size, 8 * fm, 4, 1, 0, bias=False)),
            init_bn(nn.BatchNorm2d(8 * fm)),
            nn.ReLU(True),
            TinyGANGeneratorBlock(8 * fm, 4 * fm),
            TinyGANGeneratorBlock(4 * fm, 2 * fm),
            TinyGANGeneratorBlock(2 * fm, fm),
            init_c(nn.Conv2d(fm, color_channels, 3, 1, 1, bias=False)),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.network(x)


class TinyGANDiscriminator(nn.Module):
    """32x32 image -> probability that it is real."""

    def __init__(self, color_channels, feature_map_size):
        super().__init__()
        fm = feature_map_size
        self.network = nn.Sequential(
            init_c(nn.Conv2d(color_channels, fm, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            TinyGANDiscriminatorBlock(fm, 2 * fm),
            TinyGANDiscriminatorBlock(2 * fm, 4 * fm),
            init_c(nn.Conv2d(4 * fm, 1, 4, 1, 0, bias=False)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.network(x)
