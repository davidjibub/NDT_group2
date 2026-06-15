from __future__ import annotations

import torch
from torch import nn


class ConvBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str,
        dropout_p: float | None = None,
    ) -> None:
        super().__init__()

        if activation == "prelu":
            act1: nn.Module = nn.PReLU(num_parameters=out_channels)
            act2: nn.Module = nn.PReLU(num_parameters=out_channels)
        elif activation == "relu":
            act1 = nn.ReLU(inplace=True)
            act2 = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        layers: list[nn.Module] = [
            nn.ReflectionPad3d(1),
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm3d(out_channels),
            act1,
            nn.ReflectionPad3d(1),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm3d(out_channels),
            act2,
        ]
        if dropout_p is not None and dropout_p > 0:
            layers.append(nn.Dropout3d(p=dropout_p))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = ConvBlock3D(
            out_channels * 2,
            out_channels,
            activation="prelu",
            dropout_p=dropout_p,
        )

    @staticmethod
    def _center_align(x: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
        for dim, target_size in enumerate(target_shape, start=2):
            current_size = x.shape[dim]
            if current_size == target_size:
                continue

            if current_size > target_size:
                start = (current_size - target_size) // 2
                end = start + target_size
                slices = [slice(None)] * x.ndim
                slices[dim] = slice(start, end)
                x = x[tuple(slices)]
            else:
                total_pad = target_size - current_size
                pad_before = total_pad // 2
                pad_after = total_pad - pad_before
                pad = [0, 0, 0, 0, 0, 0]
                pad_index = 2 * (x.ndim - dim - 1)
                pad[pad_index] = pad_before
                pad[pad_index + 1] = pad_after
                x = nn.functional.pad(x, pad)

        return x

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self._center_align(x, skip.shape[2:])
        x = torch.cat((x, skip), dim=1)
        return self.conv(x)


class PaperUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.down_block1 = ConvBlock3D(in_channels, c1, activation="prelu")
        self.down_block2 = ConvBlock3D(c1, c2, activation="prelu")
        self.down_block3 = ConvBlock3D(c2, c3, activation="prelu")

        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bridge_block = ConvBlock3D(
            c3,
            c4,
            activation="relu",
            dropout_p=dropout_p,
        )

        self.up_block3 = UpBlock3D(c4, c3, dropout_p=dropout_p)
        self.up_block2 = UpBlock3D(c3, c2, dropout_p=dropout_p)
        self.up_block1 = UpBlock3D(c2, c1, dropout_p=dropout_p)

        self.final_conv = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.down_block1(x)
        x = self.pool(enc1)

        enc2 = self.down_block2(x)
        x = self.pool(enc2)

        enc3 = self.down_block3(x)
        x = self.pool(enc3)

        x = self.bridge_block(x)

        x = self.up_block3(x, enc3)
        x = self.up_block2(x, enc2)
        x = self.up_block1(x, enc1)

        return self.final_conv(x)


if __name__ == "__main__":
    model = PaperUNet3D()
    model.eval()

    input_tensor = torch.randn(1, 2, 208, 208, 144)
    with torch.no_grad():
        output = model(input_tensor)

    print(f"Input shape: {tuple(input_tensor.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    assert output.shape == (1, 1, 208, 208, 144)
