import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import CONV_CHANNELS, ENCODER_DROPOUT, FEED_FORWARD, HEADS, LAYERS, WIDTH


class PositionalEncoding(nn.Module):
    def __init__(self, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, WIDTH)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        scale = torch.exp(torch.arange(0, WIDTH, 2).float() * (-math.log(10000.0) / WIDTH))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * scale), torch.cos(position * scale)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def transformer():
    layer = nn.TransformerEncoderLayer(WIDTH, HEADS, FEED_FORWARD, ENCODER_DROPOUT, batch_first=True)
    return nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)


class CalendarEncoder(nn.Module):
    def __init__(self, channels, ranges):
        super().__init__()
        c = CONV_CHANNELS
        self.ranges = ranges
        self.local = nn.Sequential(
            nn.Conv1d(channels, c, 7, padding=3), nn.GELU(), nn.Conv1d(c, c, 7, padding=3), nn.GELU()
        )
        self.down = nn.Sequential(
            nn.Conv1d(c, 2 * c, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(2 * c, WIDTH, 5, stride=2, padding=2),
            nn.GELU(),
        )
        self.position = PositionalEncoding()
        self.context = transformer()
        self.head = nn.Sequential(
            nn.Conv1d(WIDTH + c, c, 5, padding=2), nn.GELU(), nn.Dropout(ENCODER_DROPOUT), nn.Conv1d(c, 2, 1)
        )

    def forward(self, x, doy):
        local = self.local(x)
        context = self.context(self.position(self.down(local).transpose(1, 2))).transpose(1, 2)
        context = F.interpolate(context, size=x.shape[-1], mode="linear", align_corners=False)
        logits = self.head(torch.cat([context, local], 1))
        dates, log_p, admissible = [], [], []
        for j, event in enumerate(("sowing", "maturing")):
            low, high = self.ranges[event]
            allowed = (doy >= low) & (doy <= high)
            log_p.append(torch.log_softmax(logits[:, j].masked_fill(~allowed, -1e4), -1))
            dates.append((log_p[-1].exp() * doy).sum(-1))
            admissible.append(allowed)
        d, m = dates
        return d, (m - d).clamp(*self.ranges["length"]), log_p, admissible


class TemporalEncoder(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.project = nn.Linear(features, WIDTH)
        self.position = PositionalEncoding()
        self.encoder = transformer()

    def forward(self, x):
        h = self.encoder(self.position(self.project(x)))
        return torch.cat([h.mean(1), h.max(1).values], -1)
