# The three networks of the flyer extractor (same role as MNIST_ViTNet.py).
#
#   LineDetector : U-Net.  flyer image -> mask of where the text lines are
#   LineRecognizer : CNN + BiLSTM + CTC.  crop of one text line -> the characters in it
#   LineTagger   : char-CNN + BiGRU.  all lines of a flyer -> a tag (title/date/time/...) for every line
#
# A plain CNN can't output a string of text, and "is this line the date or the time?" depends on what the
# line says, so the job is split into these three steps.

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.experiments.ImageDataset.flyer_extractor.Flyer_DataLoader import GEO_DIM, TAGS


def conv_bn_relu(in_ch, out_ch, k=3):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


def double_conv(in_ch, out_ch):
    return nn.Sequential(conv_bn_relu(in_ch, out_ch), conv_bn_relu(out_ch, out_ch))


class LineDetector(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        b = base
        # encoder: image gets 2x smaller each step (1, 1/2, 1/4, 1/8, 1/16)
        self.enc1, self.enc2, self.enc3 = double_conv(3, b), double_conv(b, 2 * b), double_conv(2 * b, 4 * b)
        self.enc4, self.enc5 = double_conv(4 * b, 8 * b), double_conv(8 * b, 8 * b)
        # dilated convs at 1/16 resolution so the net sees the layout of the flyer, not just local strokes
        self.context = nn.Sequential(conv_bn_relu(8 * b, 8 * b),
                                     nn.Conv2d(8 * b, 8 * b, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(8 * b), nn.ReLU(inplace=True),
                                     nn.Conv2d(8 * b, 8 * b, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(8 * b), nn.ReLU(inplace=True))
        # decoder: upsample and join with the matching encoder output (the "U" in U-Net)
        self.dec4, self.dec3 = double_conv(16 * b, 4 * b), double_conv(8 * b, 2 * b)
        self.dec2, self.dec1 = double_conv(4 * b, b), double_conv(2 * b, b)
        self.head = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    @staticmethod
    def up(t, ref):
        return F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)

    def forward(self, x):                                  # x: (B, 3, S, S), S divisible by 16
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.context(self.enc5(self.pool(e4)))
        d4 = self.dec4(torch.cat([self.up(e5, e4), e4], 1))
        d3 = self.dec3(torch.cat([self.up(d4, e3), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3, e2), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2, e1), e1], 1))
        return self.head(d1)                               # (B, 1, S, S) logits, >0 means "text line"


class LineRecognizer(nn.Module):
    # input (B, 3, 48, W) with W a multiple of 4 ==> output (T, B, n_chars+1) log-probabilities, T = W/4
    def __init__(self, n_chars, hidden=192):
        super().__init__()

        def block(in_ch, out_ch, pool=None):
            layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True)]
            return layers + ([nn.MaxPool2d(pool)] if pool else [])

        # height 48 -> 3 (width only shrinks 4x, so every ~4 pixels gives one "time step" for the LSTM)
        self.cnn = nn.Sequential(*block(3, 64, (2, 2)), *block(64, 128, (2, 2)), *block(128, 256), *block(256, 256, (2, 1)),
                                 *block(256, 384), *block(384, 384, (2, 1)))
        self.rnn = nn.LSTM(384, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, n_chars + 1)       # +1 for the CTC blank

    def forward(self, x):
        f = self.cnn(x).mean(2)                            # (B, 384, T)
        out, _ = self.rnn(f.transpose(1, 2))               # (B, T, 2*hidden)
        return F.log_softmax(self.fc(out), -1).transpose(0, 1)


class LineTagger(nn.Module):
    def __init__(self, n_chars, emb=48, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(n_chars + 2, emb, padding_idx=0)
        self.conv3, self.conv5 = nn.Conv1d(emb, 96, 3, padding=1), nn.Conv1d(emb, 96, 5, padding=2)
        self.geo = nn.Sequential(nn.Linear(GEO_DIM, 64), nn.ReLU())
        self.mix = nn.Sequential(nn.Linear(192 + 64, 256), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, len(TAGS))

    def forward(self, chars, geo):
        # chars (B, L, MAX_CHARS) long, geo (B, L, GEO_DIM) ==> logits (B, L, number of tags)
        B, L, T = chars.shape
        c = chars.reshape(B * L, T)
        e = self.emb(c).transpose(1, 2)
        valid = (c > 0).unsqueeze(1)
        h = torch.cat([F.relu(self.conv3(e)), F.relu(self.conv5(e))], 1).masked_fill(~valid, -1e4).max(2).values
        h = torch.where(h < -1e3, torch.zeros_like(h), h).view(B, L, -1)     # empty (padding) lines -> zeros
        h = self.mix(torch.cat([h, self.geo(geo)], -1))
        out, _ = self.gru(h)                                # each line also sees all the other lines
        return self.out(out)
