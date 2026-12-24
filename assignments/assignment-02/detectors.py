"""CPU scoring, shared by the notebooks and the offline CLI."""
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / 'models'


class CharCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 5)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(128, 1))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        pooled = self.conv(x).relu().amax(dim=2)
        return self.head(pooled).squeeze(1)


class EventGRU(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, 16, padding_idx=0)
        self.rnn = nn.GRU(16, 64, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, ids):
        lengths = (ids != 0).sum(1)
        packed = pack_padded_sequence(self.emb(ids), lengths,
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.head(hidden[-1]).squeeze(1)


def encode(rows, vocab, length):
    data = []
    for row in rows:
        if not len(row):
            raise ValueError("Empty input sequence")
        ids = [vocab.get(token, 1) for token in row[:length]]
        data.append(ids + [0] * (length - len(ids)))
    return torch.tensor(data, dtype=torch.long)


@torch.inference_mode()
def score(net, x):
    net.eval()
    return torch.cat([net(batch).sigmoid() for batch in x.split(256)]).numpy()


def load(kind):
    state = torch.load(MODELS / (kind + '.pt'), map_location='cpu', weights_only=True)
    cls = {'url': CharCNN, 'events': EventGRU}[kind]
    net = cls(len(state['vocab']) + 2)
    net.load_state_dict(state['weights'])
    return net.eval(), state
