import json, os, re, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

HERE = os.path.dirname(os.path.abspath(__file__))

class CharCNN(nn.Module):
    def __init__(self, V, kernel=5):
        super().__init__()
        self.emb = nn.Embedding(V, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=kernel)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, lengths=None):
        x = self.emb(x).transpose(1, 2)
        x = torch.relu(self.conv(x)).max(dim=2).values
        return self.fc(self.drop(x)).squeeze(1)

class LogGRU(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.emb = nn.Embedding(E, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.fc(h[-1]).squeeze(1)

def encode(items, vocab, L):
    X = np.zeros((len(items), L), dtype=np.int64)
    lengths = np.ones(len(items), dtype=np.int64)
    for i, item in enumerate(items):
        ids = [vocab.get(token, 1) for token in item[:L]]
        X[i, :len(ids)] = ids
        lengths[i] = max(len(ids), 1)
    return torch.tensor(X), torch.tensor(lengths)

def main(in_file, out_file):
    df = pd.read_csv(in_file)
    if 'url' in df.columns:
        cfg = json.load(open(f'{HERE}/cnn_config.json'))
        model, weights = CharCNN(cfg['V']), 'cnn.pt'
        items = [str(u).strip() for u in df['url']]
        vocab = cfg['char2id']
    elif 'events' in df.columns:
        cfg = json.load(open(f'{HERE}/rnn_config.json'))
        model, weights = LogGRU(cfg['E']), 'rnn.pt'
        items = [re.findall(r'E\d+', str(s)) for s in df['events']]
        vocab = cfg['event2id']
    else:
        sys.exit('The CSV needs a column "url" or "events"')
    model.load_state_dict(torch.load(f'{HERE}/{weights}', map_location='cpu'))
    model.eval()
    X, lengths = encode(items, vocab, cfg['L'])
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            scores.append(torch.sigmoid(model(X[i:i+1024], lengths[i:i+1024])))
    df['score'] = torch.cat(scores).numpy()
    df['alert'] = (df['score'] >= cfg['threshold']).astype(int)
    df.to_csv(out_file, index=False)
    print(f'{len(df)} rows, {df["alert"].sum()} alerts, threshold {cfg["threshold"]:.4f} -> {out_file}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
