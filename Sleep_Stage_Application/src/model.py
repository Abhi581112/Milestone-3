import torch
from torch import nn
NUM_CLASSES=5
SEQ_LEN=5
class CNNEncoder(nn.Module):
    def __init__(self,emb=96):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv1d(1,24,15,padding=7),nn.BatchNorm1d(24),nn.ReLU(),nn.MaxPool1d(4),
            nn.Conv1d(24,48,9,padding=4),nn.BatchNorm1d(48),nn.ReLU(),nn.MaxPool1d(4),
            nn.Conv1d(48,96,7,padding=3),nn.BatchNorm1d(96),nn.ReLU(),nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(96,emb),nn.ReLU())
    def forward(self,x):return self.layers(x.unsqueeze(1))

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=CNNEncoder();self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(96,NUM_CLASSES))
    def forward(self,x):return self.head(self.encoder(x))

class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=CNNEncoder()
        self.sequence=nn.LSTM(96,64,num_layers=1,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(128,NUM_CLASSES))
    def forward(self,x):
        b,s,t=x.shape
        features=self.encoder(x.reshape(b*s,t)).reshape(b,s,96)
        out,_=self.sequence(features)
        return self.head(out[:,s//2,:])

class CNNTransformer(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=CNNEncoder()
        self.pos=nn.Parameter(torch.zeros(1,SEQ_LEN,96))
        layer=nn.TransformerEncoderLayer(d_model=96,nhead=4,dim_feedforward=192,
                                          dropout=.1,batch_first=True,activation='gelu')
        self.sequence=nn.TransformerEncoder(layer,num_layers=1,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(96,NUM_CLASSES))
    def forward(self,x):
        b,s,t=x.shape
        z=self.encoder(x.reshape(b*s,t)).reshape(b,s,96)
        z=self.sequence(z+self.pos[:,:s,:]);return self.head(z[:,s//2,:])

MODEL_BUILDERS={'1D CNN':CNN1D,'CNN + BiLSTM':CNNBiLSTM,'CNN + Transformer':CNNTransformer}
