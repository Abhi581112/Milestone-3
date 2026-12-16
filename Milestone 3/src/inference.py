import json, time
from pathlib import Path
import numpy as np
import torch
from scipy import signal
from .model import MODEL_BUILDERS

class Predictor:
    def __init__(self, folder):
        folder=Path(folder)
        self.config=c=json.loads((folder/'config.json').read_text())
        self.labels=json.loads((folder/'classes.json').read_text())
        assert self.labels==c['classes']
        self.model=MODEL_BUILDERS[c['best_model']]().cpu()
        checkpoint=torch.load(folder/c['checkpoint'],map_location='cpu',weights_only=True)
        assert checkpoint['model_name']==c['best_model']
        self.model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.model.eval()
        self.sequence=checkpoint['sequence']
        self.sos=signal.butter(c['butter_order'],c['bandpass'],btype='bandpass',fs=c['sample_rate'],output='sos')
    def predict(self, epochs, starts=None):
        c=self.config
        x=np.asarray(epochs,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=c['n_samples'] or not len(x) or not np.isfinite(x).all():
            raise ValueError('Expected finite, complete 30-second EEG epochs in volts.')
        starts=np.arange(len(x))*c['n_samples'] if starts is None else np.asarray(starts)
        if starts.shape!=(len(x),) or np.any(np.diff(starts)<=0): raise ValueError('Invalid epoch start times.')
        start=time.perf_counter()
        x=signal.sosfiltfilt(self.sos,x,axis=-1).astype(np.float32)
        x=np.clip((x-c['mean'])/c['std'],-c['clip'],c['clip']).astype(np.float32)
        w=c['sequence_length']; half=w//2
        idx=np.empty((len(x),w),dtype=np.int64)
        bounds=np.r_[0,np.flatnonzero(np.diff(starts)!=c['n_samples'])+1,len(x)]
        for a,b in zip(bounds[:-1],bounds[1:]):
            idx[a:b]=np.clip(np.arange(a,b)[:,None]+np.arange(-half,half+1),a,b-1)
        out=[]
        with torch.inference_mode():
            for a in range(0,len(x),64):
                data=x[idx[a:a+64]] if self.sequence else x[a:a+64]
                out.append(self.model(torch.from_numpy(data.copy())).softmax(1).numpy())
        return np.concatenate(out),time.perf_counter()-start
    def read_edf(self,path):
        import mne
        c=self.config
        raw=mne.io.read_raw_edf(path,include=[c['channel']],preload=False,verbose='ERROR')
        try:
            if c['channel'] not in raw.ch_names: raise ValueError('Required EEG channel: '+c['channel'])
            if not np.isclose(raw.info['sfreq'],c['sample_rate']): raise ValueError('Expected 100 Hz sampling rate.')
            n=c['n_samples']; count=raw.n_times//n
            if not count or count>5760: raise ValueError('Recording must contain 30 seconds to 48 hours of EEG.')
            x=raw.get_data(picks=[c['channel']],start=0,stop=count*n)[0].astype(np.float32).reshape(-1,n)
            return x
        finally: raw.close()
