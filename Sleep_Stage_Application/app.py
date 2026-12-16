import csv, io, tempfile
from pathlib import Path
import numpy as np
from flask import Flask, render_template, request
from src.inference import Predictor
BASE=Path(__file__).resolve().parent
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=256*1024*1024
predictor=Predictor(BASE/'model')
@app.errorhandler(413)
def too_large(e): return render_template('index.html',error='File exceeds 256 MB.',config=predictor.config),413
@app.route('/',methods=['GET','POST'])
def index():
    if request.method=='GET': return render_template('index.html',config=predictor.config)
    f=request.files.get('edf')
    if not f or not f.filename or not f.filename.lower().endswith('.edf'):
        return render_template('index.html',config=predictor.config,error='Please upload a valid .edf recording.'),400
    try:
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'recording.edf'; f.save(path)
            x=predictor.read_edf(path); probs,elapsed=predictor.predict(x)
        pred=probs.argmax(1); conf=probs.max(1); labels=predictor.labels
        rows=[dict(epoch=i+1,minutes=i/2,stage=labels[k],confidence=round(float(conf[i]),6),probabilities=[round(float(v),6) for v in probs[i]]) for i,k in enumerate(pred)]
        counts=[int((pred==i).sum()) for i in range(len(labels))]
        data=dict(rows=rows,counts=counts,labels=labels,epochs=len(rows),sleep_minutes=(len(rows)-counts[0])/2,mean_conf=float(conf.mean()),low=int((conf<.6).sum()),elapsed=elapsed,filename=f.filename)
        return render_template('index.html',config=predictor.config,result=data)
    except Exception as e:
        app.logger.warning('Input processing failed: %s',type(e).__name__)
        error=str(e) if isinstance(e,ValueError) else 'Unable to process this EDF. Check the file and EEG channel.'
        return render_template('index.html',config=predictor.config,error=error),400
if __name__=='__main__': app.run(host='127.0.0.1',port=5000,debug=False)
