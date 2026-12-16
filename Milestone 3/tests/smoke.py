import numpy as np
from io import BytesIO
from app import app,predictor
x=np.random.default_rng(42).normal(0,1e-5,(8,3000)).astype('float32')
p,t=predictor.predict(x)
assert p.shape==(8,5) and np.allclose(p.sum(1),1)
client=app.test_client()
assert client.get('/').status_code==200
assert client.post('/',data={'edf':(BytesIO(b'invalid'),'bad.txt')}).status_code==400
assert client.post('/',data={'edf':(BytesIO(b'invalid'),'bad.edf')}).status_code==400
print('Synthetic inference and Flask smoke tests passed; CPU seconds:',t)
