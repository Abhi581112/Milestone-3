import sys
import numpy as np
from pathlib import Path
from src.inference import Predictor
p=Predictor(Path(__file__).resolve().parents[1]/'model')
z=np.load(sys.argv[1]); probs,t=p.predict(z['epochs'],z['starts']); chosen=z['chosen']; ref=z['probabilities']; actual=probs[chosen]
print('Colab probabilities:\n',ref,'\nLocal probabilities:\n',actual)
print('Maximum absolute difference:',np.max(np.abs(ref-actual)))
np.testing.assert_allclose(actual,ref,atol=0.0005,rtol=0)
print('Parity passed (absolute tolerance 0.0005). CPU processing and inference seconds:',t)
