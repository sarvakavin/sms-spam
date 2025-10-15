import os
import pickle
from datetime import datetime

files = ['vectorizer.pkl', 'model.pkl']
for fn in files:
    if os.path.exists(fn):
        st = os.stat(fn)
        print(f"{fn}: size={st.st_size} bytes, mtime={datetime.fromtimestamp(st.st_mtime)}")
    else:
        print(f"{fn}: MISSING")

print('\nLoading pickles...')

with open('vectorizer.pkl','rb') as f:
    vec = pickle.load(f)

with open('model.pkl','rb') as f:
    model = pickle.load(f)

print('vectorizer type:', type(vec))
# vocabulary
vocab_size = None
try:
    # sklearn vectorizers have vocabulary_ mapping
    vocab = getattr(vec, 'vocabulary_', None)
    if vocab is not None:
        vocab_size = len(vocab)
    else:
        # try get_feature_names_out
        try:
            vocab_size = len(vec.get_feature_names_out())
        except Exception:
            vocab_size = 'unknown'
except Exception as e:
    vocab_size = f'error: {e}'

print('vectorizer vocab size:', vocab_size)

print('\nmodel type:', type(model))
# model expected feature count
n_in = getattr(model, 'n_features_in_', None)
print('model.n_features_in_:', n_in)

# coef shape if linear
coef = getattr(model, 'coef_', None)
if coef is not None:
    try:
        print('model.coef_.shape:', coef.shape)
    except Exception as e:
        print('error reading coef shape:', e)

# try predict with a dummy transformed vector to inspect shape mismatch safely
try:
    import numpy as np
    sample = ['this is a test']
    Xs = vec.transform(sample)
    print('vectorizer.transform(sample) shape:', Xs.shape)
    # do not call model.predict to avoid exceptions; just print what model expects vs got
    if n_in is not None:
        print('model expects n_features_in_ =', n_in)
    else:
        # fallback: infer from coef
        if coef is not None:
            print('inferred n_features from coef:', coef.shape[-1])
except Exception as e:
    print('error during sample transform:', e)

print('\nDone')