import pickle
from app import transform_text

vec = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

def check(sample):
    tr = transform_text(sample)
    X = vec.transform([tr])
    print('transformed text:', tr)
    print('X.shape =', X.shape)
    print('model.n_features_in_ =', getattr(model,'n_features_in_',None))
    print('predict:', model.predict(X))

if __name__ == '__main__':
    check("Congratulations! You have won a free prize. Reply CLAIM now")
