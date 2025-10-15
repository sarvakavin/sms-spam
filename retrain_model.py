import pandas as pd
import nltk
import string
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


# ensure necessary NLTK data is available
nltk.download('punkt')
# some NLTK releases use 'punkt_tab' resource; download it as a fallback if present
try:
    nltk.download('punkt_tab')
except Exception:
    pass
nltk.download('stopwords')

ps = PorterStemmer()


def transform_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stopwords.words('english') and t not in string.punctuation]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)


def main():
    print("Loading dataset sms-spam.csv...")
    # read with utf-8-sig to correctly handle files that include a UTF-8 BOM
    df = pd.read_csv('sms-spam.csv', encoding='utf-8-sig')

    # drop completely-empty unnamed columns (some CSV exports include extra empty columns)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # normalize column names (strip BOM and whitespace) so headers like '\ufeffv1' match
    df.columns = [str(c).strip().lstrip('\ufeff').strip() for c in df.columns]

    # try common known headers from the dataset (v1=label, v2=text)
    if 'v1' in df.columns and 'v2' in df.columns:
        label_col = 'v1'
        text_col = 'v2'
    elif 'type' in df.columns and 'text' in df.columns:
        label_col = 'type'
        text_col = 'text'
    else:
        # try other common variations
        possible_label_cols = [c for c in df.columns if c.lower() in ('label', 'class', 'type', 'v1')]
        possible_text_cols = [c for c in df.columns if c.lower() in ('message', 'text', 'sms', 'v2')]
        if possible_label_cols and possible_text_cols:
            label_col = possible_label_cols[0]
            text_col = possible_text_cols[0]
        else:
            raise RuntimeError('Could not find label/text columns in sms-spam.csv. Columns: ' + ','.join(df.columns))

    print(f"Using label='{label_col}', text='{text_col}'")

    # map labels to numeric if necessary
    y = df[label_col].map(lambda x: 1 if str(x).strip().lower() in ('spam', '1', 'true', 'yes') else 0)

    print('Applying text preprocessing...')
    X_text = df[text_col].fillna('').astype(str).apply(transform_text)

    print('Vectorizing with TfidfVectorizer...')
    vec = TfidfVectorizer(max_features=3000)
    X = vec.fit_transform(X_text)

    print('Splitting dataset...')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print('Training LogisticRegression...')
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    print('Evaluating...')
    preds = model.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    print('Saving vectorizer.pkl and model.pkl...')
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vec, f)
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print('Done. New pickles written to vectorizer.pkl and model.pkl')


if __name__ == '__main__':
    main()
