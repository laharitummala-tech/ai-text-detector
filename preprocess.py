import re
import emoji

def preprocess_text(text):
    text = str(text)
    text = re.sub(r"<.*?>", "", text)                      # strip HTML
    text = re.sub(r'https?://\S+|www\.\S+', '', text)       # strip URLs
    text = emoji.demojize(text)                              # optional, keep if used in Colab
    text = re.sub(r'\s+', ' ', text).strip()                 # collapse whitespace
    return text