from transformers import AutoTokenizer
from config import MAX_TEXT_LENGTH

tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")

def preprocess_text(text):
    tokens = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_TEXT_LENGTH,
        return_tensors="pt"
    )
    return tokens