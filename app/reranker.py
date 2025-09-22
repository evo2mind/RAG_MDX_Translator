from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

    @torch.no_grad()
    def rerank(self, query: str, docs: list[str], top_n=8):
        pairs = [(query, d) for d in docs]
        inputs = self.tokenizer([p[0] for p in pairs], [p[1] for p in pairs],
                                padding=True, truncation=True, return_tensors="pt", max_length=512)
        scores = self.model(**inputs).logits.squeeze(-1).tolist()
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d for d,_ in ranked[:top_n]]
