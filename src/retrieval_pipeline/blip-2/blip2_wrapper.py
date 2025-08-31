import torch
from PIL import Image
from transformers import Blip2ForImageTextRetrieval, AutoProcessor

class Blip2Wrapper:
    def __init__(self, model_name="Salesforce/blip2-itm-vit-g", device=None, debug=False):
        """
        Wrapper for BLIP-2 image-text retrieval.
        Uses logits_per_image for similarity scoring.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.debug = debug

        print(f"Loading BLIP-2 model ({model_name}) on {self.device}...")

        self.model = Blip2ForImageTextRetrieval.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model.eval()

    def score(self, query, chunk):
        """
        Compute similarity score for a single query and single chunk.
        Optionally logs the input text and image path for debugging.
        """
        image_path = chunk["image_path"]

        # Safe truncation of context
        MAX_TEXT_LEN = 400  # Limit context length to avoid tokenization overhead
        context_snippet = chunk.get("context", "")[:MAX_TEXT_LEN]
        text_input = f"{query} {chunk.get('caption', '')} {context_snippet}".strip()

        # Debug logging
        if self.debug:
            print(f"\n[DEBUG] Query: {query}")
            print(f"[DEBUG] Caption: {chunk.get('caption', '')[:80]}...")
            print(f"[DEBUG] Context (first 80 chars): {chunk.get('context', '')[:80]}...")
            print(f"[DEBUG] Full text (len={len(text_input)}): {text_input[:200]}...")
            print(f"[DEBUG] Image: {image_path}")

        # Process inputs with truncation
        inputs = self.processor(
            images=Image.open(image_path).convert("RGB"),
            text=text_input,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, use_image_text_matching_head=False)
            logits = outputs.logits_per_image
        return logits.item()

    def score_batch(self, queries, chunks):
        """
        Compute a (n_queries x n_chunks) similarity matrix.
        """
        all_scores = []
        for query in queries:
            row_scores = [self.score(query, c) for c in chunks]
            all_scores.append(row_scores)
        return torch.tensor(all_scores)
