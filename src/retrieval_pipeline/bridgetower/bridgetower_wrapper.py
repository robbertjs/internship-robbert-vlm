import torch
from PIL import Image
from transformers import BridgeTowerProcessor, BridgeTowerForImageAndTextRetrieval

class BridgeTowerWrapper:
    def __init__(self, model_name="BridgeTower/bridgetower-large-itm-mlm-itc", device=None, debug=False):
        """
        Wrapper for BridgeTower image-text retrieval.
        Loads the model with CUDA support if available.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.debug = debug
        print(f"Loading BridgeTower model ({model_name}) on {self.device}...")

        # Load model (no safetensors enforced here, using default, this just works)
        self.model = BridgeTowerForImageAndTextRetrieval.from_pretrained(
            model_name,
            use_safetensors=True, # otherwise would not work nicely with pytorch
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)

        self.processor = BridgeTowerProcessor.from_pretrained(model_name)
        self.model.eval()

    def score(self, query, chunk):
        """
        Compute similarity score for a single query and chunk.
        query: str
        chunk: dict with 'image_path', optional 'caption' and 'context'.
        """
        image_path = chunk["image_path"]

        # Safely truncate text
        MAX_TEXT_LEN = 400
        caption = chunk.get("caption", "")
        context = chunk.get("context", "")[:MAX_TEXT_LEN]
        text_input = f"{query} {caption} {context}".strip()

        # Debug logs
        if self.debug:
            print(f"\n[DEBUG] Query: {query}")
            print(f"[DEBUG] Caption: {caption[:80]}...")
            print(f"[DEBUG] Context (first 80 chars): {context[:80]}...")
            print(f"[DEBUG] Full text (len={len(text_input)}): {text_input[:200]}...")
            print(f"[DEBUG] Image: {image_path}")

        # Process inputs
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, text=text_input, return_tensors="pt", truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, 1]  # Probability of matching
        return logits.item()

    def score_batch(self, queries, chunks):
        """
        Compute a similarity matrix (n_queries x n_chunks).
        """
        all_scores = []
        for query in queries:
            row_scores = [self.score(query, c) for c in chunks]
            all_scores.append(row_scores)
        return torch.tensor(all_scores)
