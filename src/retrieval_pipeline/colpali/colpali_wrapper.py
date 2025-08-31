import torch
from PIL import Image
from transformers import ColPaliForRetrieval, ColPaliProcessor

class ColPaliWrapper:
    def __init__(self, model_name="vidore/colpali-v1.3-hf", device=None, debug=False):
        """
        Wrapper for ColPaliForRetrieval with automatic optimization based on hardware.
        - Uses small batch size locally (for my RTX 2060).
        - Uses large batch size on high-memory GPUs (e.g., A100 on Snellius).
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.debug = debug
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"

        # Auto batch size
        if self.device == "cuda":
            if "A100" in self.gpu_name:
                self.batch_size = 16  # High-performance mode
            else:
                self.batch_size = 1  # Safe mode for smaller GPUs
        else:
            self.batch_size = 1  # CPU fallback

        print(f"Loading ColPaliForRetrieval ({model_name}) on {self.device} ({self.gpu_name}) "
              f"with batch size {self.batch_size}...")

        self.model = ColPaliForRetrieval.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto"
        )
        self.processor = ColPaliProcessor.from_pretrained(model_name)
        self.model.eval()

    def encode_queries(self, queries):
        """
        Encode a list of queries into embeddings.
        queries: List[str]
        """
        inputs_text = self.processor(text=queries, return_tensors="pt").to(self.device)
        with torch.no_grad():
            query_embeddings = self.model(**inputs_text).embeddings
        return query_embeddings

    def encode_chunks(self, chunks):
        """
        Encode a list of chunks (figure images) into embeddings.
        Adjusts batch size automatically for GPU type.
        """
        all_embeddings = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            images = [Image.open(c["image_path"]).convert("RGB") for c in batch]

            if self.debug:
                print(f"[DEBUG] Encoding batch {i//self.batch_size + 1} with {len(batch)} images...")

            inputs_images = self.processor(images=images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                emb = self.model(**inputs_images).embeddings

            # Keep on GPU if A100, otherwise move to CPU
            if "A100" in self.gpu_name:
                all_embeddings.append(emb)
            else:
                all_embeddings.append(emb.cpu())

        return torch.cat(all_embeddings, dim=0)

    def score_batch(self, queries, chunks):
        query_emb = self.encode_queries(queries)
        chunk_emb = self.encode_chunks(chunks)

        # Ensure both embeddings are on the same device
        target_device = self.device  # Use model device (usually GPU)
        query_emb = query_emb.to(target_device)
        chunk_emb = chunk_emb.to(target_device)

        scores = self.processor.score_retrieval(query_emb, chunk_emb)
        return scores
