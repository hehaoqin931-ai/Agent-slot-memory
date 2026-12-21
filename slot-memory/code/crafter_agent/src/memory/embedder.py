from experiments.slot_memory_map.slot_memory import FixedEmbedding, local_embedding


def build_embedder(name="all-MiniLM-L6-v2", width=None):
    if name == "lexical-hash-v1":
        return local_embedding(width or 512)
    if name != "all-MiniLM-L6-v2":
        raise ValueError(f"Unsupported embedding model {name!r}")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    native_width = model.get_sentence_embedding_dimension()
    if width is not None and width != native_width:
        raise ValueError(f"{name} requires width {native_width}, got {width}")
    return FixedEmbedding(
        lambda texts: model.encode(list(texts), convert_to_tensor=True, show_progress_bar=False),
        native_width, name,
    )
