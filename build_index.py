from src.semantic_search import build_or_load_index


def main():
    df, embeddings, _ = build_or_load_index(force_rebuild=True)
    print(f"Created local semantic index for {len(df)} documents.")
    print(f"Embedding matrix shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
