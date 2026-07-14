import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MAX_JOBS = 500
BATCH_SIZE = 25


def main():
    from src.search.job_search import load_jobs_from_csv, _is_valid_title
    from src.search.embed import embed_documents
    from vectorstore.faiss_store import FAISSStore
    from src.config import settings

    print("=" * 60)
    print(f"SmartHire GenAI - Building FAISS Index")
    print(f"MAX_JOBS={MAX_JOBS}, BATCH_SIZE={BATCH_SIZE}")
    print("=" * 60)

    os.makedirs(settings.VECTORSTORE_DIR, exist_ok=True)
    index_path = settings.FAISS_INDEX_PATH
    metadata_path = settings.FAISS_METADATA_PATH

    print(f"\nLoading up to {MAX_JOBS} quality-filtered jobs from CSV...")
    all_jobs = load_jobs_from_csv(max_jobs=MAX_JOBS)

    # Count stats
    total_loaded = len(all_jobs)
    skipped_count = 0
    valid_titles = 0
    for j in all_jobs:
        if not j.get("title") or not _is_valid_title(j.get("title", "")):
            skipped_count += 1
        else:
            valid_titles += 1

    print(f"Loaded {total_loaded} quality jobs (valid titles: {valid_titles}, skipped: {skipped_count})")
    print(f"Sample titles: {[j['title'][:55] for j in all_jobs[:5]]}")

    if not all_jobs:
        print("ERROR: No jobs loaded. Check CSV files in data/jobs/")
        sys.exit(1)

    vectors = []
    successful_jobs = []
    total_batches = (len(all_jobs) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\nBatch size: {BATCH_SIZE}")
    print(f"Jobs: {len(all_jobs)}")
    print(f"Expected embedding API requests: {total_batches}")
    print()

    for i in range(0, len(all_jobs), BATCH_SIZE):
        batch = all_jobs[i:i + BATCH_SIZE]
        batch_texts = [j["text"] for j in batch]
        batch_num = i // BATCH_SIZE + 1

        try:
            batch_vectors = embed_documents(batch_texts)
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"\nFATAL: Batch {batch_num} embedding failed. Cannot continue build.")
            sys.exit(1)

        vectors.extend(batch_vectors)
        successful_jobs.extend(batch)
        bar_len = 30
        pct = (i + len(batch)) / len(all_jobs)
        filled = int(bar_len * pct)
        bar = "=" * filled + " " * (bar_len - filled)
        print(f"  [{bar}] {int(pct * 100):3d}%  batch {batch_num}/{total_batches} ({i+len(batch)}/{len(all_jobs)})")

    print("\n" + "=" * 60)
    print("EMBEDDING SUMMARY")
    print(f"  Jobs loaded from CSV:  {total_loaded}")
    print(f"  Jobs with valid titles: {valid_titles}")
    print(f"  Jobs skipped:          {skipped_count}")
    print(f"  Batches completed:     {total_batches}")
    print(f"  Vectors generated:     {len(vectors)}")
    print(f"  Jobs in index:         {len(successful_jobs)}")

    # Build fresh index with ONLY successfully embedded jobs
    if len(vectors) != len(successful_jobs):
        print(f"\nFATAL: Vector count ({len(vectors)}) != job count ({len(successful_jobs)})")
        print("       This indicates a logic bug in the embedding loop. Aborting.")
        sys.exit(1)

    dim = len(vectors[0])
    store = FAISSStore(dim)
    store.add(vectors, successful_jobs)
    store.save(index_path, metadata_path)

    # Verify FAISS vs metadata match
    nvec = store.index.ntotal
    nmeta = len(successful_jobs)
    if nvec != nmeta:
        print(f"\nFATAL: FAISS index has {nvec} vectors but metadata has {nmeta} entries.")
        print("       Data corruption detected. Aborting.")
        sys.exit(1)

    print(f"  FAISS vectors:         {nvec}")
    print(f"  Metadata entries:      {nmeta}")
    print(f"  Verification:          OK")
    print("=" * 60)

    # Sample search
    from src.search.job_search import search_jobs
    results = search_jobs("Python developer data science", store, top_k=3)
    print("\nSample search (query: 'Python developer data science'):")
    for r in results:
        print(f"  - {r.get('title', '?')[:60]} (score: {r.get('score', 0):.2f})")
    print(f"\n[OK] Build complete. Index contains {store.index.ntotal} job embeddings.")


if __name__ == "__main__":
    main()
