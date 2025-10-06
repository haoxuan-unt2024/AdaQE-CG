import os
import json
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


import requests
from requests.adapters import HTTPAdapter, Retry
import pandas as pd
from tqdm import tqdm
from huggingface_hub import HfApi, DatasetCard



HF_TOKEN = os.getenv("HF_TOKEN", "").strip() 
MAX_WORKERS_THREAD = int(os.getenv("MAX_WORKERS", "10"))
# DOWNLOADS_THRESHOLD = int(os.getenv("DOWNLOADS_THRESHOLD", "0")) 


SAVE_DIR = "dataset"
os.makedirs(SAVE_DIR, exist_ok=True)


save_path = os.path.join(SAVE_DIR, "hf_datasets.jsonl")
progress_path = os.path.join(SAVE_DIR, "progress.json")
combined_file_path = os.path.join(SAVE_DIR, "combined_enriched_datasets.jsonl")
final_file_path = os.path.join(SAVE_DIR, "dataset_with_cards_paper.jsonl")



def build_session():
    session = requests.Session()
    retries = Retry(
        total=8,
        connect=8,
        read=8,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=50, pool_maxsize=50)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "hf-datasets-crawler/1.2"})
    return session


SESSION = build_session()



api = HfApi(token=HF_TOKEN if HF_TOKEN else None)


def backoff_sleep(attempt, response=None, base_delay=1.0, max_delay=60.0):
    wait_time = min(max_delay, base_delay * (2 ** attempt))
    try:
        if response is not None:
            ra = response.headers.get("Retry-After")
            if ra:
                wait_time = float(ra)
    except Exception:
        pass
    wait_time = random.uniform(wait_time * 0.5, wait_time * 1.5)
    print(f"Retrying in {wait_time:.2f}s [Retry {attempt + 1}]")
    time.sleep(wait_time)


write_lock = threading.Lock()
def write_jsonl(path, obj):
    line = json.dumps(obj, ensure_ascii=False, default=str)
    with write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def has_arxiv_or_doi_tags(tags):

    if not tags or not isinstance(tags, list):
        return False
    
    for tag in tags:
        if isinstance(tag, str):
            tag_lower = tag.lower()
            if tag_lower.startswith("arxiv:") or tag_lower.startswith("doi:"):
                return True
    return False


def fetch_all_datasets():
    if os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            progress = json.load(f)
        url = progress.get("next_url") or "https://huggingface.co/api/datasets?sort=trendingScore"
        page_count = progress.get("page_count", 0)
        print(f"from {page_count} ...")
        is_first = False
    else:
        url = "https://huggingface.co/api/datasets?sort=trendingScore"
        page_count = 0
        is_first = True
        print("collect...")


    urls = []


    with tqdm(desc="collect", initial=page_count) as pbar:
        while True:
            try:
                resp = SESSION.get(url, timeout=30)
            except requests.exceptions.RequestException as e:
                print(f"{e}.")
                success = False
                for attempt in range(5):
                    backoff_sleep(attempt)
                    try:
                        resp = SESSION.get(url, timeout=30)
                        success = True
                        break
                    except requests.exceptions.RequestException as e2:
                        print(f"Failed: {e2}")
                if not success:
                    print("stop")
                    break


            if resp.status_code != 200:
                print(f"faild: {resp.status_code}")
                if resp.status_code in (429, 500, 502, 503, 504):
                    for attempt in range(5):
                        backoff_sleep(attempt, resp)
                        resp = SESSION.get(url, timeout=30)
                        if resp.status_code == 200:
                            break
                if resp.status_code != 200:
                    print("stop")
                    break


            try:
                data = resp.json()
            except ValueError:
                print("json requirement")
                break


            if not data:
                print("no data")
                break



            filtered_data = []
            for d in data:
                tags = d.get("tags", [])
                if has_arxiv_or_doi_tags(tags):
                    filtered_data.append(d)
                    print(f"Keep dataset {d.get('id', 'unknown')} with tags: {[t for t in tags if t.lower().startswith(('arxiv:', 'doi:'))]}")
                else:
                    print(f"Skip dataset {d.get('id', 'unknown')} - no arxiv/doi tags")


            if not filtered_data:
                print("continue...")
            else:
                page_data = [{"datasetId": d.get("id", ""), "fullJson": d} for d in filtered_data]
                if is_first and os.path.exists(save_path):
                    os.remove(save_path)
                for row in page_data:
                    write_jsonl(save_path, row)
                is_first = False


            page_count += 1
            pbar.update(1)


            link_header = resp.headers.get("Link")
            if not link_header or 'rel="next"' not in link_header:
                print("final page")
                break


            parts = [p.strip() for p in link_header.split(",")]
            next_url = None
            for part in parts:
                if 'rel="next"' in part:
                    a = part.find("<"); b = part.find(">")
                    if a != -1 and b != -1:
                        next_url = part[a + 1:b]
                        break


            if not next_url:
                print("stop。")
                break


            urls.append(next_url)
            progress = {"next_url": next_url, "page_count": page_count, "total_processed": page_count}
            with open(progress_path, "w", encoding="utf-8") as f:
                json.dump(progress, f, ensure_ascii=False)


            url = next_url


    if os.path.exists(progress_path):
        os.remove(progress_path)
        print("Done")


    if os.path.exists(save_path):
        cnt = sum(1 for _ in open(save_path, "r", encoding="utf-8"))
        print(f"collect {cnt} from {page_count} ")
        ids, fulls = [], []
        with open(save_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                ids.append(obj.get("datasetId", ""))
                fulls.append(obj.get("fullJson", {}))
        df = pd.DataFrame({"datasetId": ids, "fullJson": fulls})
    else:
        df = pd.DataFrame(columns=["datasetId", "fullJson"])
        print("null")


    return df, urls


def fetch_metadata_and_dataset_card(dataset_id, fulljson):
    max_retries = 8



    metadata = None
    for attempt in range(max_retries):
        try:
            info = api.dataset_info(dataset_id)
            metadata = info.__dict__.copy()
            break
        except requests.exceptions.HTTPError as e:
            response = getattr(e, "response", None)
            status = getattr(response, "status_code", None)
            if status == 404:
                print(f"Dataset {dataset_id} not found, skipping.")
                return None
            elif status == 429:
                print(f"Rate limit for metadata {dataset_id}: {e}.")
                backoff_sleep(attempt, response)
            else:
                print(f"HTTPError for metadata {dataset_id}: {e}.")
                backoff_sleep(attempt, response)
        except requests.exceptions.RequestException as e:
            print(f"Requests error for metadata {dataset_id}: {e}")
            backoff_sleep(attempt)
        except Exception as e:
            print(f"Other error for metadata {dataset_id}: {e}")
            backoff_sleep(attempt)


    if metadata is None:
        print(f"Failed to fetch metadata for {dataset_id} after {max_retries} retries.")
        return None



    downloads = metadata.get("downloads", 0) or 0
    print(f"Processing dataset: {dataset_id} downloads={downloads}")



    dataset_card_str = None
    time.sleep(0.1)
    for attempt in range(max_retries):
        try:
            card = DatasetCard.load(dataset_id, token=HF_TOKEN if HF_TOKEN else None)
            dataset_card_str = str(card) if card is not None else None
            break
        except requests.exceptions.HTTPError as e:
            response = getattr(e, "response", None)
            status = getattr(response, "status_code", None)
            if status == 404:
                print(f"Dataset card for {dataset_id} not found.")
                dataset_card_str = None
                break
            elif status == 429:
                print(f"Rate limit for dataset card {dataset_id}: {e}.")
                backoff_sleep(attempt, response)
            else:
                print(f"HTTPError for dataset card {dataset_id}: {e}.")
                backoff_sleep(attempt, response)
        except requests.exceptions.RequestException as e:
            print(f"Requests error for dataset card {dataset_id}: {e}")
            backoff_sleep(attempt)
        except Exception as e:
            print(f"Other error for dataset card {dataset_id}: {e}")
            backoff_sleep(attempt)


    return {
        "datasetId": dataset_id,
        "fullJson": fulljson,
        "metadata": metadata,
        "datasetCard": dataset_card_str
    }


def main():
    print("Step 1: Fetching all datasets with arxiv/doi tags...")
    dataset_df, _ = fetch_all_datasets()
    print(f"shape: {dataset_df.shape}")



    processed_ids = set()
    if os.path.exists(combined_file_path):
        with open(combined_file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    did = obj.get("datasetId")
                    if did:
                        processed_ids.add(did)
                except Exception:
                    continue
        print(f" {len(processed_ids)} skip id")



    if not dataset_df.empty:
        dataset_df = dataset_df[~dataset_df["datasetId"].isin(processed_ids)].reset_index(drop=True)



    if not os.path.exists(combined_file_path):
        open(combined_file_path, "w", encoding="utf-8").close()


    print("Step 2: Enriching datasets with metadata and cards...")
    total_tasks = len(dataset_df)


    futures = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_THREAD) as executor:
        for _, row in dataset_df.iterrows():
            futures.append(executor.submit(fetch_metadata_and_dataset_card, row["datasetId"], row["fullJson"]))


        for f in tqdm(as_completed(futures), total=total_tasks, desc="Processing datasets"):
            try:
                result = f.result()

                if result is not None:
                    write_jsonl(combined_file_path, result)
            except Exception as e:
                print(f"Error processing task: {e}")



    rows = []
    with open(combined_file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    final_df = pd.DataFrame(rows, columns=["datasetId", "fullJson", "metadata", "datasetCard"])


    print(f"Processing complete. Combined enriched data saved to {combined_file_path}.")
    print("Final enriched dataset created with shape:", final_df.shape)


    final_df.to_json(final_file_path, orient='records', lines=True, date_format='iso', force_ascii=False)
    print(f"Final enriched dataset saved to {final_file_path}")


if __name__ == "__main__":
    main()
