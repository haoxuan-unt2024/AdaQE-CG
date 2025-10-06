import google.generativeai as genai
import json
import os
import time
import asyncio
from pathlib import Path
from collections import defaultdict


API_KEY = "" 

if API_KEY == "YOUR_API_KEY":
    print("ERROR")
    exit()



BASE_DIR = Path("metaaicards/cardpool")
FINAL_ANSWER_DIR = BASE_DIR / "finalround/final_answer_dataset"
RERANKER_FILE = BASE_DIR / "results/dataset/reranker_top10_results_filtered.json"
CLEANED_CARDS_FILE = BASE_DIR / "gemini-generated_data_cards.json"
SUPPLEMENTED_DIR = BASE_DIR / "finalround/final_answer_data_supplemented"
SUMMARY_FILE = Path("data_supplementation_summary.json")


MAX_CONCURRENT_REQUESTS = 40 


generation_config = {
  "temperature": 0.1,
  "top_p": 1,
  "top_k": 1,
  "max_output_tokens": 8192,
  "response_mime_type": "application/json",
}

safety_settings = [
  {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
  {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
  {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
  {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]


try:
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash-lite",
        generation_config=generation_config,
        safety_settings=safety_settings
    )
except Exception as e:
    print(f"Error initializing Gemini model: {e}")
    exit()



def set_nested_value(d, path, value):

    keys = path.split('.')
    for key in keys[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    d[keys[-1]] = value

def load_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f: 
            return json.load(f)
    except Exception as e:
        print(f"ERROR loading {file_path}: {e}")
        return None

def find_missing_fields_with_category(card_data):

    missing = []
    def recurse(obj, path):
        if isinstance(obj, dict):
            if "content" in obj:
                content_value = obj["content"]
                if isinstance(content_value, str) and content_value.strip().lower() == "not provided":
                    missing.append({
                        "category": path[-2] if len(path) > 1 else "root", 
                        "field": path[-1], 
                        "path": ".".join(path)
                    })
            for k, v in obj.items(): 
                recurse(v, path + [k])
        elif isinstance(obj, list):
            for i, item in enumerate(obj): 
                recurse(item, path + [str(i)])
    

    if "generated_data_card" in card_data: 
        recurse(card_data["generated_data_card"], [])
    return missing

def extract_all_content(card_data):

    content_dict = {}
    if "generated_data_card" not in card_data: 
        return content_dict
        
    for category, details in card_data["generated_data_card"].items():
        category_content = {}
        if isinstance(details, dict):
            for field, value in details.items():
                if isinstance(value, dict) and 'content' in value: 
                    category_content[field] = value['content']
        if category_content: 
            content_dict[category] = category_content
    return content_dict

def build_prompt_for_json_output(original_dataset_id, original_card_content, missing_fields_info, related_card_id, related_card_content):

    grouped_fields = defaultdict(list)
    for info in missing_fields_info:
        grouped_fields[info['category']].append(f"{info['field']} (path: {info['path']})")

    missing_fields_str = ""
    for category, fields in grouped_fields.items():
        missing_fields_str += f"\n- In Category: `{category}`"
        for field in fields:
            missing_fields_str += f"\n  - `{field}`"
    
    return f"""
    **Task**:
    You are an expert data analyst specializing in dataset documentation and metadata analysis. Your task is to intelligently determine if missing information in the "Original Data Card" can be supplemented using the "Related Data Card", following a strict, category-dependent reasoning framework for datasets.

    **Primary Directive**:
    Your goal is to fill missing information with high-fidelity, directly applicable data about datasets. You must avoid speculation on unique dataset metrics and identifiers, but you are encouraged to make reasoned inferences on shared domain properties and methodological approaches.

    **--- Critical Reasoning Framework: Dataset Category-Dependent Analysis ---**
    You must apply different logic for different types of dataset information. First, assess if the Original and Related datasets belong to the same domain, collection methodology, or dataset series.

    **Guideline A: Inferring SHARED Domain/Methodological Properties**
    * **Applies to categories like**: `data_collection`, `data_processing`, `intended_uses`, `bias_and_fairness`, `legal_and_ethical`.
    * **Logic**: If datasets clearly belong to the same domain or were collected using similar methodologies, you can **reasonably infer** that they share these foundational properties.
    * **Action**: When making such an inference, set `can_supplement` to "Yes" and **you must state in the `justification`** that this is a reasoned inference based on domain/methodology similarity.

    **Guideline B: Verifying UNIQUE Dataset-Specific Properties**
    * **Applies to categories like**: `dataset_details` (size, format), `dataset_structure`, `content_analysis` (specific statistics), `distribution_and_access` (specific URLs/licenses).
    * **Logic**: These properties are unique to each dataset and **must not be inferred**. Information must be explicitly applicable to the original dataset.
    * **Action**: Pay attention to dataset identifiers. If the related card provides information that clearly refers to itself or contains conflicting specifics, you **must** answer "No".

    **Guideline C: Assessing GENERAL Contextual Information**
    * **Applies to categories like**: `privacy_and_security`, `limitations_and_recommendations`, `maintenance_and_updates`.
    * **Logic**: This information can often be transferred if it applies broadly to the entire dataset family or domain.
    * **Action**: If the description is general and not specific to a particular dataset version or instance, you can supplement it.

    **Execution Instructions**:
    Your entire output MUST be a single, valid JSON object with a key "analysis". For each missing field, create an object with five keys:
    1. "category" (string)
    2. "field" (string)  
    3. "can_supplement" (string): "Yes" or "No".
    4. "justification" (string): **Crucial.** Explain your reasoning and which guideline (A, B, or C) you followed.
    5. "supplemented_content" (any): If "Yes", provide the content. If "No", provide an empty string "".

    **Original Dataset ID**: {original_dataset_id}
    **Original Data Card Content**:
    ```
    {json.dumps(original_card_content, indent=2)}
    ```

    **Fields with Missing Information**:
    {missing_fields_str}

    **Related Data Card**:
    - **Related Dataset ID**: {related_card_id}
    ```
    {json.dumps(related_card_content, indent=2)}
    ```
    """

async def analyze_with_single_related_card(session_data, related_card_id, related_card_content):

    try:
        prompt = build_prompt_for_json_output(
            session_data["dataset_id"],
            session_data["original_content"],
            session_data["missing_fields"],
            related_card_id,
            related_card_content
        )
        response = await model.generate_content_async(prompt)
        parsed_response = json.loads(response.text)
        return {
            "related_dataset_id": related_card_id,
            "analysis_json": parsed_response,
            "success": True
        }
    except json.JSONDecodeError as e:
        print(f"ERROR parsing JSON for {session_data['dataset_id']} with {related_card_id}: {e}")
        print(f"--- Raw response from model ---\n{getattr(response, 'text', 'No text in response')}\n-----------------------------")
        return {"related_dataset_id": related_card_id, "success": False}
    except Exception as e:
        print(f"ERROR during analysis for {session_data['dataset_id']} with {related_card_id}: {e}")
        return {"related_dataset_id": related_card_id, "success": False}

async def process_data_file(data_file, reranker_data, cleaned_cards_dict, semaphore):

    async with semaphore:
        original_card = load_json_file(data_file)
        if not original_card: 
            return None
        

        dataset_id = None
        for id_field in ["dataset_id", "datasetId", "data_id"]:
            if id_field in original_card:
                dataset_id = original_card[id_field]
                break
                
        if not dataset_id:
            print(f"Warning: No dataset ID found in {data_file}")
            return None

        missing_fields_info = find_missing_fields_with_category(original_card)
        

        if not missing_fields_info:
            print(f"Skipping '{dataset_id}': No missing fields found.")
            return None

        if dataset_id not in reranker_data: 
            print(f"Skipping '{dataset_id}': No related datasets found in reranker data.")
            return None

        field_to_path_map = {
            (info['category'], info['field']): info['path']
            for info in missing_fields_info
        }

        session_data = {
            "dataset_id": dataset_id,
            "original_content": extract_all_content(original_card),
            "missing_fields": missing_fields_info
        }
        
        related_datasets = [rel_data for rel_data in reranker_data.get(dataset_id, []) 
                           if rel_data["dataset_id"] in cleaned_cards_dict]
        if not related_datasets: 
            print(f"Skipping '{dataset_id}': No valid related datasets found.")
            return None
        
        print(f"Processing '{dataset_id}': Found {len(missing_fields_info)} missing fields. Analyzing with {len(related_datasets)} related datasets.")

        supplemented_categories_for_this_dataset = set()
        fields_that_have_been_supplemented = set()

        for rel_dataset in related_datasets:
            if len(fields_that_have_been_supplemented) == len(missing_fields_info):
                print(f"  All missing fields for {dataset_id} have been supplemented. Moving on.")
                break

            related_card_id = rel_dataset["dataset_id"]
            remaining_missing_fields = [
                info for info in missing_fields_info 
                if (info['category'], info['field']) not in fields_that_have_been_supplemented
            ]
            
            if not remaining_missing_fields: 
                continue

            current_session_data = {**session_data, "missing_fields": remaining_missing_fields}
            
            analysis_result = await analyze_with_single_related_card(
                current_session_data,
                related_card_id,
                cleaned_cards_dict[related_card_id],
            )
            
            if not analysis_result or not analysis_result.get("success"): 
                continue

            analysis_json = analysis_result.get('analysis_json', {})

            for item in analysis_json.get("analysis", []):
                can_supplement = item.get("can_supplement", "No").lower() == "yes"
                field = item.get("field")
                category = item.get("category")
                
                if can_supplement and field and category:
                    field_key = (category, field)
                    if field_key in fields_that_have_been_supplemented: 
                        continue

                    path_to_update = field_to_path_map.get(field_key)
                    new_content = item.get("supplemented_content")

                    if path_to_update and new_content is not None and new_content != "":
                        print(f"  ✅ Supplementing field '{field}' in category '{category}' for dataset '{dataset_id}'.")
                        
                        full_path_to_update = f"generated_data_card.{path_to_update}.content"
                        set_nested_value(original_card, full_path_to_update, new_content)
                        
                        fields_that_have_been_supplemented.add(field_key)
                        supplemented_categories_for_this_dataset.add(category)


        if fields_that_have_been_supplemented:
            output_path = SUPPLEMENTED_DIR / data_file.name
            print(f"Saving supplemented data card for {dataset_id} to {output_path} (supplemented {len(fields_that_have_been_supplemented)} fields)\n")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(original_card, f, indent=4, ensure_ascii=False)
            
            return {
                "dataset_id": dataset_id,
                "supplemented_categories": list(supplemented_categories_for_this_dataset)
            }
        else:
            print(f"Skipping save for '{dataset_id}': No fields were successfully supplemented.\n")
            return None

async def main():
    start_time = time.time()
    print("Starting data card processing...")

    reranker_data = load_json_file(RERANKER_FILE)
    cleaned_cards_list = load_json_file(CLEANED_CARDS_FILE)
    if not reranker_data or not cleaned_cards_list:
        print("Failed to load necessary data files. Exiting.")
        return

    print(f"Converting {len(cleaned_cards_list)} cleaned data cards from list to dictionary...")

    cleaned_cards_dict = {}
    for card in cleaned_cards_list:
        dataset_id = None
        for id_field in ["dataset_id", "datasetId", "data_id"]:
            if id_field in card:
                dataset_id = card[id_field]
                break
        if dataset_id:
            cleaned_cards_dict[dataset_id] = card
    print("Conversion complete.")

    SUPPLEMENTED_DIR.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    
    tasks = [
        process_data_file(data_file, reranker_data, cleaned_cards_dict, semaphore) 
        for data_file in FINAL_ANSWER_DIR.glob("*.json")
    ]
    if not tasks: 
        print("No files found to process.")
        return
        
    print(f"Found {len(tasks)} files. Starting concurrent execution...")
    dataset_summaries = await asyncio.gather(*tasks)

    supplemented_datasets = set()
    category_counts = defaultdict(int)
    
    for summary in dataset_summaries:
        if summary and summary.get("supplemented_categories"):
            supplemented_datasets.add(summary["dataset_id"])
            for category in summary["supplemented_categories"]:
                category_counts[category] += 1
                
    final_report = {
        "total_datasets_with_new_info": len(supplemented_datasets),
        "supplement_count_by_category": dict(sorted(category_counts.items(), key=lambda item: item[1], reverse=True)),
        "list_of_supplemented_datasets": sorted(list(supplemented_datasets)),
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, indent=4)

    end_time = time.time()
    print(f"\n{'='*80}")
    print("Data card processing complete.")
    print(f"SUMMARY REPORT CREATED: {SUMMARY_FILE}")
    print(f"  - Total datasets with new info: {final_report['total_datasets_with_new_info']}")
    print("  - Supplement counts per category:")
    for cat, count in final_report['supplement_count_by_category'].items():
        print(f"    - {cat}: {count}")
    print(f"Total time: {end_time - start_time:.2f} seconds.")
    print(f"{'='*80}")

if __name__ == "__main__":
    asyncio.run(main())
