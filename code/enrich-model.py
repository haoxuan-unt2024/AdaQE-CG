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
FINAL_ANSWER_DIR = BASE_DIR / "finalround/final_answer_model"
RERANKER_FILE = BASE_DIR / "results/model/reranker_top10_results_filtered.json"
CLEANED_CARDS_FILE = BASE_DIR / "gemini-generative_ai_model_cards_cleaned.json"
SUPPLEMENTED_DIR = BASE_DIR / "finalround/final_answer_model_supplemented"
SUMMARY_FILE = Path("supplementation_summary.json")


MAX_CONCURRENT_REQUESTS = 50 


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
        with open(file_path, 'r', encoding='utf-8') as f: return json.load(f)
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
                    missing.append({"category": path[-2] if len(path) > 1 else "root", "field": path[-1], "path": ".".join(path)})
            for k, v in obj.items(): recurse(v, path + [k])
        elif isinstance(obj, list):
            for i, item in enumerate(obj): recurse(item, path + [str(i)])
    if "generated_model_card" in card_data: recurse(card_data["generated_model_card"], [])
    return missing

def extract_all_content(card_data):
    content_dict = {}
    if "generated_model_card" not in card_data: return content_dict
    for category, details in card_data["generated_model_card"].items():
        category_content = {}
        if isinstance(details, dict):
            for field, value in details.items():
                if isinstance(value, dict) and 'content' in value: category_content[field] = value['content']
        if category_content: content_dict[category] = category_content
    return content_dict

def build_prompt_for_json_output(original_model_id, original_card_content, missing_fields_info, related_card_id, related_card_content):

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
    You are a meticulous and expert AI model analyst. Your task is to intelligently determine if missing information in the "Original Model Card" can be supplemented using the "Related Model Card", following a strict, category-dependent reasoning framework.

    **Primary Directive**:
    Your goal is to fill missing information with high-fidelity, directly applicable data. You must avoid speculation on unique identifiers and metrics, but you are encouraged to make reasoned inferences on shared foundational properties.

    **--- Critical Reasoning Framework: Category-Dependent Analysis ---**
    You must apply different logic for different types of information. First, assess if the Original and Related models belong to the same family (e.g., `Model-X-7B` and `Model-X-20B` are in the `Model-X` family).

    **Guideline A: Inferring SHARED Foundational Properties**
    * **Applies to categories like**: `model_architecture`, `model_family`, `developer_information`.
    * **Logic**: If models clearly belong to the same series, you can **reasonably infer** that they share these foundational properties. For instance, it's highly likely they share the same base architecture.
    * **Action**: When making such an inference, set `can_supplement` to "Yes" and **you must state in the `justification`** that this is a reasoned inference based on model family similarity.

    **Guideline B: Verifying UNIQUE Specific Properties**
    * **Applies to categories like**: `model_size`, `parameter_count`, `evaluation_results`, `quantization_details`, or any specific metrics.
    * **Logic**: These properties are unique to each model and **must not be inferred**. Information must be explicitly stated for the original model, or be self-evident from its name.
    * **Action**: Pay extreme attention to the model IDs. A model named `...-20B` cannot have a `model_size` of '7B'. If the related card provides a conflicting number that clearly refers to itself or its own base model, you **must** answer "No". The justification should state the conflict (e.g., "Related card's value of '7B' contradicts the original model's name '...-20B'").

    **Guideline C: Assessing GENERAL Contextual Information**
    * **Applies to categories like**: `intended_use`, `ethical_considerations`, `limitations`.
    * **Logic**: This information can often be transferred if it applies broadly to the entire model series.
    * **Action**: If the description is general and not specific to a particular model size or version, you can supplement it. Briefly mention in the justification that the information is general enough to apply to the entire model family.

    **Execution Instructions**:
    Your entire output MUST be a single, valid JSON object with a key "analysis". For each missing field, create an object with five keys:
    1.  "category" (string)
    2.  "field" (string)
    3.  "can_supplement" (string): "Yes" or "No".
    4.  "justification" (string): **Crucial.** Explain your reasoning and which guideline (A, B, or C) you followed.
    5.  "supplemented_content" (any): If "Yes", provide the content. If "No", provide an empty string "".

    **Original Model ID**: {original_model_id}
    **Original Model Content**:
    ```json
    {json.dumps(original_card_content, indent=2)}
    ```

    **Fields with Missing Information**:
    {missing_fields_str}

    **Related Model Card**:
    - **Related Model ID**: {related_card_id}
    ```json
    {json.dumps(related_card_content, indent=2)}
    ```
    """

async def analyze_with_single_related_card(session_data, related_card_id, related_card_content):

    try:
        prompt = build_prompt_for_json_output(
            session_data["model_id"],
            session_data["original_content"],
            session_data["missing_fields"],
            related_card_id,
            related_card_content
        )
        response = await model.generate_content_async(prompt)
        parsed_response = json.loads(response.text)
        return {
            "related_model_id": related_card_id,
            "analysis_json": parsed_response,
            "success": True
        }
    except json.JSONDecodeError as e:
        print(f"ERROR parsing JSON for {session_data['model_id']} with {related_card_id}: {e}")
        print(f"--- Raw response from model ---\n{getattr(response, 'text', 'No text in response')}\n-----------------------------")
        return {"related_model_id": related_card_id, "success": False}
    except Exception as e:
        print(f"ERROR during analysis for {session_data['model_id']} with {related_card_id}: {e}")
        return {"related_model_id": related_card_id, "success": False}


async def process_model_file(model_file, reranker_data, cleaned_cards_dict, semaphore):

    async with semaphore:
        original_card = load_json_file(model_file)
        if not original_card or "model_id" not in original_card: return None

        model_id = original_card["model_id"]
        missing_fields_info = find_missing_fields_with_category(original_card)
        
        if not missing_fields_info:
            output_path = SUPPLEMENTED_DIR / model_file.name
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(original_card, f, indent=4, ensure_ascii=False)
            return None

        if model_id not in reranker_data: return None

        field_to_path_map = {
            (info['category'], info['field']): info['path']
            for info in missing_fields_info
        }

        session_data = {
            "model_id": model_id,
            "original_content": extract_all_content(original_card),
            "missing_fields": missing_fields_info
        }
        
        related_models = [rel_model for rel_model in reranker_data.get(model_id, []) if rel_model["model_id"] in cleaned_cards_dict]
        if not related_models: return None
        
        print(f"Processing '{model_id}': Found {len(missing_fields_info)} missing fields. Analyzing with {len(related_models)} related models.")

        supplemented_categories_for_this_model = set()
        fields_that_have_been_supplemented = set()

        for rel_model in related_models:
            if len(fields_that_have_been_supplemented) == len(missing_fields_info):
                print(f"  All missing fields for {model_id} have been supplemented. Moving on.")
                break

            related_card_id = rel_model["model_id"]
            remaining_missing_fields = [
                info for info in missing_fields_info if (info['category'], info['field']) not in fields_that_have_been_supplemented
            ]
            
            if not remaining_missing_fields: continue

            current_session_data = {**session_data, "missing_fields": remaining_missing_fields}
            
            analysis_result = await analyze_with_single_related_card(
                current_session_data,
                related_card_id,
                cleaned_cards_dict[related_card_id],
            )
            
            if not analysis_result or not analysis_result.get("success"): continue

            analysis_json = analysis_result.get('analysis_json', {})

            for item in analysis_json.get("analysis", []):
                can_supplement = item.get("can_supplement", "No").lower() == "yes"
                field = item.get("field")
                category = item.get("category")
                
                if can_supplement and field and category:
                    field_key = (category, field)
                    if field_key in fields_that_have_been_supplemented: continue

                    path_to_update = field_to_path_map.get(field_key)
                    new_content = item.get("supplemented_content")

                    if path_to_update and new_content is not None and new_content != "":
                        print(f"  ✅ Supplementing field '{field}' in category '{category}' for model '{model_id}'.")
                        
                        full_path_to_update = f"generated_model_card.{path_to_update}.content"
                        set_nested_value(original_card, full_path_to_update, new_content)
                        
                        fields_that_have_been_supplemented.add(field_key)
                        supplemented_categories_for_this_model.add(category)

        output_path = SUPPLEMENTED_DIR / model_file.name
        print(f"Saving supplemented card for {model_id} to {output_path}\n")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(original_card, f, indent=4, ensure_ascii=False)
        
        return {
            "model_id": model_id,
            "supplemented_categories": list(supplemented_categories_for_this_model)
        }

async def main():
    start_time = time.time()
    print("Starting model card processing...")

    reranker_data = load_json_file(RERANKER_FILE)
    cleaned_cards_list = load_json_file(CLEANED_CARDS_FILE)
    if not reranker_data or not cleaned_cards_list:
        print("Failed to load necessary data files. Exiting."); return

    print(f"Converting {len(cleaned_cards_list)} cleaned cards from list to dictionary...")
    cleaned_cards_dict = {card['model_id']: card for card in cleaned_cards_list if 'model_id' in card}
    print("Conversion complete.")

    SUPPLEMENTED_DIR.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    
    tasks = [
        process_model_file(model_file, reranker_data, cleaned_cards_dict, semaphore) 
        for model_file in FINAL_ANSWER_DIR.glob("*.json")
    ]
    if not tasks: print("No files found to process."); return
        
    print(f"Found {len(tasks)} files. Starting concurrent execution...")
    model_summaries = await asyncio.gather(*tasks)

    supplemented_models = set()
    category_counts = defaultdict(int)
    
    for summary in model_summaries:
        if summary and summary.get("supplemented_categories"):
            supplemented_models.add(summary["model_id"])
            for category in summary["supplemented_categories"]:
                category_counts[category] += 1
                
    final_report = {
        "total_models_with_new_info": len(supplemented_models),
        "supplement_count_by_category": dict(sorted(category_counts.items(), key=lambda item: item[1], reverse=True)),
        "list_of_supplemented_models": sorted(list(supplemented_models)),
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, indent=4)

    end_time = time.time()
    print(f"\n{'='*80}")
    print("Processing complete.")
    print(f"SUMMARY REPORT CREATED: {SUMMARY_FILE}")
    print(f"  - Total models with new info: {final_report['total_models_with_new_info']}")
    print("  - Supplement counts per category:")
    for cat, count in final_report['supplement_count_by_category'].items():
        print(f"    - {cat}: {count}")
    print(f"Total time: {end_time - start_time:.2f} seconds.")
    print(f"{'='*80}")

if __name__ == "__main__":
    asyncio.run(main())
