import google.generativeai as genai
from google.generativeai import types
import json
import time
import random
import argparse
import logging
import re
import sys
import threading
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(threadName)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def clean_empty_entries(data: Dict) -> Dict:
    """
    Recursively remove empty dictionaries and lists from nested structure.
    Removes entries with empty 'rounds' lists.
    """
    if not isinstance(data, dict):
        return data

    cleaned = {}
    for key, value in data.items():
        if isinstance(value, dict):
            # Recursively clean nested dicts
            cleaned_value = clean_empty_entries(value)

            # Skip if it's an algorithm entry with empty rounds
            if 'rounds' in cleaned_value and not cleaned_value['rounds']:
                continue

            # Only add non-empty dicts
            if cleaned_value:
                cleaned[key] = cleaned_value
        elif isinstance(value, list):
            # Keep non-empty lists
            if value:
                cleaned[key] = value
        else:
            # Keep all other values
            cleaned[key] = value

    return cleaned


def identify_empty_rounds(results_file: str) -> Dict:
    """
    Identify all entries with empty rounds in the results file.
    Returns a dictionary mapping (item_id, category, algorithm) to True if empty.
    """
    logger.info(f"Analyzing {results_file} for empty rounds...")

    with open(results_file, 'r') as f:
        results = json.load(f)

    empty_entries = {}
    stats = {
        'total_items': 0,
        'total_categories': 0,
        'total_algorithms': 0,
        'empty_algorithms': 0
    }

    for item_id, item_data in results.items():
        if item_id == 'card_type':
            continue

        stats['total_items'] += 1

        for category, category_data in item_data.items():
            if category == 'card_type':
                continue

            stats['total_categories'] += 1

            for algorithm, alg_data in category_data.items():
                stats['total_algorithms'] += 1

                rounds = alg_data.get('rounds', [])
                if not rounds or len(rounds) == 0:
                    key = (item_id, category, algorithm)
                    empty_entries[key] = True
                    stats['empty_algorithms'] += 1

    logger.info(f"Found {stats['empty_algorithms']} empty algorithm entries out of {stats['total_algorithms']} total")
    logger.info(f"  Items: {stats['total_items']}, Categories: {stats['total_categories']}")

    return empty_entries


class BlindGeminiEvaluator:
    """
    Evaluates algorithm-generated content using Gemini API with:
    - Multi-key rotation
    - Parallel workers
    - Blind evaluation (randomized algorithm order)
    - Multiple rounds for reliability
    - FIXED: Better handling of empty rounds
    """

    MODEL_CATEGORIES = [
        'Model Details', 'Intended Use', 'Generative Capabilities',
        'Safety Considerations', 'Training Data', 'Performance Metrics',
        'Ethical Considerations', 'Caveats Recommendations'
    ]

    DATA_CATEGORIES = [
        'Dataset Details', 'Dataset Structure', 'Data Collection', 'Data Processing',
        'Intended Uses', 'Bias And Fairness', 'Privacy And Security', 'Content Analysis',
        'Legal And Ethical', 'Maintenance And Updates', 'Distribution And Access',
        'Limitations And Recommendations'
    ]

    EVALUATION_CRITERIA = ['Faithfulness', 'Relevance', 'Accuracy', 'Consistency', 'Usefulness']

    # Mapping from nested field names to category names
    CATEGORY_NAME_MAPPING = {
        'model_details': 'Model Details',
        'intended_use': 'Intended Use',
        'generative_capabilities': 'Generative Capabilities',
        'safety_considerations': 'Safety Considerations',
        'training_data': 'Training Data',
        'performance_metrics': 'Performance Metrics',
        'ethical_considerations': 'Ethical Considerations',
        'caveats_recommendations': 'Caveats Recommendations',
        'caveats_and_recommendations': 'Caveats Recommendations',
        # Dataset mappings
        'dataset_details': 'Dataset Details',
        'dataset_structure': 'Dataset Structure',
        'data_collection': 'Data Collection',
        'data_processing': 'Data Processing',
        'intended_uses': 'Intended Uses',
        'bias_and_fairness': 'Bias And Fairness',
        'privacy_and_security': 'Privacy And Security',
        'content_analysis': 'Content Analysis',
        'legal_and_ethical': 'Legal And Ethical',
        'maintenance_and_updates': 'Maintenance And Updates',
        'distribution_and_access': 'Distribution And Access',
        'limitations_and_recommendations': 'Limitations And Recommendations'
    }

    def __init__(
        self, 
        api_keys: List[str], 
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_output_tokens: int = 8192
    ):
        """Initialize evaluator with multiple API keys and generation config."""
        self.api_keys = api_keys
        self.model_name = model_name
        self.current_key_index = 0
        self.key_lock = threading.Lock()

        # Generation configuration
        self.generation_config = types.GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens
        )

        # Safety settings - disable all blocks to avoid content filtering
        self.safety_settings = {
            types.HarmCategory.HARM_CATEGORY_HARASSMENT: types.HarmBlockThreshold.BLOCK_NONE,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: types.HarmBlockThreshold.BLOCK_NONE,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: types.HarmBlockThreshold.BLOCK_NONE,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: types.HarmBlockThreshold.BLOCK_NONE,
        }

        logger.info(f"Initialized {len(api_keys)} API keys with model {model_name}")
        logger.info(f"Generation config: temp={temperature}, top_p={top_p}, max_tokens={max_output_tokens}")
        logger.info(f"Safety settings: BLOCK_NONE for all categories")

    def _get_next_api_key(self) -> str:
        """Get next API key in rotation (thread-safe)."""
        with self.key_lock:
            key = self.api_keys[self.current_key_index]
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            return key

    def _parse_card_data(self, card_data: Dict) -> Dict[str, str]:
        """
        Parse nested card_data structure and extract content for each category.

        Structure: card_data -> category -> subcategory -> {content, confidence}
        Returns: {Category Name: concatenated content}
        """
        categories = {}

        for field_name, field_data in card_data.items():
            # Map field name to category name
            category_name = self.CATEGORY_NAME_MAPPING.get(field_name)
            if not category_name:
                continue

            # Extract all content from subcategories
            content_parts = []

            if isinstance(field_data, dict):
                for subfield_name, subfield_data in field_data.items():
                    if isinstance(subfield_data, dict) and 'content' in subfield_data:
                        content = subfield_data.get('content', '')

                        # Handle different content types
                        if isinstance(content, str):
                            content_str = content
                        elif isinstance(content, dict):
                            content_str = json.dumps(content, indent=2)
                        elif isinstance(content, list):
                            if content:
                                if isinstance(content[0], dict):
                                    content_str = json.dumps(content, indent=2)
                                else:
                                    content_str = "\n".join(f"- {str(item)}" for item in content)
                            else:
                                content_str = ""
                        else:
                            content_str = str(content)

                        # Skip empty or "not provided" content
                        if content_str and content_str.strip():
                            content_lower = content_str.lower().strip()
                            if content_lower not in ['not provided', 'n/a', 'none', 'null', '']:
                                subfield_display = subfield_name.replace('_', ' ').title()
                                content_parts.append(f"{subfield_display}: {content_str}")

            # Concatenate all content for this category
            if content_parts:
                categories[category_name] = "\n\n".join(content_parts)

        return categories

    def load_jsonl(self, file_path: str) -> Dict:
        """Load data from JSONL file and organize by item_id and algorithm."""
        data = defaultdict(lambda: {"algorithms": defaultdict(dict)})

        logger.info(f"Loading data from {file_path}")

        skipped_empty = 0
        error_count = 0

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    entry = json.loads(line.strip())

                    item_id = entry.get('item_id')
                    if not item_id:
                        if error_count < 5:
                            logger.warning(f"Line {line_num}: No item_id found")
                        error_count += 1
                        continue

                    card_type = entry.get('card_type', 'model')
                    algorithm = entry.get('algorithm')
                    card_data = entry.get('card_data', {})

                    if not algorithm:
                        if error_count < 5:
                            logger.warning(f"Line {line_num}: No algorithm specified")
                        error_count += 1
                        continue

                    # Parse nested card_data structure
                    categories = self._parse_card_data(card_data)

                    if not categories:
                        skipped_empty += 1
                        continue

                    # Store data
                    data[item_id]["card_type"] = card_type
                    data[item_id]["algorithms"][algorithm] = categories

                except Exception as e:
                    if error_count < 5:
                        logger.error(f"Line {line_num}: Error: {e}")
                    error_count += 1
                    continue

        if skipped_empty > 0:
            logger.info(f"Skipped {skipped_empty} entries with no valid content")
        if error_count > 5:
            logger.warning(f"Total errors: {error_count} (showed first 5)")

        logger.info(f"Loaded {len(data)} unique items")

        # Log summary
        algorithms_found = set()
        for item_data in data.values():
            algorithms_found.update(item_data["algorithms"].keys())
        logger.info(f"Found {len(algorithms_found)} algorithms: {sorted(algorithms_found)}")

        return dict(data)

    def _create_blind_evaluation_prompt(
        self,
        algorithms_content: Dict[str, str],
        category: str,
        card_type: str
    ) -> str:
        """Create evaluation prompt with blind algorithm labels."""
        # Truncate content if too long (to avoid hitting token limits)
        max_content_length = 3000
        truncated_content = {}
        for label, content in algorithms_content.items():
            if len(content) > max_content_length:
                truncated_content[label] = content[:max_content_length] + "\n\n[Content truncated...]"
            else:
                truncated_content[label] = content

        system_message = f"""You are an expert evaluator assessing {len(algorithms_content)} different automatically generated {"model" if card_type == "model" else "dataset"} documentation sections.

**Category Being Evaluated:** {category}

**Your Task:** Evaluate each algorithm's content for this specific category based on 5 criteria.

**Evaluation Criteria (Score 1-5 for each):**

1. **Faithfulness (F)**: 
   - 5: Perfectly accurate to source, no unsupported claims
   - 1: Multiple false claims or major omissions

2. **Relevance (R)**:
   - 5: Completely focused on the category, no off-topic content
   - 1: Mostly irrelevant or addresses wrong category

3. **Accuracy (A)**:
   - 5: All statements factually correct
   - 1: Contains significant factual errors

4. **Consistency (C)**:
   - 5: Fully consistent, no contradictions
   - 1: Major logical contradictions

5. **Usefulness (U)**:
   - 5: Highly practical, clear, and helpful
   - 1: Confusing or unhelpful

---

**CONTENT TO EVALUATE:**

"""

        # Add each algorithm's content with blind labels
        for blind_label, content in truncated_content.items():
            system_message += f"\n**{blind_label}**\n{content}\n\n---\n"

        system_message += """

**OUTPUT FORMAT (JSON only):**

{
"Alg-A": {
"Faithfulness": 4,
"Relevance": 5,
"Accuracy": 4,
"Consistency": 5,
"Usefulness": 4
},
"Alg-B": {
"Faithfulness": 3,
"Relevance": 4,
"Accuracy": 3,
"Consistency": 4,
"Usefulness": 3
}
}

Use the exact blind labels. Provide ONLY the JSON output, no additional text.
"""
        return system_message

    def _parse_json_response(self, response_text: str) -> Dict:
        """Parse JSON from Gemini response."""
        json_match = re.search(r'```json\s*({.*?})\s*```', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(1)
        else:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                response_text = json_match.group(0)

        try:
            return json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            logger.debug(f"Response text: {response_text[:500]}")
            raise

    def evaluate_single_comparison(
        self,
        item_id: str,
        algorithms_content: Dict[str, str],
        category: str,
        card_type: str,
        round_num: int,
        max_retries: int = 3,
        retry_delay: int = 5
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """
        Evaluate a single comparison with blind labels.
        Returns (results_dict, blind_mapping) or (None, None) if failed.
        """
        # Create blind mapping with randomized order
        algorithm_names = list(algorithms_content.keys())
        random.shuffle(algorithm_names)

        blind_mapping = {
            f"Alg-{chr(65+i)}": alg_name
            for i, alg_name in enumerate(algorithm_names)
        }

        # Create blind content dict
        blind_content = {
            blind_label: algorithms_content[real_name]
            for blind_label, real_name in blind_mapping.items()
        }

        prompt = self._create_blind_evaluation_prompt(
            blind_content, category, card_type
        )

        for attempt in range(max_retries):
            try:
                # Get API key and create model for this thread
                api_key = self._get_next_api_key()
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(self.model_name)

                logger.info(
                    f"[{item_id[:30]}...] {category} - Round {round_num} "
                    f"(attempt {attempt + 1}/{max_retries})"
                )

                # Generate with safety settings and generation config
                response = model.generate_content(
                    prompt,
                    generation_config=self.generation_config,
                    safety_settings=self.safety_settings
                )

                # Check if response was blocked
                if not response.candidates:
                    logger.warning(f"No candidates returned - content may be blocked")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        return None, None

                candidate = response.candidates[0]

                # Check finish reason
                finish_reason = candidate.finish_reason
                if finish_reason not in [1, 0]:  # 1=STOP, 0=UNSPECIFIED (both OK)
                    logger.warning(
                        f"Finish reason {finish_reason}: "
                        f"{'SAFETY' if finish_reason == 2 else 'MAX_TOKENS' if finish_reason == 3 else 'OTHER'}"
                    )
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        return None, None

                # Get response text
                if not candidate.content or not candidate.content.parts:
                    logger.warning("No content parts in response")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        continue
                    else:
                        return None, None

                response_text = candidate.content.parts[0].text
                blind_results = self._parse_json_response(response_text)

                # Convert blind labels back to real algorithm names
                real_results = {}
                for blind_label, scores in blind_results.items():
                    real_name = blind_mapping.get(blind_label)
                    if real_name:
                        real_results[real_name] = scores

                logger.info(f"✓ [{item_id[:30]}...] {category} - Round {round_num}")
                return real_results, blind_mapping

            except Exception as e:
                logger.warning(
                    f"Attempt {attempt + 1} failed: {e}"
                )
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                else:
                    logger.error(f"All attempts failed for [{item_id[:30]}...] {category} Round {round_num}")
                    return None, None

        return None, None

    def _evaluate_task(
        self,
        task: Dict,
        delay_between_calls: float
    ) -> Optional[Dict]:
        """Evaluate a single task (item-category-round)."""
        try:
            results, blind_mapping = self.evaluate_single_comparison(
                task['item_id'],
                task['algorithms_content'],
                task['category'],
                task['card_type'],
                task['round_num']
            )

            if results is None:
                return None

            # Add delay after successful call
            time.sleep(delay_between_calls)

            return {
                'item_id': task['item_id'],
                'category': task['category'],
                'round_num': task['round_num'],
                'results': results,
                'blind_mapping': blind_mapping
            }

        except Exception as e:
            logger.error(f"Task failed: {e}")
            return None

    def evaluate_all_cards(
        self,
        data: Dict,
        num_rounds: int = 5,
        delay_between_calls: float = 0.5,
        checkpoint_file: str = "evaluation_checkpoint.json",
        num_workers: int = 4,
        empty_only: bool = False,
        empty_entries: Optional[Dict] = None
    ) -> Dict:
        """
        Evaluate all cards across all categories with multiple rounds using parallel workers.

        NEW: If empty_only=True, only evaluate entries identified as having empty rounds.
        """
        start_time = time.time()

        # Load checkpoint if exists
        checkpoint_path = Path(checkpoint_file)
        if checkpoint_path.exists():
            with open(checkpoint_path, 'r') as f:
                results = json.load(f)
            logger.info(f"Loaded checkpoint from {checkpoint_file}")
        else:
            results = {}

        # Get all item IDs and randomize order
        item_ids = list(data.keys())
        random.shuffle(item_ids)
        logger.info(f"Processing {len(item_ids)} items with {num_workers} workers")
        if empty_only:
            logger.info(f"*** EMPTY-ONLY MODE: Only processing entries with empty rounds ***")

        # Build task list
        tasks = []
        for item_id in item_ids:
            item_data = data[item_id]
            card_type = item_data["card_type"]
            algorithms = item_data["algorithms"]

            # Initialize item results
            if item_id not in results:
                results[item_id] = {"card_type": card_type}

            categories = self.MODEL_CATEGORIES if card_type == "model" else self.DATA_CATEGORIES

            for category in categories:
                # Extract content for this category
                algorithms_content = {}
                for alg_name, alg_categories in algorithms.items():
                    if category in alg_categories:
                        algorithms_content[alg_name] = alg_categories[category]

                if len(algorithms_content) < 2:
                    continue

                # Initialize category results if it doesn't exist
                if category not in results[item_id]:
                    results[item_id][category] = {}

                # Check which rounds need to be done for each algorithm
                for round_num in range(1, num_rounds + 1):
                    # For each algorithm, check if we need to process this round
                    need_eval = False
                    for alg_name in algorithms_content.keys():
                        # If empty_only mode, check if this entry is in the empty list
                        if empty_only and empty_entries is not None:
                            key = (item_id, category, alg_name)
                            if key not in empty_entries:
                                continue  # Skip this algorithm, it's not empty

                        # Check if this algorithm exists in results for this category
                        if alg_name not in results[item_id][category]:
                            need_eval = True
                            break
                        else:
                            # Check if this algorithm has enough rounds
                            alg_rounds = results[item_id][category][alg_name].get("rounds", [])
                            if len(alg_rounds) < round_num:
                                need_eval = True
                                break

                    # If any algorithm needs evaluation, add the task
                    if need_eval:
                        # Check if we already added this task
                        task_key = (item_id, category, round_num)
                        if not any(t['item_id'] == item_id and t['category'] == category 
                                 and t['round_num'] == round_num for t in tasks):
                            tasks.append({
                                'item_id': item_id,
                                'category': category,
                                'card_type': card_type,
                                'algorithms_content': algorithms_content,
                                'round_num': round_num
                            })

        logger.info(f"Total tasks to process: {len(tasks)}")

        if not tasks:
            logger.info("No tasks to process - all comparisons already completed")
            return results

        # Process tasks in parallel
        completed = 0
        failed = 0
        checkpoint_lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(self._evaluate_task, task, delay_between_calls): task
                for task in tasks
            }

            # Process completed tasks
            for future in as_completed(future_to_task):
                task = future_to_task[future]

                try:
                    result = future.result()

                    if result:
                        # Store results (thread-safe)
                        with checkpoint_lock:
                            item_id = result['item_id']
                            category = result['category']
                            round_num = result['round_num']

                            for alg_name, scores in result['results'].items():
                                blind_label = [k for k, v in result['blind_mapping'].items() 
                                             if v == alg_name][0]

                                # Initialize algorithm entry if it doesn't exist
                                if alg_name not in results[item_id][category]:
                                    results[item_id][category][alg_name] = {"rounds": []}

                                results[item_id][category][alg_name]["rounds"].append({
                                    "round": round_num,
                                    "scores": scores,
                                    "blind_label": blind_label
                                })

                            completed += 1

                            # Save checkpoint every 10 completions
                            if completed % 10 == 0:
                                with open(checkpoint_path, 'w') as f:
                                    json.dump(results, f, indent=2)

                                elapsed = time.time() - start_time
                                rate = completed / elapsed if elapsed > 0 else 0
                                eta = (len(tasks) - completed) / rate if rate > 0 else 0

                                logger.info(
                                    f"Progress: {completed}/{len(tasks)} completed, "
                                    f"{failed} failed, "
                                    f"Rate: {rate:.2f} tasks/sec, "
                                    f"ETA: {eta/60:.1f} min"
                                )
                    else:
                        failed += 1
                        if failed % 10 == 0:
                            logger.warning(f"Total failed tasks: {failed}")

                except Exception as e:
                    failed += 1
                    logger.error(f"Error processing result: {e}")

        # Compute aggregate statistics
        logger.info("Computing aggregate statistics...")
        for item_id, item_results in results.items():
            for category, alg_results in item_results.items():
                if category == "card_type":
                    continue

                for alg_name, alg_data in alg_results.items():
                    rounds = alg_data.get("rounds", [])
                    if not rounds:
                        continue

                    mean_scores = {}
                    std_scores = {}

                    for criterion in self.EVALUATION_CRITERIA:
                        scores = [r["scores"][criterion] for r in rounds if criterion in r["scores"]]
                        if scores:
                            mean_scores[criterion] = sum(scores) / len(scores)
                            if len(scores) > 1:
                                variance = sum((x - mean_scores[criterion])**2 for x in scores) / len(scores)
                                std_scores[criterion] = variance ** 0.5
                            else:
                                std_scores[criterion] = 0.0

                    alg_data["mean_scores"] = mean_scores
                    alg_data["std_scores"] = std_scores

        # Final checkpoint
        with open(checkpoint_path, 'w') as f:
            json.dump(results, f, indent=2)

        total_time = time.time() - start_time
        logger.info(f"Final checkpoint saved to {checkpoint_file}")
        logger.info(f"Total time: {total_time/60:.1f} minutes")
        logger.info(f"Completed: {completed}, Failed: {failed}")

        return results

    def results_to_dataframe(self, results: Dict) -> pd.DataFrame:
        """Convert results to detailed pandas DataFrame."""
        rows = []

        for item_id, item_results in results.items():
            card_type = item_results.get("card_type", "unknown")

            for category, alg_results in item_results.items():
                if category == "card_type":
                    continue

                for alg_name, alg_data in alg_results.items():
                    for round_data in alg_data.get("rounds", []):
                        row = {
                            'Item_ID': item_id,
                            'Card_Type': card_type,
                            'Category': category,
                            'Algorithm': alg_name,
                            'Round': round_data['round'],
                            'Blind_Label': round_data.get('blind_label', 'N/A')
                        }

                        scores = round_data['scores']
                        for criterion in self.EVALUATION_CRITERIA:
                            row[criterion] = scores.get(criterion, None)
                        rows.append(row)

        return pd.DataFrame(rows)

    def results_to_aggregated_dataframe(self, results: Dict) -> pd.DataFrame:
        """Convert results to aggregated DataFrame with mean and std."""
        rows = []

        for item_id, item_results in results.items():
            card_type = item_results.get("card_type", "unknown")

            for category, alg_results in item_results.items():
                if category == "card_type":
                    continue

                for alg_name, alg_data in alg_results.items():
                    row = {
                        'Item_ID': item_id,
                        'Card_Type': card_type,
                        'Category': category,
                        'Algorithm': alg_name,
                        'Num_Rounds': len(alg_data.get("rounds", []))
                    }

                    mean_scores = alg_data.get("mean_scores", {})
                    std_scores = alg_data.get("std_scores", {})

                    for criterion in self.EVALUATION_CRITERIA:
                        row[f'{criterion}_Mean'] = mean_scores.get(criterion, None)
                        row[f'{criterion}_Std'] = std_scores.get(criterion, None)

                    rows.append(row)

        return pd.DataFrame(rows)


def validate_jsonl(file_path: str):
    """Validate JSONL file and print statistics."""
    stats = {
        "total_lines": 0,
        "valid_lines": 0,
        "items": defaultdict(lambda: {"algorithms": set(), "card_type": None}),
        "errors": []
    }

    print(f"\nValidating {file_path}...")
    print("-" * 70)

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            stats["total_lines"] += 1

            try:
                entry = json.loads(line.strip())

                item_id = entry.get('item_id')
                if not item_id:
                    if len(stats["errors"]) < 5:
                        stats["errors"].append(f"Line {line_num}: Missing item_id")
                    continue

                algorithm = entry.get('algorithm')
                if not algorithm:
                    if len(stats["errors"]) < 5:
                        stats["errors"].append(f"Line {line_num}: Missing algorithm")
                    continue

                card_type = entry.get('card_type', 'model')
                card_data = entry.get('card_data', {})

                if not card_data:
                    if len(stats["errors"]) < 5:
                        stats["errors"].append(f"Line {line_num}: No card_data")
                    continue

                stats["items"][item_id]["algorithms"].add(algorithm)
                stats["items"][item_id]["card_type"] = card_type
                stats["valid_lines"] += 1

            except Exception as e:
                if len(stats["errors"]) < 5:
                    stats["errors"].append(f"Line {line_num}: {str(e)[:50]}")

    # Print report
    print(f"\nTotal lines: {stats['total_lines']}")
    print(f"Valid lines: {stats['valid_lines']}")
    print(f"Unique items: {len(stats['items'])}")

    all_algorithms = set()
    for item_data in stats['items'].values():
        all_algorithms.update(item_data['algorithms'])
    print(f"Unique algorithms: {sorted(all_algorithms)}")

    card_types = defaultdict(int)
    for item_data in stats['items'].values():
        card_types[item_data['card_type']] += 1
    print(f"Card types: {dict(card_types)}")

    if stats['errors']:
        print(f"\n⚠️  Found {len(stats['errors'])} errors (showing first 5):")
        for error in stats['errors'][:5]:
            print(f"  {error}")
    else:
        print("\n✓ No errors found!")

    return len(stats['errors']) == 0


def save_all_results(results: Dict, evaluator: BlindGeminiEvaluator, output_dir: Path, 
                     base_name: str = "evaluation_results"):
    """
    Save all results atomically with consistent naming and timestamp.

    Args:
        results: Evaluation results dictionary
        evaluator: Evaluator instance
        output_dir: Output directory path
        base_name: Base name for all output files
    """
    output_dir.mkdir(exist_ok=True, parents=True)

    # Generate timestamp for this save session
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Clean results before saving
    results = clean_empty_entries(results)

    # Prepare all data first (before any file writes)
    logger.info("Preparing data for export...")
    df_detailed = evaluator.results_to_dataframe(results)
    df_aggregated = evaluator.results_to_aggregated_dataframe(results)

    # Define all file paths with consistent naming
    files_to_save = {
        'detailed_csv': output_dir / f"{base_name}_detailed_{timestamp}.csv",
        'aggregated_csv': output_dir / f"{base_name}_aggregated_{timestamp}.csv",
        'json': output_dir / f"{base_name}_full_{timestamp}.json",
        'latest_detailed': output_dir / f"{base_name}_detailed_latest.csv",
        'latest_aggregated': output_dir / f"{base_name}_aggregated_latest.csv",
        'latest_json': output_dir / f"{base_name}_full_latest.json"
    }

    logger.info(f"Saving all results to {output_dir}/ with timestamp {timestamp}...")

    # Save all files together
    try:
        # Save timestamped versions
        df_detailed.to_csv(files_to_save['detailed_csv'], index=False)
        df_aggregated.to_csv(files_to_save['aggregated_csv'], index=False)
        with open(files_to_save['json'], 'w') as f:
            json.dump(results, f, indent=2)

        # Save "latest" versions (overwrite previous)
        df_detailed.to_csv(files_to_save['latest_detailed'], index=False)
        df_aggregated.to_csv(files_to_save['latest_aggregated'], index=False)
        with open(files_to_save['latest_json'], 'w') as f:
            json.dump(results, f, indent=2)

        # Create a manifest file
        manifest = {
            'timestamp': timestamp,
            'saved_at': datetime.now().isoformat(),
            'files': {
                'detailed_csv': str(files_to_save['detailed_csv'].name),
                'aggregated_csv': str(files_to_save['aggregated_csv'].name),
                'full_json': str(files_to_save['json'].name)
            },
            'statistics': {
                'total_items': len(results),
                'detailed_rows': len(df_detailed),
                'aggregated_rows': len(df_aggregated)
            }
        }

        manifest_file = output_dir / f"{base_name}_manifest_{timestamp}.json"
        with open(manifest_file, 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info("✓ All files saved successfully:")
        logger.info(f"  - {files_to_save['detailed_csv'].name} ({len(df_detailed)} rows)")
        logger.info(f"  - {files_to_save['aggregated_csv'].name} ({len(df_aggregated)} rows)")
        logger.info(f"  - {files_to_save['json'].name}")
        logger.info(f"  - Latest versions updated")
        logger.info(f"  - Manifest saved: {manifest_file.name}")

        return files_to_save, manifest

    except Exception as e:
        logger.error(f"Error saving results: {e}")
        raise


def main():
    """Main execution with CLI interface."""
    parser = argparse.ArgumentParser(
        description='Blind evaluation with parallel workers - FIXED VERSION v2'
    )
    parser.add_argument('--input', '-i', required=True, help='Input JSONL file')
    parser.add_argument('--output', '-o', default='results', help='Output directory')
    parser.add_argument('--basename', '-b', default='evaluation_results', 
                       help='Base name for output files')
    parser.add_argument('--rounds', '-r', type=int, default=5, help='Number of rounds')
    parser.add_argument('--keys', '-k', nargs='+', help='Gemini API keys')
    parser.add_argument('--delay', '-d', type=float, default=0.6, help='Delay between calls')
    parser.add_argument('--workers', '-w', type=int, default=4, help='Number of parallel workers')
    parser.add_argument('--temperature', '-t', type=float, default=0.2, help='Temperature')
    parser.add_argument('--top-p', type=float, default=0.95, help='Top-p sampling')
    parser.add_argument('--max-tokens', type=int, default=8192, help='Max output tokens')
    parser.add_argument('--validate', action='store_true', help='Only validate')
    parser.add_argument('--clean-checkpoint', action='store_true', 
                       help='Clean existing checkpoint of empty entries')
    parser.add_argument('--empty-only', action='store_true',
                       help='Only evaluate entries with empty rounds (checks full_latest.json)')
    parser.add_argument('--analyze-empty', action='store_true',
                       help='Analyze full_latest.json for empty entries and exit')
    parser.add_argument('--results-file', type=str, default=None,
                       help='Full path to results file for --analyze-empty or --empty-only (default: output/basename_full_latest.json)')

    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)

    # Set checkpoint file and results file in output directory
    output_dir = Path(args.output)
    checkpoint_file = output_dir / f"{args.basename}_checkpoint.json"

    # Determine results file path
    if args.results_file:
        results_file = Path(args.results_file)
    else:
        results_file = output_dir / f"{args.basename}_full_latest.json"

    # Analyze empty entries
    if args.analyze_empty:
        if not results_file.exists():
            print(f"❌ Error: Results file not found: {results_file}")
            print(f"   Looking for: {results_file.absolute()}")
            sys.exit(1)

        empty_entries = identify_empty_rounds(str(results_file))
        print(f"\n{'='*70}")
        print(f"Found {len(empty_entries)} entries with empty rounds")
        print(f"{'='*70}")

        # Group by item
        by_item = defaultdict(list)
        for (item_id, category, algorithm), _ in empty_entries.items():
            by_item[item_id].append((category, algorithm))

        print(f"\nAffected items: {len(by_item)}")
        for item_id, entries in list(by_item.items())[:10]:
            print(f"  {item_id}: {len(entries)} empty entries")
        if len(by_item) > 10:
            print(f"  ... and {len(by_item) - 10} more items")

        # Group by algorithm
        by_algorithm = defaultdict(int)
        for (item_id, category, algorithm), _ in empty_entries.items():
            by_algorithm[algorithm] += 1

        print(f"\nBy algorithm:")
        for alg, count in sorted(by_algorithm.items(), key=lambda x: -x[1]):
            print(f"  {alg}: {count} empty entries")

        sys.exit(0)

    # Clean checkpoint if requested
    if args.clean_checkpoint:
        if checkpoint_file.exists():
            print(f"\nCleaning checkpoint: {checkpoint_file}")
            with open(checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
            cleaned_data = clean_empty_entries(checkpoint_data)
            with open(checkpoint_file, 'w') as f:
                json.dump(cleaned_data, f, indent=2)
            print("✓ Checkpoint cleaned successfully!")
        else:
            print(f"⚠️  Checkpoint file not found: {checkpoint_file}")
        sys.exit(0)

    if args.validate:
        validate_jsonl(args.input)
        sys.exit(0)

    if not args.keys:
        print("❌ Error: Please provide API keys using --keys")
        sys.exit(1)

    print("=" * 70)
    print("BLIND GEMINI EVALUATOR - FIXED VERSION v2")
    if args.empty_only:
        print("*** RUNNING IN EMPTY-ONLY MODE ***")
    print("=" * 70)

    validate_jsonl(args.input)

    if args.empty_only:
        if not results_file.exists():
            print(f"❌ Error: Results file required for empty-only mode: {results_file}")
            print(f"   Looking for: {results_file.absolute()}")
            sys.exit(1)
        print(f"\n⚠️  EMPTY-ONLY MODE: Will only process entries with empty rounds")
        print(f"Using results file: {results_file}")

    response = input("\nStart evaluation? (y/n): ")
    if response.lower() != 'y':
        sys.exit(0)

    # Create output directory
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"\nInitializing with {len(args.keys)} API keys and {args.workers} workers...")
    evaluator = BlindGeminiEvaluator(
        api_keys=args.keys,
        temperature=args.temperature,
        top_p=args.top_p,
        max_output_tokens=args.max_tokens
    )

    data = evaluator.load_jsonl(args.input)

    if not data:
        print("❌ Error: No valid data loaded!")
        sys.exit(1)

    # If empty_only mode, identify empty entries
    empty_entries = None
    if args.empty_only:
        empty_entries = identify_empty_rounds(str(results_file))
        if not empty_entries:
            print("\n✓ No empty entries found! All evaluations complete.")
            sys.exit(0)

    print("\n" + "=" * 70)
    print(f"RUNNING EVALUATION ({args.rounds} rounds, {args.workers} workers)")
    if args.empty_only:
        print(f"*** EMPTY-ONLY MODE: {len(empty_entries)} entries to process ***")
    print(f"Checkpoint: {checkpoint_file}")
    print(f"Output directory: {output_dir}/")
    print("=" * 70)

    try:
        results = evaluator.evaluate_all_cards(
            data,
            num_rounds=args.rounds,
            delay_between_calls=args.delay,
            checkpoint_file=str(checkpoint_file),
            num_workers=args.workers,
            empty_only=args.empty_only,
            empty_entries=empty_entries
        )

        print("\n" + "=" * 70)
        print("EVALUATION COMPLETE!")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted. Progress saved to checkpoint.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Save all results atomically with consistent naming
    print(f"\nSaving all results to {output_dir}/...")

    try:
        files_saved, manifest = save_all_results(
            results, 
            evaluator, 
            output_dir, 
            base_name=args.basename
        )

        # Print summary statistics
        df_aggregated_temp = evaluator.results_to_aggregated_dataframe(results)

        if len(df_aggregated_temp) > 0:
            print("\n" + "=" * 70)
            print("ALGORITHM RANKINGS")
            print("=" * 70)

            criteria = ['Faithfulness_Mean', 'Relevance_Mean', 'Accuracy_Mean', 
                        'Consistency_Mean', 'Usefulness_Mean']
            df_aggregated_temp['Overall_Mean'] = df_aggregated_temp[criteria].mean(axis=1)

            rankings = df_aggregated_temp.groupby('Algorithm')['Overall_Mean'].mean().sort_values(ascending=False)

            for rank, (alg, score) in enumerate(rankings.items(), 1):
                symbol = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}."
                print(f"{symbol} {alg}: {score:.2f}")

        print("\n" + "=" * 70)
        print(f"DONE! All results saved to {output_dir}/")
        print(f"Session timestamp: {manifest['timestamp']}")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ Error saving results: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()




"""



python metaaicards/allresults/blind_evaluation_dataset/mainexp/gemini-flash.py \
  --empty-only \
  --input metaaicards/allresults/blind_evaluation_dataset/mainexp/all_cards_consolidated.jsonl \
  --output metaaicards/allresults/blind_evaluation_dataset/mainexp/results/ \
  --basename my_evaluation \
  --rounds 5 \
  --keys \
  --workers 100
"""
