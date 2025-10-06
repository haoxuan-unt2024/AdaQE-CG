import os
import json
import logging
import time
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from dataclasses import dataclass

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import google.generativeai as genai


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    GEMINI_API_KEY = "" # Replace with your actual key


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
transformers.logging.set_verbosity_error()
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - PID:%(process)d - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('final_fixed_datacards_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class ProcessingConfig:
    """Enhanced configuration with early stopping parameters"""
    max_expansion_rounds: int = 10
    early_stop_threshold: int = 2  # Stop after N consecutive rounds with no improvement
    reranker_model_name: str = "Qwen/Qwen3-Reranker-4B"
    reranker_max_length: int = 8192
    gemini_model_name: str = "models/gemini-2.5-flash-lite" # UPDATED MODEL
    gemini_temperature: float = 0.2
    gemini_top_p: float = 0.9
    concurrent_workers: int = 2
    checkpoint_interval: int = 1
    timeout: int = 400

class DataCardCategories:
    
    CATEGORIES = {
        "dataset_details": ["dataset_name", "version", "creators_curators", "funding", "license", "related_resources", "dataset_type", "text_language"],
        "dataset_structure": ["instances", "fields", "missing_info", "relationships", "splits", "size_statistics"],
        "data_collection": ["collection_process", "data_sources", "collection_timeframe", "ethical_review", "consent_process", "data_validation"],
        "data_processing": ["preprocessing_steps", "cleaning_procedures", "labeling_process", "quality_control", "filtering_criteria", "deduplication"],
        "intended_uses": ["primary_tasks", "suitable_applications", "unsuitable_applications", "research_applications", "commercial_applications", "prohibited_uses"],
        "bias_and_fairness": ["demographic_representation", "geographic_coverage", "temporal_coverage", "known_biases", "bias_mitigation", "fairness_considerations"],
        "privacy_and_security": ["personally_identifiable_info", "sensitive_information", "privacy_protection_measures", "data_security", "anonymization_pseudonymization", "retention_deletion"],
        "content_analysis": ["content_types", "harmful_content", "content_moderation", "toxicity_analysis", "misinformation_risks", "cultural_sensitivity"],
        "legal_and_ethical": ["copyright_considerations", "terms_of_use", "ethical_guidelines", "compliance_requirements", "subject_rights", "institutional_review"],
        "maintenance_and_updates": ["maintenance_plan", "update_frequency", "versioning", "error_reporting", "community_contribution", "deprecation_plan"],
        "distribution_and_access": ["access_mechanism", "distribution_format", "download_instructions", "api_access", "access_restrictions", "citation_requirements"],
        "limitations_and_recommendations": ["known_limitation", "recommended_uses", "usage_guidelines", "performance_considerations", "environmental_impact", "future_work"]
    }

    @classmethod
    def get_all_categories(cls) -> List[str]:
        return list(cls.CATEGORIES.keys())

def safe_json_dumps(obj, **kwargs):
    def convert(o):
        if hasattr(o, 'item'):
            return o.item()
        if isinstance(o, (str, int, float, bool, type(None))):
            return o
        if isinstance(o, (list, tuple, set)):
            return [convert(item) for item in o]
        if isinstance(o, dict):
            return {convert(k): convert(v) for k, v in o.items()}
        return str(o)
    return json.dumps(obj, default=convert, **kwargs)

def process_single_dataset_worker(args: Tuple[Dict, ProcessingConfig, int]) -> List[Dict]:
    """Worker process with Gemini pre-filtering, cumulative comparison, and dataset-specific prompts"""
    dataset_data, config, gpu_id = args
    dataset_id = dataset_data.get('dataset_id', 'unknown')
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    logger.info(f"Worker starting: Dataset '{dataset_id}', assigned to device '{device}'")

    try:
        start_time = time.time()

        # Initialize APIs and models
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel(config.gemini_model_name)
        gemini_generation_config = genai.types.GenerationConfig(
            temperature=config.gemini_temperature,
            top_p=config.gemini_top_p,
            max_output_tokens=8192
        )
        gemini_safety_settings = {
            "HARASSMENT": "BLOCK_NONE", "HATE": "BLOCK_NONE",
            "SEXUAL": "BLOCK_NONE", "DANGEROUS": "BLOCK_NONE"
        }

        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
            torch.cuda.empty_cache()

        reranker_tokenizer = AutoTokenizer.from_pretrained(config.reranker_model_name, trust_remote_code=True)
        reranker_model = AutoModelForCausalLM.from_pretrained(
            config.reranker_model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "sdpa"
        ).eval()

        token_false_id = reranker_tokenizer.convert_tokens_to_ids("no")
        token_true_id = reranker_tokenizer.convert_tokens_to_ids("yes")

        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        prefix_tokens = reranker_tokenizer.encode(prefix, add_special_tokens=False)
        suffix_tokens = reranker_tokenizer.encode(suffix, add_special_tokens=False)

        def generate_text_gemini(prompt: str, retries: int = 3) -> str:
            for attempt in range(retries):
                try:
                    response = gemini_model.generate_content(
                        prompt,
                        generation_config=gemini_generation_config,
                        safety_settings=gemini_safety_settings
                    )
                    return response.text.strip()
                except Exception as e:
                    logger.warning(f"Gemini API call failed (Attempt {attempt + 1}/{retries}): {e}")
                    if attempt < retries - 1:
                        time.sleep(2 ** attempt)
            return ""

        def judge_chunk_relevance_gemini(query: str, chunk_content: str) -> bool:
            """
            Uses Gemini to make a fast, preliminary judgment on chunk relevance.
            If Gemini judges the chunk as irrelevant, it's skipped.
            """
            prompt = f"""You are an information retrieval expert. Your task is to determine if the given document chunk is relevant to the search query.

Search Query: "{query}"

Document Chunk: "{chunk_content[:4000]}"

Based on the content of the chunk, is it LIKELY to contain specific information that helps answer the query?
Respond with only the single word "yes" or "no".
"""
            response = generate_text_gemini(prompt)
            if response and "yes" in response.lower():
                return True
            #logger.info(f"Gemini judged chunk as IRRELEVANT for query: '{query[:50]}...', skipping.")
            return False

        def format_reranker_instruction(instruction, query, doc):
            if instruction is None:
                instruction = 'Given a web search query, retrieve relevant passages that answer the query'
            return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"

        def process_reranker_inputs(pairs: List[str]):
            max_len = config.reranker_max_length
            inputs = reranker_tokenizer(
                pairs, padding=False, truncation='longest_first',
                return_attention_mask=False, max_length=max_len - len(prefix_tokens) - len(suffix_tokens)
            )
            for i, ele in enumerate(inputs['input_ids']):
                inputs['input_ids'][i] = prefix_tokens + ele + suffix_tokens

            inputs = reranker_tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=max_len)
            for key in inputs:
                inputs[key] = inputs[key].to(reranker_model.device)
            return inputs

        @torch.no_grad()
        def get_reranker_score(query: str, text: str) -> float:
            instruction = 'Given a search query, retrieve relevant passages that answer the query'
            pair = [format_reranker_instruction(instruction, query, text)]
            inputs = process_reranker_inputs(pair)

            batch_scores = reranker_model(**inputs).logits[:, -1, :]
            true_vector = batch_scores[:, token_true_id]
            false_vector = batch_scores[:, token_false_id]

            stacked_scores = torch.stack([false_vector, true_vector], dim=1)
            log_softmax_scores = torch.nn.functional.log_softmax(stacked_scores, dim=1)
            score = log_softmax_scores[:, 1].exp().tolist()[0]
            return score

        def retrieve_chunks(query: str, all_dataset_chunks: List[Dict]) -> List[Dict]:
            """
            Includes a pre-filtering step using Gemini to judge relevance
            before scoring with the reranker.
            """
            if not all_dataset_chunks or not query:
                return []

            # Step 1: Use Gemini for an initial relevance check to filter out irrelevant chunks.
            relevant_chunks_after_gemini_filter = []
            for chunk in all_dataset_chunks:
                if judge_chunk_relevance_gemini(query, chunk['content']):
                    relevant_chunks_after_gemini_filter.append(chunk)

            if not relevant_chunks_after_gemini_filter:
                logger.warning(f"Gemini found no relevant chunks for query: '{query[:50]}...'")
                return []

            # Step 2: Use the specialized reranker ONLY on the pre-filtered, relevant chunks for fine-grained scoring.
            scored_chunks = []
            for chunk in relevant_chunks_after_gemini_filter:
                score = get_reranker_score(query, chunk['content'])
                scored_chunks.append((score, chunk))

            scored_chunks.sort(key=lambda x: x[0], reverse=True)
            top_chunks = [chunk for score, chunk in scored_chunks[:10]]
            return top_chunks

        def generate_answer_for_query(query: str, context: str, specific_dataset_id: str) -> str:
            """Generate answer with dataset-specific focus"""
            if not context:
                return f"No relevant context was found for dataset '{specific_dataset_id}' regarding this query."

            prompt = f"""You are an expert information analyst focusing specifically on the dataset "{specific_dataset_id}". Based STRICTLY on the provided context about this dataset, answer the following query with precision and completeness.

TARGET DATASET: {specific_dataset_id}
Query: "{query}"

Context about {specific_dataset_id}: "{context[:12000]}"

Instructions:
1. Provide a direct, comprehensive answer using ONLY the information about {specific_dataset_id} from the context.
2. Focus specifically on {specific_dataset_id}, not other datasets mentioned in the context.
3. If specific information about {specific_dataset_id} is missing, state "Information about {specific_dataset_id} not found in the provided text".
4. Be factual and avoid speculation.
5. Structure your response clearly with bullet points if multiple pieces of information are present.

Answer about {specific_dataset_id}:"""

            answer = generate_text_gemini(prompt)
            return answer if answer else f"Failed to generate answer about {specific_dataset_id} due to API error."

        def judge_cumulative_improvement(original_query: str, previous_cumulative_answer: str,
                                          current_cumulative_answer: str, specific_dataset_id: str) -> Tuple[bool, str, int]:
            """Judge improvement with cumulative comparison and dataset-specific focus"""
            prompt = f"""You are an expert evaluator assessing information retrieval quality for the specific dataset "{specific_dataset_id}". Compare two cumulative answers to determine if the current cumulative answer provides meaningful improvement over the previous cumulative answer.

TARGET DATASET: {specific_dataset_id}
ORIGINAL QUERY: "{original_query}"

PREVIOUS CUMULATIVE ANSWER about {specific_dataset_id}: "{previous_cumulative_answer[:10000]}"

CURRENT CUMULATIVE ANSWER about {specific_dataset_id}: "{current_cumulative_answer[:10000]}"

EVALUATION CRITERIA (focus only on information about {specific_dataset_id}):
1. Information Completeness: Does the current answer provide more complete information about {specific_dataset_id}?
2. Information Quality: Is the current information about {specific_dataset_id} more accurate or detailed?
3. New Information: Does the current answer contain new relevant information about {specific_dataset_id}?
4. Overall Utility: Is the current answer more useful for understanding {specific_dataset_id}?

SCORING:
- SIGNIFICANT_IMPROVEMENT (3): Current answer about {specific_dataset_id} is substantially better with new key information.
- MINOR_IMPROVEMENT (2): Current answer about {specific_dataset_id} is slightly better with some new details.
- NO_IMPROVEMENT (1): Current answer about {specific_dataset_id} is equivalent or marginally different.
- DEGRADATION (0): Current answer about {specific_dataset_id} is worse than previous.

Please respond with ONLY the score number (0, 1, 2, or 3) followed by a brief explanation focusing on {specific_dataset_id} on the next line.

Score:"""

            response = generate_text_gemini(prompt)

            try:
                lines = response.strip().split('\n')
                score_line = lines[0].strip()
                explanation = lines[1] if len(lines) > 1 else f"No explanation provided for {specific_dataset_id}"

                if "3" in score_line or "SIGNIFICANT_IMPROVEMENT" in score_line:
                    return True, f"Significant Improvement for {specific_dataset_id}", 3
                elif "2" in score_line or "MINOR_IMPROVEMENT" in score_line:
                    return True, f"Minor Improvement for {specific_dataset_id}", 2
                elif "1" in score_line or "NO_IMPROVEMENT" in score_line:
                    return False, f"No Improvement for {specific_dataset_id}", 1
                else:
                    return False, f"Degradation for {specific_dataset_id}", 0
            except:
                response_upper = response.upper()
                if "SIGNIFICANT" in response_upper:
                    return True, f"Significant Improvement for {specific_dataset_id}", 3
                elif "MINOR" in response_upper:
                    return True, f"Minor Improvement for {specific_dataset_id}", 2
                elif "NO" in response_upper and "IMPROVEMENT" in response_upper:
                    return False, f"No Improvement for {specific_dataset_id}", 1
                else:
                    return False, f"Unknown Assessment for {specific_dataset_id}", 1

        def generate_expansion_query(original_query: str, cumulative_answer: str,
                                     previous_queries: List[str], specific_dataset_id: str) -> Optional[str]:
            """Generate expansion query with dataset-specific focus"""
            previous_queries_text = "\n- ".join(previous_queries) if previous_queries else "None"

            prompt = f"""You are an expert information retrieval specialist focusing specifically on the dataset "{specific_dataset_id}". Generate the next most effective search query to find missing information about this specific dataset.

TARGET DATASET: {specific_dataset_id}
ORIGINAL GOAL: "{original_query}"
CURRENT CUMULATIVE ANSWER about {specific_dataset_id}: "{cumulative_answer[:10000]}"
PREVIOUS QUERIES:
- {previous_queries_text}

ANALYSIS TASK:
1. Identify what key information about {specific_dataset_id} is still missing from the original goal.
2. Ensure the new query targets different information about {specific_dataset_id} than previous queries.
3. Generate a focused, specific query addressing the biggest information gap about {specific_dataset_id}.

RESPONSE:
If significant information about {specific_dataset_id} is still missing: Provide a concise query (10-50 words) focused on {specific_dataset_id}.
If all information about {specific_dataset_id} appears covered: Respond with exactly "COMPLETE".

New Query about {specific_dataset_id}:"""

            new_query = generate_text_gemini(prompt)

            if new_query and "COMPLETE" not in new_query.upper() and len(new_query.strip()) > 10:
                clean_query = new_query.strip().replace(f"New Query about {specific_dataset_id}:", "").strip()
                if clean_query and len(clean_query) > 10:
                    return clean_query

            return None

        # Core processing logic
        raw_chunks = dataset_data.get('chunks', [])
        dataset_chunks = []
        for i, chunk_data in enumerate(raw_chunks):
            processed_chunk = chunk_data.copy()
            processed_chunk['chunk_id'] = f"{dataset_id}_{chunk_data.get('chunk_index', i)}"
            dataset_chunks.append(processed_chunk)

        if not dataset_chunks:
            logger.warning(f"Dataset '{dataset_id}' has no content chunks.")
            return []

        results = []
        initial_answers = dataset_data.get('initial_answers', {})
        categories_to_process = DataCardCategories.get_all_categories()

        for category in categories_to_process:
            subcategories = DataCardCategories.CATEGORIES[category]

            # FIXED: Incorporate initial answer into the first query
            initial_answer_for_category = initial_answers.get(category, "")
            if initial_answer_for_category and isinstance(initial_answer_for_category, str):
                initial_query = (
                    f"An initial answer for dataset '{dataset_id}' regarding '{category}' is: '{initial_answer_for_category}'. "
                    f"Based on the provided documents, please verify, correct, and expand this answer with more detailed, specific information, particularly about: "
                    + ", ".join([f"'{sub.replace('_', ' ')}'" for sub in subcategories]) + "."
                )
            else:
                initial_query = f"What detailed information is available about dataset '{dataset_id}' regarding " + ", ".join([f"'{sub.replace('_', ' ')}'" for sub in subcategories]) + "?"

            current_query = initial_query
            retrieved_chunks_map = {}
            retrieval_rounds = []
            previous_queries = []
            cumulative_answer = ""
            consecutive_no_improvement = 0
            early_stopped = False

            for round_num in range(config.max_expansion_rounds):
                logger.info(f"Dataset '{dataset_id}', Category '{category}', Round {round_num + 1}")

                new_chunks = retrieve_chunks(current_query, dataset_chunks)

                for chunk in new_chunks:
                    retrieved_chunks_map[chunk['chunk_id']] = chunk

                cumulative_context = ' '.join(c['content'] for c in retrieved_chunks_map.values())
                updated_cumulative_answer = generate_answer_for_query(initial_query, cumulative_context, dataset_id)

                improvement_status = "Initial Round"
                improvement_score = 3
                has_improvement = True

                if round_num > 0:
                    has_improvement, improvement_status, improvement_score = judge_cumulative_improvement(
                        initial_query, cumulative_answer, updated_cumulative_answer, dataset_id
                    )

                    if not has_improvement:
                        consecutive_no_improvement += 1
                    else:
                        consecutive_no_improvement = 0

                if consecutive_no_improvement >= config.early_stop_threshold:
                    logger.info(f"Early stopping triggered for {dataset_id}: {consecutive_no_improvement} consecutive rounds with no improvement")
                    early_stopped = True
                    break

                retrieval_rounds.append({
                    'round': round_num + 1,
                    'query': current_query,
                    'retrieved_chunks': new_chunks,
                    'cumulative_answer': updated_cumulative_answer,
                    'improvement_status': improvement_status,
                    'improvement_score': improvement_score,
                })

                cumulative_answer = updated_cumulative_answer

                if round_num == config.max_expansion_rounds - 1:
                    logger.info(f"Maximum rounds reached for {dataset_id}")
                    break

                previous_queries.append(current_query)
                new_query = generate_expansion_query(initial_query, cumulative_answer, previous_queries, dataset_id)

                if not new_query:
                    logger.info(f"Query expansion indicated completion for {dataset_id}")
                    break

                current_query = new_query

            final_answer = cumulative_answer if cumulative_answer else f"No information found about dataset '{dataset_id}'"

            results.append({
                'dataset_id': dataset_id,
                'category': category,
                'initial_query': initial_query,
                'final_answer': final_answer,
                'total_rounds': len(retrieval_rounds),
                'early_stopped': early_stopped,
                'total_unique_chunks': len(retrieved_chunks_map),
                'retrieval_rounds': retrieval_rounds
            })

        logger.info(f"Dataset '{dataset_id}' completed in {time.time() - start_time:.2f} seconds.")
        if torch.cuda.is_available():
            del reranker_model
            torch.cuda.empty_cache()
        return results

    except Exception as e:
        logger.error(f"Fatal error processing dataset '{dataset_id}': {e}", exc_info=True)
        return []

class ComprehensiveDataCardProcessor:
    def __init__(self, input_file: str, initial_answers_dir: str, output_file: str, config: ProcessingConfig):
        self.input_file = input_file
        self.initial_answers_dir = initial_answers_dir
        self.output_file = output_file
        self.config = config
        self.checkpoint_file = f"{output_file}.checkpoint"

    def _load_data(self) -> List[Dict]:
        initial_answers = {}
        if os.path.exists(self.initial_answers_dir):
            for fname in os.listdir(self.initial_answers_dir):
                if fname.endswith('.json'):
                    try:
                        with open(os.path.join(self.initial_answers_dir, fname), 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            dataset_id = data.get('datasetId')
                            if dataset_id:
                                initial_answers[dataset_id] = data.get('generated_data_card', {})
                    except Exception as e:
                        logger.warning(f"Could not load initial answer file {fname}: {e}")

        with open(self.input_file, 'r', encoding='utf-8') as f:
            chunks = [json.loads(line) for line in f if line.strip()]

        combined_data = {}
        for chunk in chunks:
            dataset_id = chunk.get('dataset_id')
            if dataset_id:
                if dataset_id not in combined_data:
                    combined_data[dataset_id] = {
                        'dataset_id': dataset_id,
                        'chunks': [],
                        'initial_answers': initial_answers.get(dataset_id, {})
                    }
                combined_data[dataset_id]['chunks'].append(chunk)

        return list(combined_data.values())

    def process_datasets(self):
        all_datasets = self._load_data()

        processed_ids = set()
        all_results = []
        if os.path.exists(self.checkpoint_file):
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        res = json.loads(line)
                        all_results.append(res)
                        processed_ids.add(res['dataset_id'])
                    except json.JSONDecodeError:
                        logger.warning(f"Could not parse checkpoint line")

        unprocessed_datasets = [d for d in all_datasets if d.get('dataset_id') not in processed_ids]
        if not unprocessed_datasets:
            logger.info("All datasets processed.")
            return

        logger.info(f"Processing {len(unprocessed_datasets)} datasets.")

        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        tasks = [(dataset, self.config, i % num_gpus) for i, dataset in enumerate(unprocessed_datasets)]

        with ProcessPoolExecutor(max_workers=self.config.concurrent_workers) as executor:
            futures = {executor.submit(process_single_dataset_worker, task): task[0]['dataset_id'] for task in tasks}

            for i, future in enumerate(as_completed(futures)):
                dataset_id = futures[future]
                try:
                    results = future.result(timeout=self.config.timeout)
                    if results:
                        all_results.extend(results)
                except Exception as e:
                    logger.error(f"Dataset '{dataset_id}' failed: {e}")

                if (i + 1) % self.config.checkpoint_interval == 0:
                    with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                        for res in all_results:
                            f.write(safe_json_dumps(res) + '\n')

        with open(self.output_file, 'w', encoding='utf-8') as f:
            for res in all_results:
                f.write(safe_json_dumps(res) + '\n')
        logger.info(f"Results saved to {self.output_file}")

def main():
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        logger.error("Please configure your Gemini API Key.")
        return

    # Adjust file paths as needed for your environment
    input_file = "metaaicards/dataset_paper_chunks.jsonl"
    initial_answers_dir = "metaaicards/datacards_gemini_fulltext_HF"
    output_file = "metaaicards/final_fixed_dataset_results.jsonl"

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if num_gpus == 0:
        logger.warning("No GPUs found. Running on CPU.")
        config = ProcessingConfig(concurrent_workers=1)
    else:
        config = ProcessingConfig(
            concurrent_workers=12,
            early_stop_threshold=2,
            max_expansion_rounds=10
        )

    processor = ComprehensiveDataCardProcessor(
        input_file=input_file,
        initial_answers_dir=initial_answers_dir,
        output_file=output_file,
        config=config
    )
    processor.process_datasets()

if __name__ == "__main__":
    main()
