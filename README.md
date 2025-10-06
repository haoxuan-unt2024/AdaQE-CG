# Automatic Model and Data Card Generation

This repository contains the code and data for our paper on automated generation of model and data cards for GenAI artifacts.

## Repository Structure

### Data Download
Download models and datasets from Hugging Face:
- `code/download-data.py` - Download datasets
- `code/download-model.py` - Download models

### Card Generation
Convert models and datasets into structured cards:
- `code/generate-datacards.py` - Generate initial data cards
- `code/generate-modelcards.py` - Generate initial model cards

### Intra-Paper Extraction via Context-Aware Query Expansion (IPE-QE)
Extract information from papers using iterative query expansion:
- `code/query-expand-data.py` - Query expansion for data cards
- `code/query-expand-model.py` - Query expansion for model cards

### Inter-Card Completion using MetaGAI Pool (ICC-MP)
Enrich cards by leveraging information across multiple sources:
- `code/enrich-data.py` - Enrich data cards
- `code/enrich-model.py` - Enrich model cards

### Evaluation
- `code/llm-as-judge.py` - LLM-based evaluation of generated cards
- `data/all_cards_consolidated.jsonl` - Consolidated evaluation data

**Note:** Detailed prompts and implementation details are available in the respective code files.


## Citation
If you use this code or data, please cite our paper:
