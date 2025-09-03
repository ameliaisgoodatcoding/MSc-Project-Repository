Project: Functional Episode Detection in Song Lyrics
This project investigates the automatic detection of functional emotional episodes in song lyrics using Natural Language Processing (NLP) and machine learning techniques. It leverages a human-annotated dataset of song lyrics, building upon the Episode Model framework to classify lyrical content into five functional categories: Enjoyment-Distraction-Relaxation (EDR), Connection-Belonging (CB), Focus-Motivation (FM), Personal Emotional Processing (PEP), and Aesthetic-Interest-Awe (AIA).
The project compares the performance of various models, including:
* Zero-shot classification using pre-trained transformer models like BART and RoBERTa.
* Fine-tuned BERT-base models trained on the annotated lyrics dataset.
* Classical machine learning baselines (TF-IDF + Logistic Regression/LinearSVC).
* Multimodal approaches combining lyrical and audio features.
The research also includes an analysis of annotator agreement and uses dimensionality reduction techniques (PCA/t-SNE) to visualize embedding spaces.

Project Structure
The repository contains the following key components:
* notebooks/: Directory for Jupyter notebooks used in the project.
o retrievaldraft.ipynb: Notebook for interactive lyric collection and dataset preparation.
o plots_and_nlp.ipynb: Notebook for model evaluation, performance analysis, visualization of embedding spaces, and generating confusion matrices.
o extra_(not_super_successful).ipynb: Notebook potentially containing experimental variations or less successful approaches.
o results.ipynb: Notebook for summarizing and presenting overall results and comparisons.
o annotation_code.ipynb: Notebook containing code for processing annotations, calculating IAA metrics, and evaluating zero-shot models.
* all_lyrics/: Directory where lyrics collected during the interactive process are stored.
* ANNOTATOR_PACKETS.zip: A zip archive containing individual lyric files organized by annotator, generated during the data assembly process.
* zero_shot_results.csv: A CSV file containing the zero-shot predictions for the lyrics.
* episode_iaa_clean.csv: Cleaned annotation data used for IAA calculations.
* episode_annotator_counts.csv: Counts of labels assigned by each annotator.
* episode_annotator_confidence.csv: Statistics on annotator confidence scores.
* episode_iaa_metrics.csv: Metrics for inter-annotator agreement (overall).
* episode_iaa_metrics_3plus.csv: IAA metrics specifically for songs with 3 or more raters.
* episode_results.csv: A CSV file containing the gold labels, BERT predictions, and zero-shot predictions.
* figs/: Directory containing generated plots and visualizations.
Setup
Prerequisites
* Python 3.7+
* Jupyter Notebook or Colab environment
* Required Python libraries:
o pandas
o numpy
o re
o matplotlib
o seaborn
o scikit-learn
o transformers
o sentence-transformers
o torch
o librosa (for audio features, if used)
o umap-learn (optional, for dimensionality reduction)
Usage
The project is primarily executed through Jupyter notebooks.
1. Data Preparation:
o Ensure the necessary data files (hot100_charts.tsv, mgphot_genes.tsv, mgphot_gene_values.tsv, annotations.csv) are available in the expected locations.
o If lyrics need to be collected interactively, follow the instructions in retrievaldraft.ipynb.
o The assemble_mgphot_features and build_metadata_from_mgphot_dense_list functions are used to create feature matrices from the MGPHot dataset.
2. Model Evaluation:
o Zero-Shot Classification: The plots_and_nlp.ipynb notebook demonstrates how to load annotations, run zero-shot classifiers (BART, RoBERTa) on lyrics, and evaluate their performance. It also generates confusion matrices and label distribution plots.
o BERT Fine-tuning: The annotation_code.ipynb notebook contains code for fine-tuning a BERT model on the annotated data and evaluating its performance, including calculating IAA metrics.
o Multimodal and Classical Baselines: The multimodal.ipynb notebook shows how to build metadata from MGPHot, extract features (lyrics TF-IDF, audio features, gene features), train classifiers (Logistic Regression, LinearSVC), and evaluate them using cross-validation. It also demonstrates early and late fusion techniques and visualizes embedding spaces using dimensionality reduction.
3. Result Analysis and Visualization:
o The plots_and_nlp.ipynb notebook is used to generate various visualizations, including:
* Annotator agreement heatmaps.
* Justification length distributions.
* Label distribution plots (human consensus vs. model predictions).
* Confusion matrices for different models.
* Embedding space visualizations (PCA/t-SNE) colored by human consensus or model predictions.
o The results.ipynb notebook summarizes and compares the performance metrics (accuracy, macro-F1, kappa) across different models and approaches.
Further Information
* Episode Model: The theoretical framework for functional episodes is described in Eerola et al. (2024).
* MGPHot Dataset: Information about the MGPHot dataset can be found in Oramas et al. (2025).
* Pre-trained Models: The project utilizes models from the Hugging Face Transformers library, such as facebook/bart-large-mnli and roberta-large-mnli, and sentence-transformers.
Contact
For questions or contributions, please refer to the contact information provided in the research paper.

