# Datasets

Specialty, task, and dataset name are stored as separate fields. A blank specialty stays blank.

## MedMCQA (imported)

- Original project: https://medmcqa.github.io/
- File used: Hugging Face `openlifescienceai/medmcqa`, validation parquet
- Dataset card license: apache-2.0
- Language on the card: English
- Task on the card: multiple-choice question answering. That string is the task category for every imported row. It is not a per-question judgment.
- Split used: validation, 4183 examples on the dataset card
- Specialty field: `subject_name`, copied only when the source value is non-empty
- Ground truth: `cop`, mapped to A–D. The card defines 0=a, 1=b, 2=c, 3=d. The importer accepts 1–4 if that is what a file actually contains.
- Input to the model: question and four options. The explanation field is stored in metadata and is not part of the prompt.
- Official test split: not imported for scoring
- Contamination: these are public exam-style items and may appear in pretraining text. A score is not an uncontaminated estimate.
- Known limit: subjects are exam subjects, not a complete clinical taxonomy. Questions with no subject are not assigned one.

## MedQA (not imported)

- Repository: https://github.com/jind11/MedQA
- Paper: Jin et al., arXiv:2009.13081
- The README retrieved on 2026-12-05 points to a Google Drive archive for the questions and does not state an SPDX license in the portion read here.
- The Drive archive was not downloaded. No MedQA questions were created locally.

## PubMedQA (not imported)

- Project: https://pubmedqa.github.io/ and https://github.com/pubmedqa/pubmedqa
- The GitHub README says the labeled PQA-L split is in the repository `data/` directory.
- The Hugging Face copy returned HTTP 401, so it was not used.
- A license file was not retrieved in this setup, so none is claimed here.
- Task, when used later, would be yes/no/maybe. That label set is what the project states. It would not be treated as a medical specialty.

The initial experiment uses MedMCQA only, because it has an official labeled validation split and a subject field that can be stored without invention.
