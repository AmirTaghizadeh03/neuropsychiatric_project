Neuropsychiatric Gene Expression Analysis

Author: Amir Taghizadeh

🚀 Project Overview

This project explores the molecular landscape of neuropsychiatric disorders using high-dimensional gene expression data. It integrates differential expression analysis, machine learning, and pathway enrichment to uncover disease-relevant genes and patterns. The pipeline is designed to be reproducible, modular, and easy to run end-to-end.

🌐 Data

Due to file size constraints, raw datas are not included in this repository. You can download the dataset from GEO:

    GEO Accession: GSE53987, GPL570

Place the downloaded files in:

    data/raw/

📁 Project Structure

neuropsychiatric_project/
│
├── data/
│   ├── raw/                # Place GEO raw files here (not pushed to repo)
│   └── processed/          # Processed AnnData objects
│
├── results/                # DEG tables, ML results, enrichment outputs
│
├── figures/                # All visualization outputs
│
├── scripts/                # Pipeline scripts (neuropsychiatric_project.py)
└── README.md

     The main analysis pipeline is located in the scripts directory.

⚡ Installation

   Tested with Python 3.10+. Install required packages with:

      pip install pandas numpy scipy scanpy gseapy matplotlib seaborn matplotlib-venn scikit-learn

🏃 How to Run

      From the base project directory:

        python scripts/neuropsychiatric_project.py

      Outputs will be automatically saved in results/, figures/, and data/processed/.

✨ Highlights

    End-to-end reproducible pipeline for neuropsychiatric disorders

    Differential expression analysis and gene annotation

    Machine learning classification using Random Forest and Logistic Regression

    Pathway enrichment and top gene prioritization

    High-quality visualizations: PCA, UMAP, volcano plots, ROC curves, feature importance, and overlap analysis

    Designed for exploration, biomarker discovery, and downstream publication-ready analyses
