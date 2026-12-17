# Trustworthy medical question answering using RAG

## Table of Contents

1. [Introduction](#1-Introduction)
2. [Dataset Profile](#2-About-dataset)
3. [System Architecture Diagrams](#3-System-architecture-diagrams)
4. [Setup & Installation Guide](#4-Setup--installation-guide)

# 1. Introduction

The **Medical QnA RAG System** is an AI-powered assistant designed to answer medical questions reliably.  
To protect against hallucinations and incorrect information, the system uses a dual-stage search and verification
process.  
It checks every user query for safety, searches a secure database for verified medical documents, re-ranks the results
for top accuracy, and generates a clear answer complete with valid source links.

### Technologies Used

| Technology         |                                                      Logo                                                      | Purpose                                                                |
|:-------------------|:--------------------------------------------------------------------------------------------------------------:|:-----------------------------------------------------------------------|
| **Python**         |     ![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)     | Core programming language & data preprocessing pipeline                |
| **Streamlit**      | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white) | Front-end web interface & real-time chat streaming UI                  |
| **Qdrant**         |     ![Qdrant](https://img.shields.io/badge/Qdrant-D42028?style=for-the-badge&logo=qdrant&logoColor=white)      | Cloud vector database for high-performance context storage             |
| **Meta Llama 3.1** |   ![Llama](https://img.shields.io/badge/Meta_Llama_3.1-0444BF?style=for-the-badge&logo=meta&logoColor=white)   | Used for semantic routing, pronoun resolution, and citation extraction |
| **Qwen 2.5**       |                   ![Qwen](https://img.shields.io/badge/Qwen_32B-551A8B?style=for-the-badge)                    | Primary generator model used for streaming empathetic answers          |
| **Hugging Face**   |      ![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-FFD21E?style=for-the-badge)      | Runs the cached BAAI local embedding and cross-encoder models          |

---

# 2. About dataset

The original dataset for this project is MedQuAd [repository](https://github.com/abachaa/MedQuAD).

For this project we updated the original dataset.
The repo contains the updated dataset in the file name [all_questions_answers.csv](data/all_questions_answers.csv)

### Split Broad Medical Topics

We broke down the giant, lumped Diabetes_Digestive_Kidney category into 7 clear, separate medical fields:

* Diabetes
* Digestive Diseases
* Kidney Diseases
* Urological Disease
* Liver Disease
* Endocrine Disease
* Blood Disease

### Fixed All Broken Web Links

We repaired all dead, old, and broken URLs so the application can display working website citations.

_**More details of the dataset can be found [here](https://www.kaggle.com/datasets/summersamar/medical-q-and-a-data)**_

# 3. System Architecture Diagrams

### Pipeline 1: Offline Data Preprocessing Flow

![](docs/Data-preprocessing.svg "Data preprocessing pipeline")

### Pipeline 2: Remote Database Ingestion Flow

![](docs/Data-ingestion.svg "Data ingestion")

### Pipeline 3: Query flow

![](docs/Query-flow.svg "Query flow")

# 4. Setup & installation guide

1. Clone git repository

```bash
    git clone https://github.com/Hmlo-Domst/Medical_QnA_RAG_System.git  
    cd Medical_QnA_RAG_System
```

2. Create virtual environment.

```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. Install required packages.

```bash
   pip install -r requirements.txt
```

4. Create .env file

```text
# Vector Database Connection Configuration
QDRANT_HOST="[https://your-unique-cluster-endpoint.cloud.qdrant.io](https://your-unique-cluster-endpoint.cloud.qdrant.io)"
QDRANT_API_KEY="your_secure_high_entropy_qdrant_cloud_api_key"

# Large Language Model API Provider Endpoints
GROQ_API_KEY="your_production_groq_api_token"
```

Refer below websites to create API keys:

- [Groq api](https://console.groq.com/keys)
- [Qdrant guide](https://qdrant.tech/documentation/cloud-quickstart/)

# Code execution steps

Set the model configurations, system prompts, etc in the config.py file

1. Run the preprocessing file

```bash
    python src/preprocessing.py
```

Verify that data/chunked_medical_qna.csv file is created.

2. Ingest the data to Qdrant cloud DB.

```bash
    python src/ingest.py
```

Guide to create cluster and collection in Qdrant: [link](https://qdrant.tech/documentation/cloud-quickstart/)

3. Launch the application

```bash
  streamlit run app.py
```

Open your web browser and navigate to http://localhost:8501 to begin testing interactive medical query sessions.



