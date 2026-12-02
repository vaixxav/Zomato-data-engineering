# Zomato — End-to-End Data Engineering & AI Analytics

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Snowflake](https://img.shields.io/badge/Snowflake-29B5E8?logo=snowflake&logoColor=white) ![dbt](https://img.shields.io/badge/dbt-FF694B?logo=dbt&logoColor=white) ![Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE?logo=apacheairflow&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## Overview

An end-to-end data engineering project that transforms food delivery data into analytics-ready datasets and AI-powered business insights. The platform combines cloud data warehousing, SQL transformations, workflow orchestration and generative AI to make structured business metrics and unstructured customer feedback accessible through natural-language interfaces.

## Architecture

```mermaid
flowchart TD
    A[Raw CSV datasets] --> B[Snowflake raw data]
    B --> C[dbt staging models]
    C --> D[Fact and dimension models]
    D --> E[Business data marts]
    C --> F[LLM review enrichment]
    F --> G[Review insights models]
    C --> H[Review embeddings and semantic retrieval]
    H --> I[RAG chatbot]
    E --> J[Text-to-SQL application]
    G --> K[Review analytics]
    L[Apache Airflow] -. Orchestrates batch workflows .-> B
    L -.-> C
    L -.-> F
    L -.-> G
    I --> M[Streamlit interfaces]
    J --> M
```

## Key features

- **Data ingestion:** Load food delivery datasets into Snowflake for centralized storage and analysis.
- **Data transformation:** Use dbt to organize raw data into staging models, fact tables, dimensions and business data marts.
- **Workflow orchestration:** Automate raw-data reloads, core dbt builds, review enrichment and AI model builds through Apache Airflow.
- **Review enrichment:** Classify customer feedback by sentiment, sentiment score, topic and key issue using an LLM.
- **Retrieval-Augmented Generation (RAG):** Embed customer reviews, retrieve relevant feedback using cosine similarity and generate grounded answers with supporting review evidence.
- **Text-to-SQL:** Convert natural-language questions into Snowflake SQL, apply basic query validation and display results and charts in Streamlit.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Data processing, AI integration and application logic |
| Snowflake | Cloud data warehouse and analytical query execution |
| dbt | SQL transformations and dimensional modeling |
| Apache Airflow | Batch pipeline scheduling and orchestration |
| SQL | Data transformation and business analytics |
| OpenAI-compatible APIs / Gemini | SQL generation, review enrichment and embeddings, depending on application configuration |
| Pandas & NumPy | Tabular processing and vector similarity |
| Streamlit | Interactive AI analytics applications |
| Git & GitHub | Version control |

## Data modeling

| Model | Business purpose |
|---|---|
| `FCT_ORDERS` | Order-level transaction analysis |
| `DIM_CUSTOMER` | Customer attributes and segmentation |
| `DIM_RESTAURANT` | Restaurant and cuisine attributes |
| Daily city revenue mart | GMV, order volume, average order value and cancellations |
| `MART_RESTAURANT_PERFORMANCE` | Restaurant revenue, ratings and cancellation metrics |
| `MART_DELIVERY_SLA` | Delivery times and late-delivery rates |
| `REVIEW_ENRICHED` | AI-enriched customer feedback |
| `MART_REVIEW_INSIGHTS` | Aggregated review insights |

## Airflow pipeline

The `zomato_batch` DAG coordinates the batch workflow, including these tasks:

```text
reload_raw → dbt_build_core → enrich_reviews → dbt_build_ai
```

The workflow covers ingestion, core transformations, AI enrichment and downstream review analytics.

## AI-powered applications

### 1. Customer review RAG chatbot

Ask questions about customer experiences without manually reading individual reviews.

Example questions:
- What are customers complaining about most?
- What issues are customers reporting with delivery?
- What do customers say about food quality?

The application retrieves relevant reviews and uses them as context for an LLM. Answers reflect the retrieved sample rather than necessarily representing the entire dataset.

### 2. Natural-language Text-to-SQL

Ask business questions in English and generate SQL queries automatically.

Example questions:
- Top 10 cities by GMV
- Which cuisine has the most orders?
- Average delivery time by city, worst first
- Cancellation rate by payment method

The application displays generated SQL, query results and bar charts for suitable two-column results. The current keyword-based SQL safety check is a prototype safeguard; a dedicated read-only warehouse role and stronger SQL validation are recommended before production deployment.

### 3. LLM-based sentiment analysis

Customer reviews are enriched with structured attributes such as sentiment label, sentiment score, topic and key issue. These attributes support downstream review analytics and help identify recurring customer pain points.

## Repository structure

```text
Zomato-data-engineering/
├── ai/                     # AI applications and review enrichment
│   ├── rag_chat.py
│   └── text_to_sql.py
├── airflow/
│   └── dags/
│       └── zomato_batch.py
├── zomato/                 # dbt project
│   ├── models/
│   │   ├── staging/
│   │   ├── marts/
│   │   └── ai/
│   └── dbt_project.yml
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/vaixxav/Zomato-data-engineering.git
cd Zomato-data-engineering
```

### 2. Set up the Python environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas numpy streamlit "snowflake-connector-python[pandas]" openai python-dotenv dbt-snowflake
```

Install any additional dependencies required by the repository's scripts. Configure Airflow separately using a compatible environment, such as Docker or WSL on Windows.

### 3. Configure credentials

Create a local `.env` file with the relevant settings:

```dotenv
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_WAREHOUSE=your_warehouse
SNOWFLAKE_DATABASE=ZOMATO
SNOWFLAKE_SCHEMA=your_schema
OPENAI_API_KEY=your_api_key
GEMINI_API_KEY=your_api_key
```

Configure the dbt Snowflake profile and provision the required database, schemas, roles and source tables. Supply the source datasets locally; credentials, generated logs and local datasets are excluded from version control.

### 4. Run dbt transformations

```bash
cd zomato
dbt debug
dbt build
cd ..
```

Ensure raw tables are loaded and any required dbt packages are installed before building.

### 5. Launch the applications

```bash
streamlit run ai/text_to_sql.py
```

For the review chatbot:

```bash
streamlit run ai/rag_chat.py
```

Run each application in a separate terminal if needed. API access, model availability and populated Snowflake tables are required.

## Business use cases

- Identify high-performing cities, restaurants and cuisines.
- Analyze order cancellations and delivery performance.
- Monitor customer sentiment and recurring service issues.
- Enable natural-language access to business metrics.
- Reduce repetitive manual data transformation and reporting tasks.

## Future improvements

- Dedicated read-only Snowflake roles and SQL parser-based validation.
- Automated data quality checks and pipeline monitoring.
- Incremental processing and improved embedding cache management.
- RAG retrieval evaluation and LLM response quality monitoring.
- CI/CD for dbt models and Python applications.

## Author

**Vaibhav Yadav** — Computer Science undergraduate interested in Data Engineering, Analytics and AI.

[GitHub](https://github.com/vaixxav)

---

This project is a portfolio implementation for learning and demonstrating data engineering and AI analytics concepts. It is not an official Zomato product.
