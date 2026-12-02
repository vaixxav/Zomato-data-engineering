import os
import re
import json
import pandas as pd
import streamlit as st
import snowflake.connector
from openai import OpenAI, RateLimitError, InternalServerError
from dotenv import load_dotenv

load_dotenv()

# ---------------- CONFIGURATION ----------------

MODEL = "gemini-flash-lite-latest"  # same model as rag_chat.py

FORBIDDEN_WORDS = ['drop', 'delete', 'truncate', 'alter', 'update', 'insert', 'create',
                   'replace', 'grant', 'revoke', 'merge', 'call', 'put', 'copy']

EXAMPLE_QUESTIONS = [
    "Top 10 cities by GMV",
    "Which cuisine has the most orders?",
    "Average delivery time by city, worst first",
    "Cancel rate by payment method"
]

# ---------------- GEMINI CONNECTION ----------------

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=60.0
)

SCHEMA = """
Tables available (Snowflake). Use bare table names, no database or schema prefix.

FCT_ORDERS(order_id, order_timestamp, order_date, customer_id, restaurant_id, city, cuisine,
           payment_method, order_status, is_delivered, items_count, sales_qty, subtotal,
           discount, delivery_fee, gst, sales_amount, customer_rating, delivery_time_min)
DIM_RESTAURANTS(restaurant_id, restaurant_name, city, cuisine, rating, rating_count, cost_for_two)
DIM_CUSTOMERS(customer_id, customer_name, age, age_segment, gender, marital_status,
              occupation, income_band, education, family_size)
MART_DAILY_CITY_REVENUE(order_date, city, orders, delivered_orders, cancel_rate, gmv, aov)
MART_RESTAURANT_PERFORMANCE(restaurant_id, restaurant_name, city, cuisine,
                            orders, revenue, avg_customer_rating, avg_delivery_min)
MART_DELIVERY_SLA(city, order_hour, delivered_orders, p50, p90)
MART_REVIEW_INSIGHTS(city, topic, sentiment_label, reviews, avg_sentiment_score,
                     avg_star_rating, flagged_issues)

Notes:
- gmv / revenue means delivered sales only (is_delivered = TRUE).
- order_status = 'Cancelled' marks a cancelled order.
- p50 / p90 are delivery-time percentiles in minutes.
- Prefer the MART_ tables when they fit the question.
"""

SYSTEM_PROMPT = f"""
You are a Snowflake SQL expert. Write ONE SELECT query that answers the question.

Rules:
- SELECT queries only, never modify data.
- Use bare table names (FCT_ORDERS, not ZOMATO.MARTS.FCT_ORDERS).
- Add a LIMIT of 100 or less, unless the question asks for a single total.
- Reply as JSON in this exact format: {{"sql": "your query here"}}

{SCHEMA}
"""


# ---------------- SNOWFLAKE CONNECTION ----------------

@st.cache_resource
def get_connection():
    return snowflake.connector.connect(
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        user=os.getenv("SNOWFLAKE_USER"),
        password=os.getenv("SNOWFLAKE_PASSWORD"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database=os.getenv("SNOWFLAKE_DATABASE"),
        schema="MARTS",
        role="DBT_ROLE"
    )


# ---------------- SQL GENERATION ----------------

def parse_sql(answer):
    # Gemini sometimes wraps JSON in ```json fences even in JSON mode
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    return json.loads(text)["sql"]


def generate_sql(question):
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
    )
    answer = response.choices[0].message.content or ""
    sql = parse_sql(answer)

    sql = re.sub(r"\bZOMATO\.MARTS\.|\bZOMATO\.", "", sql, flags=re.IGNORECASE)
    return sql.strip().rstrip(";").strip()


# ---------------- SAFETY CHECK ----------------

def is_safe(sql):
    lowered = sql.lower().strip()

    if not lowered.startswith(("select", "with")):
        return False

    # Only one statement allowed
    if ";" in lowered:
        return False

    # Whole-word match, so columns like created_at or last_update are not blocked
    for word in FORBIDDEN_WORDS:
        if re.search(rf"\b{word}\b", lowered):
            return False

    return True


def run_query(sql):
    conn = get_connection()
    with conn.cursor() as cursor:
        return cursor.execute(sql).fetch_pandas_all()


# ---------------- STREAMLIT INTERFACE ----------------

st.title("Chat with your Zomato Data")
st.caption(f"Ask in English, {MODEL} writes the SQL, Snowflake runs it")

with st.sidebar:
    st.header("Example Questions")
    for q in EXAMPLE_QUESTIONS:
        st.markdown(f"- {q}")

question = st.text_input("Enter your question here",
                         placeholder="e.g. Top 10 restaurants by revenue in Bangalore")


if question:
    try:
        with st.spinner("Writing SQL..."):
            sql = generate_sql(question)
    except RateLimitError as e:
        st.error("Gemini API quota exceeded. Please wait and try again.")
        st.caption(str(e)[:500])
        st.stop()
    except InternalServerError:
        st.error("Gemini servers are temporarily unavailable. Please try again later.")
        st.stop()
    except (json.JSONDecodeError, KeyError):
        st.error("The model did not return valid SQL. Try rephrasing your question.")
        st.stop()

    st.code(sql, language="sql")

    if not is_safe(sql):
        st.error("The generated SQL is not safe to run. Please modify your question.")

    else:
        try:
            df = run_query(sql)
            st.success(f"{len(df)} rows returned")
            st.dataframe(df, hide_index=True)

            if len(df.columns) == 2 and pd.api.types.is_numeric_dtype(df.iloc[:, 1]):
                st.bar_chart(df, x=df.columns[0], y=df.columns[1])

        except Exception as e:
            st.error(f"Error running query: {e}")
