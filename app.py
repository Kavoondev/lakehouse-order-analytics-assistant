import json
import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient

warnings.filterwarnings("ignore", category=DeprecationWarning)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
APP_TITLE = "Lakehouse Order Analytics Assistant"
MODEL = os.getenv("DATABRICKS_MODEL", "databricks-gpt-oss-20b")
MAX_TOKENS = int(os.getenv("DATABRICKS_MAX_TOKENS", "700"))
DATA_DIR = Path(__file__).parent / "data"

SYSTEM_PROMPT = """
You are a Lakehouse Order Analytics Assistant for a retail data engineering team.
You help users answer questions about a small order analytics database.

Database schema:
- orders(order_number, customer_id, order_date, region, status, total_amount)
- customers(customer_id, customer_name, segment, region)
- order_lines(order_number, sku, quantity, unit_price)
- products(sku, product_name, category, unit_price)
- shipments(shipment_id, order_number, shipment_date, carrier, delivery_status, expected_delivery_date, actual_delivery_date)
- remedials(remedial_id, order_number, created_date, reason, status, priority)

Rules:
- Use tools whenever the user asks for factual data, numbers, order statuses, shipments, schemas, summaries, or remedial information.
- Do not invent values that are not returned by tools.
- Do not ask the user to write SQL.
- Give concise, business-friendly answers.
- If data is missing, say that it was not found in the available dataset.
""".strip()

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_data() -> dict[str, pd.DataFrame | dict[str, Any]]:
    data: dict[str, pd.DataFrame | dict[str, Any]] = {
        "orders": pd.read_csv(DATA_DIR / "orders.csv"),
        "customers": pd.read_csv(DATA_DIR / "customers.csv"),
        "order_lines": pd.read_csv(DATA_DIR / "order_lines.csv"),
        "products": pd.read_csv(DATA_DIR / "products.csv"),
        "shipments": pd.read_csv(DATA_DIR / "shipments.csv"),
        "remedials": pd.read_csv(DATA_DIR / "remedials.csv"),
    }
    with open(DATA_DIR / "table_schema.json", "r", encoding="utf-8") as f:
        data["table_schema"] = json.load(f)
    return data


def clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.fillna("").to_json(orient="records"))


# -----------------------------------------------------------------------------
# Tool implementation: these functions are called only after the LLM requests
# a tool call. There are no custom if/else checks against the user's question.
# -----------------------------------------------------------------------------
def get_table_schema(table_name: str) -> str:
    """Return table schema and description."""
    schema = load_data()["table_schema"]
    assert isinstance(schema, dict)
    table = schema.get(table_name.lower())
    if not table:
        return json.dumps({"error": f"Table '{table_name}' was not found.", "available_tables": list(schema.keys())})
    return json.dumps({"table_name": table_name.lower(), **table})


def get_order_status(order_number: str) -> str:
    """Return order header, customer, shipment, remedial, and line information for an order."""
    data = load_data()
    orders = data["orders"]
    customers = data["customers"]
    shipments = data["shipments"]
    remedials = data["remedials"]
    order_lines = data["order_lines"]
    products = data["products"]
    assert isinstance(orders, pd.DataFrame)
    assert isinstance(customers, pd.DataFrame)
    assert isinstance(shipments, pd.DataFrame)
    assert isinstance(remedials, pd.DataFrame)
    assert isinstance(order_lines, pd.DataFrame)
    assert isinstance(products, pd.DataFrame)

    order = orders[orders["order_number"].str.upper() == order_number.upper()]
    if order.empty:
        return json.dumps({"error": f"Order '{order_number}' was not found."})

    order_row = order.iloc[0].to_dict()
    customer = customers[customers["customer_id"] == order_row["customer_id"]]
    order_shipments = shipments[shipments["order_number"].str.upper() == order_number.upper()]
    order_remedials = remedials[remedials["order_number"].str.upper() == order_number.upper()]
    lines = order_lines[order_lines["order_number"].str.upper() == order_number.upper()].merge(products, on="sku", how="left")

    return json.dumps({
        "order": order_row,
        "customer": customer.iloc[0].to_dict() if not customer.empty else None,
        "shipments": clean_records(order_shipments),
        "remedials": clean_records(order_remedials),
        "order_lines": clean_records(lines),
    })


def get_shipments_by_order(order_number: str) -> str:
    """Return shipments for one order."""
    shipments = load_data()["shipments"]
    assert isinstance(shipments, pd.DataFrame)
    result = shipments[shipments["order_number"].str.upper() == order_number.upper()]
    if result.empty:
        return json.dumps({"order_number": order_number, "shipments": [], "message": "No shipments found."})
    return json.dumps({"order_number": order_number, "shipments": clean_records(result)})


def get_delayed_shipments(region: str | None = None) -> str:
    """Return delayed or exception shipments, optionally filtered by order region."""
    data = load_data()
    orders = data["orders"]
    shipments = data["shipments"]
    assert isinstance(orders, pd.DataFrame)
    assert isinstance(shipments, pd.DataFrame)

    merged = shipments.merge(orders[["order_number", "region", "status", "total_amount"]], on="order_number", how="left")
    delayed = merged[merged["delivery_status"].str.lower().isin(["delayed", "exception"])]
    if region:
        delayed = delayed[delayed["region"].str.lower() == region.lower()]
    return json.dumps({
        "region_filter": region,
        "delayed_shipment_count": int(len(delayed)),
        "shipments": clean_records(delayed),
    })


def get_remedial_summary(date_from: str | None = None, date_to: str | None = None, status: str | None = None) -> str:
    """Return remedial case summary, optionally filtered by date range and status."""
    remedials = load_data()["remedials"]
    assert isinstance(remedials, pd.DataFrame)
    df = remedials.copy()
    df["created_date"] = pd.to_datetime(df["created_date"])

    if date_from:
        df = df[df["created_date"] >= pd.to_datetime(date_from)]
    if date_to:
        df = df[df["created_date"] <= pd.to_datetime(date_to)]
    if status:
        df = df[df["status"].str.lower() == status.lower()]

    by_status = df.groupby("status").size().to_dict() if not df.empty else {}
    by_priority = df.groupby("priority").size().to_dict() if not df.empty else {}
    return json.dumps({
        "date_from": date_from,
        "date_to": date_to,
        "status_filter": status,
        "total_cases": int(len(df)),
        "by_status": by_status,
        "by_priority": by_priority,
        "cases": clean_records(df.assign(created_date=df["created_date"].dt.strftime("%Y-%m-%d"))),
    })


def get_sales_summary(region: str | None = None, date_from: str | None = None, date_to: str | None = None) -> str:
    """Return sales summary from the orders table, optionally filtered by region and date range."""
    orders = load_data()["orders"]
    assert isinstance(orders, pd.DataFrame)
    df = orders.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])

    if region:
        df = df[df["region"].str.lower() == region.lower()]
    if date_from:
        df = df[df["order_date"] >= pd.to_datetime(date_from)]
    if date_to:
        df = df[df["order_date"] <= pd.to_datetime(date_to)]

    by_region = df.groupby("region")["total_amount"].sum().round(2).to_dict() if not df.empty else {}
    by_status = df.groupby("status").size().to_dict() if not df.empty else {}
    return json.dumps({
        "region_filter": region,
        "date_from": date_from,
        "date_to": date_to,
        "order_count": int(len(df)),
        "total_amount": round(float(df["total_amount"].sum()), 2),
        "sales_by_region": by_region,
        "orders_by_status": by_status,
    })


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_table_schema",
            "description": "Get the schema, description, and columns for a known table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_name": {"type": "string", "description": "Table name such as orders, shipments, remedials, products, order_lines, customers."}
                },
                "required": ["table_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get factual order status and related customer, shipment, remedial, and line-item details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_number": {"type": "string", "description": "Order number, for example ORD-1001."}
                },
                "required": ["order_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shipments_by_order",
            "description": "Get all shipment records for a specific order number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_number": {"type": "string", "description": "Order number, for example ORD-1001."}
                },
                "required": ["order_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_delayed_shipments",
            "description": "Find delayed or exception shipments, optionally filtered by region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "Optional region filter: North, South, East, or West."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_remedial_summary",
            "description": "Summarize remedial cases by date range, status, and priority.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_from": {"type": "string", "description": "Optional start date in YYYY-MM-DD format."},
                    "date_to": {"type": "string", "description": "Optional end date in YYYY-MM-DD format."},
                    "status": {"type": "string", "description": "Optional status filter: Open or Closed."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sales_summary",
            "description": "Calculate order count and total sales from orders, optionally by region and date range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "Optional region filter: North, South, East, or West."},
                    "date_from": {"type": "string", "description": "Optional start date in YYYY-MM-DD format."},
                    "date_to": {"type": "string", "description": "Optional end date in YYYY-MM-DD format."},
                },
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "get_table_schema": get_table_schema,
    "get_order_status": get_order_status,
    "get_shipments_by_order": get_shipments_by_order,
    "get_delayed_shipments": get_delayed_shipments,
    "get_remedial_summary": get_remedial_summary,
    "get_sales_summary": get_sales_summary,
}


# -----------------------------------------------------------------------------
# LLM client and response helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def get_client():
    w = WorkspaceClient()
    return w.serving_endpoints.get_open_ai_client()


def extract_text(content: Any) -> str:
    """Databricks reasoning models can return content as a list. Keep only final text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        return "\n".join([part for part in text_parts if part])
    return str(content)


def normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not tool_calls:
        return []
    return [tc.model_dump() if hasattr(tc, "model_dump") else dict(tc) for tc in tool_calls]


def ask_model(user_prompt: str) -> tuple[str, list[dict[str, Any]]]:
    client = get_client()
    api_messages = st.session_state.api_messages
    api_messages.append({"role": "user", "content": user_prompt})

    tool_debug: list[dict[str, Any]] = []

    first_response = client.chat.completions.create(
        model=MODEL,
        messages=api_messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=MAX_TOKENS,
    )
    first_msg = first_response.choices[0].message
    tool_calls = normalize_tool_calls(first_msg.tool_calls)

    if tool_calls:
        api_messages.append({
            "role": "assistant",
            "content": first_msg.content,
            "tool_calls": tool_calls,
        })

        for tool_call in tool_calls:
            function_name = tool_call["function"]["name"]
            raw_args = tool_call["function"].get("arguments", "{}")
            try:
                function_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                function_args = {}

            if function_name not in TOOL_FUNCTIONS:
                function_output = json.dumps({"error": f"Unknown tool: {function_name}"})
            else:
                try:
                    function_output = TOOL_FUNCTIONS[function_name](**function_args)
                except Exception as exc:
                    function_output = json.dumps({"error": str(exc), "tool": function_name})

            api_messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": function_output,
            })
            tool_debug.append({
                "tool": function_name,
                "arguments": function_args,
                "output": json.loads(function_output),
            })

        final_response = client.chat.completions.create(
            model=MODEL,
            messages=api_messages,
            tools=TOOLS,
            max_tokens=MAX_TOKENS,
        )
        final_msg = final_response.choices[0].message
        assistant_text = extract_text(final_msg.content)
        api_messages.append({"role": "assistant", "content": assistant_text})
        return assistant_text, tool_debug

    assistant_text = extract_text(first_msg.content)
    api_messages.append({"role": "assistant", "content": assistant_text})
    return assistant_text, tool_debug


# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------
st.set_page_config(page_title=APP_TITLE, page_icon="📦", layout="wide")
st.title("📦 Lakehouse Order Analytics Assistant")
st.caption("Databricks Free Edition + AI Gateway model + OpenAI-style function calling")

with st.sidebar:
    st.header("Configuration")
    st.write(f"**Model:** `{MODEL}`")
    st.write("**Platform:** Databricks Apps / Streamlit")
    st.write("**Integration:** AI Gateway / Serving Endpoint OpenAI-compatible client")

    if st.button("Reset chat"):
        st.session_state.ui_messages = []
        st.session_state.api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.last_tools = []
        st.rerun()

    st.divider()
    st.subheader("Try these prompts")
    st.code("What is the status of order ORD-1001?")
    st.code("Which shipments are delayed in the South region?")
    st.code("Give me a remedial summary for May 2026.")
    st.code("What columns are available in the shipments table?")
    st.code("Summarize sales in the North region for May 2026.")

    st.divider()
    with st.expander("Dataset preview"):
        data = load_data()
        selected_table = st.selectbox("Table", ["orders", "shipments", "remedials", "order_lines", "products", "customers"])
        df = data[selected_table]
        assert isinstance(df, pd.DataFrame)
        st.dataframe(df, use_container_width=True)

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []
if "api_messages" not in st.session_state:
    st.session_state.api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
if "last_tools" not in st.session_state:
    st.session_state.last_tools = []

for message in st.session_state.ui_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask about orders, shipments, sales, schemas, or remedials...")

if prompt:
    st.session_state.ui_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Calling Databricks model and tools..."):
            answer, tool_debug = ask_model(prompt)
        st.markdown(answer)

    st.session_state.ui_messages.append({"role": "assistant", "content": answer})
    st.session_state.last_tools = tool_debug

if st.session_state.last_tools:
    with st.expander("Last tool calls debug - useful for project screenshots"):
        st.json(st.session_state.last_tools)
