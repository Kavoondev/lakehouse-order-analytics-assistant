# Lakehouse Order Analytics Assistant

Databricks Free Edition Streamlit chatbot using Databricks AI Gateway / Foundation Model APIs and OpenAI-style function calling.

## Files

```text
app.py                         # Streamlit chatbot application
app.yaml                       # Databricks Apps startup config
requirements.txt               # Python dependencies
data/orders.csv                # Mock order header data
data/customers.csv             # Mock customer data
data/order_lines.csv           # Mock order line data
data/products.csv              # Mock product reference data
data/shipments.csv             # Mock shipment data
data/remedials.csv             # Mock remedial case data
data/table_schema.json         # Domain schema used by the app
notebook_validation.py         # Optional notebook test for model + function calling
```

## What the chatbot demonstrates

- Platform-specific AI integration in Databricks Free Edition.
- Databricks AI Gateway / Foundation Model API call.
- Streamlit chatbot UI.
- System prompt with database/domain knowledge.
- OpenAI-style function calling with `tools` and `tool_choice="auto"`.
- Tool response added back as `{ "role": "tool", "tool_call_id": "...", "content": "..." }`.
- No custom keyword routing such as `if "customer" in user_question`.
- No free-form SQL generation/parsing.

## Recommended model

Default model is configured in `app.yaml`:

```yaml
DATABRICKS_MODEL=databricks-gpt-oss-20b
```

You can switch to `databricks-gpt-oss-120b` if you want stronger answers.

## Test prompts

Use these prompts for screenshots:

```text
What is the status of order ORD-1001?
Which shipments are delayed in the South region?
Give me a remedial summary for May 2026.
What columns are available in the shipments table?
Summarize sales in the North region for May 2026.
```

## Submission screenshots

Recommended screenshots:

1. Databricks App running with the chatbot UI.
2. Chat answer for `What is the status of order ORD-1001?`.
3. Expanded `Last tool calls debug` panel showing the tool call and tool output.
4. Code screenshot showing `tools=TOOLS` and `tool_choice="auto"`.
5. Optional: AI Gateway models list showing `databricks-gpt-oss-20b` / `databricks-gpt-oss-120b`.
