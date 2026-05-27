# Suggested Graduation Project Response

I implemented a Databricks Streamlit chatbot called **Lakehouse Order Analytics Assistant**.

Platform and technology:
- Platform: Databricks Free Edition
- App framework: Streamlit via Databricks Apps
- Model integration: Databricks AI Gateway / Foundation Model API
- Model: `databricks-gpt-oss-20b`
- API style: OpenAI-compatible Chat Completions

The chatbot has a system prompt with knowledge of the retail order analytics database schema:
- `orders`
- `customers`
- `order_lines`
- `products`
- `shipments`
- `remedials`

The chatbot uses OpenAI-style function calling. I pass the `tools` parameter and `tool_choice="auto"`, so the LLM decides when to call a function. The implementation does not use custom keyword checks and does not ask the model to generate SQL as free-form text.

Implemented tools:
- `get_table_schema(table_name)`
- `get_order_status(order_number)`
- `get_shipments_by_order(order_number)`
- `get_delayed_shipments(region)`
- `get_remedial_summary(date_from, date_to, status)`
- `get_sales_summary(region, date_from, date_to)`

The app includes mock CSV data to demonstrate realistic order analytics questions and responses. Screenshots show the chatbot answering user questions and the debug panel showing which function was invoked by the model.
