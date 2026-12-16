{#
  Read a raw landing-zone dataset.
  DuckDB: reads files directly from $SUTRA_RAW_DIR (parquet glob or CSV), adding _source_file.
  Snowflake: reads the pre-loaded RAW.<name> table (COPY INTO from a stage).
#}
{% macro read_raw(name, rel_path, fmt='parquet') -%}
  {%- if target.type == 'duckdb' -%}
    {%- set base = env_var('SUTRA_RAW_DIR', '../data/raw') | replace('\\', '/') -%}
    {%- if fmt == 'parquet' -%}
      read_parquet('{{ base }}/{{ rel_path }}', filename = true, union_by_name = true)
    {%- else -%}
      read_csv_auto('{{ base }}/{{ rel_path }}', header = true, filename = true)
    {%- endif -%}
  {%- else -%}
    {{ source('raw', name) }}
  {%- endif -%}
{%- endmacro %}

{% macro date_diff_days(start_col, end_col) -%}
  {%- if target.type == 'snowflake' -%}datediff('day', {{ start_col }}, {{ end_col }})
  {%- else -%}date_diff('day', {{ start_col }}, {{ end_col }}){%- endif -%}
{%- endmacro %}
