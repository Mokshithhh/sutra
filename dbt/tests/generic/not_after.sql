{# Fails for rows where a date column is later than a reference column/expression (future dates). #}
{% test not_after(model, column_name, reference) %}
select * from {{ model }} where cast({{ column_name }} as date) > cast({{ reference }} as date)
{% endtest %}
