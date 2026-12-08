{% test unique_pay_plan_grade(model) %}
-- One row per pay plan and grade.
select pay_plan, grade, count(*) as rows_per_key
from {{ model }}
group by 1, 2
having count(*) > 1
{% endtest %}
