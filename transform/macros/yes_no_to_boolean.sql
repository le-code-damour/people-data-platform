{#- USAJOBS stores flags as "Y"/"N" strings. Anything else becomes null. -#}
{% macro yes_no_to_boolean(json_path) -%}
    case upper(trim(json_value(record, '{{ json_path }}')))
        when 'Y' then true
        when 'N' then false
    end
{%- endmacro %}
