{#- Shared location logic, so every model derives keys and regions the same way. -#}

{% macro location_key(city, state, country) -%}
    to_hex(md5(concat(
        coalesce(lower(trim({{ city }})), ''), '|',
        coalesce(lower(trim({{ state }})), ''), '|',
        coalesce(lower(trim({{ country }})), '')
    )))
{%- endmacro %}

{% macro location_region(state, country, mapped_region) -%}
    case
        when {{ country }} != 'United States' then 'International'
        when {{ state }} is null then 'Remote / Negotiable'
        else {{ mapped_region }}
    end
{%- endmacro %}
