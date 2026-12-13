select
    id as analysis_id,
    user_id,
    filename,
    overall_risk_score,
    lower(overall_risk_level) as risk_level,
    lower(recommendation) as recommendation,
    guidelines_checked,
    processing_time_seconds,
    llm_provider,
    llm_model,
    created_at,
    created_at::date as created_date
from {{ source('app', 'analysis_records') }}
