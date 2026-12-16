-- One row per day: volume, risk mix, latency and retrieval coverage.
select
    created_date as analysis_date,
    count(*) as analyses,
    round(avg(overall_risk_score)::numeric, 1) as avg_risk_score,
    count(*) filter (where risk_level = 'low') as low_risk,
    count(*) filter (where risk_level = 'moderate') as moderate_risk,
    count(*) filter (where risk_level = 'high') as high_risk,
    count(*) filter (where risk_level = 'critical') as critical_risk,
    round(avg(processing_time_seconds)::numeric, 2) as avg_processing_s,
    round((percentile_cont(0.95) within group (order by processing_time_seconds))::numeric, 2) as p95_processing_s,
    round(avg(guidelines_checked)::numeric, 1) as avg_guidelines_checked
from {{ ref('stg_analysis_records') }}
group by created_date
