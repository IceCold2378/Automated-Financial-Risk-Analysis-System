select
    id as audit_id,
    user_id,
    action,
    resource,
    created_at,
    created_at::date as created_date
from {{ source('app', 'audit_logs') }}
