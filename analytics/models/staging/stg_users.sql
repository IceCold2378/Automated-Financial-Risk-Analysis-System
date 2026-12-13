select
    id as user_id,
    lower(email) as email,
    role,
    (is_active = 1) as is_active,
    created_at
from {{ source('app', 'users') }}
