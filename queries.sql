-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s
    ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t
    ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all_ids AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_ids AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersect_ids AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only_ids AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT
    (SELECT COUNT(*) FROM union_all_ids) AS n_union_all,
    (SELECT COUNT(*) FROM union_ids) AS n_union,
    (SELECT COUNT(*) FROM intersect_ids) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_ids) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_subscriber_averages AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
slower_than_overall AS (
    SELECT
        subscriber_id,
        n_tickets,
        avg_hours
    FROM billing_subscriber_averages
    WHERE avg_hours > (
        SELECT AVG(resolution_hours)
        FROM tickets
        WHERE category = 'billing'
          AND resolution_hours IS NOT NULL
    )
)
SELECT
    subscriber_id,
    n_tickets,
    ROUND(avg_hours, 2) AS avg_hours
FROM slower_than_overall
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    previous_month_usage_gb AS usage_sep_gb,
    ROUND(
        100.0 * (data_gb - previous_month_usage_gb)
        / NULLIF(previous_month_usage_gb, 0),
        2
    ) AS usage_change_pct,
    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_windows
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
WITH subscriber_usage AS (
    SELECT
        s.subscriber_id,
        s.plan_id,
        s.contract,
        s.tenure_months,
        s.monthly_charges_inr,
        s.support_calls_30d,
        s.autopay,
        s.cancellation_reason,
        s.retention_offer_declined,
        s.churned,
        ROUND(
            100.0 * (u.data_gb - u.usage_sep_gb)
            / NULLIF(u.usage_sep_gb, 0),
            2
        ) AS usage_change_pct,
        ROUND(u.usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM subscribers AS s
    INNER JOIN (
        SELECT
            subscriber_id,
            data_gb,
            usage_sep_gb,
            usage_3m_avg_gb
        FROM (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb
            FROM monthly_usage
        ) AS usage_windows
        WHERE month = '2026-10'
    ) AS u
        ON u.subscriber_id = s.subscriber_id
),
ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    WHERE date(created_at) >= date(
        (SELECT MAX(created_at) FROM tickets),
        '-90 days'
    )
    GROUP BY subscriber_id
),
high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
      AND date(created_at) >= date(
          (SELECT MAX(created_at) FROM tickets),
          '-90 days'
      )
    GROUP BY subscriber_id
)
SELECT
    su.subscriber_id,
    p.line,
    su.contract,
    su.tenure_months,
    su.monthly_charges_inr,
    su.support_calls_30d,
    su.autopay,
    ts.tickets_90d,
    ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
    hp.high_priority_tickets,
    su.usage_change_pct,
    su.usage_3m_avg_gb,
    su.cancellation_reason,
    su.retention_offer_declined,
    su.churned
FROM subscriber_usage AS su
INNER JOIN plans AS p
    ON p.plan_id = su.plan_id
LEFT JOIN ticket_summary AS ts
    ON ts.subscriber_id = su.subscriber_id
LEFT JOIN high_priority_summary AS hp
    ON hp.subscriber_id = su.subscriber_id
ORDER BY su.subscriber_id;
