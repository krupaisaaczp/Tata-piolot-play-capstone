
-- Q1: Revenue and recharge summary by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM recharges r
JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who have never made a successful recharge

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Ranking subscribers by spending within each city

WITH subscriber_spending AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_spending
    FROM subscribers s
    JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),

city_rankings AS (
    SELECT
        subscriber_id,
        city,
        total_spending,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_spending DESC
        ) AS spending_rank,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_spending DESC
        ) AS dense_spending_rank,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_spending DESC, subscriber_id
        ) AS row_number_rank
    FROM subscriber_spending
)

SELECT *
FROM city_rankings
ORDER BY city, spending_rank, subscriber_id;


-- Q4: Running total of successful recharges for a subscriber

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
