-- @id: gateway_approval_rate_by_region
-- @title: November approval rate by region and payment method
-- @intent: breakdown
-- @metrics: approval_rate
-- @dimensions: region, payment_method
-- @tables: fact_transactions
-- @dialects: trino, hive, databricks
-- @notes: Uses all payment attempts as the denominator.
-- ---
SELECT f.region, f.payment_method,
       CAST(SUM(CASE WHEN f.status = 'approved' THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(1)
         AS approval_rate
FROM fact_transactions AS f
WHERE f.txn_date >= DATE '2025-11-01' AND f.txn_date < DATE '2025-12-01'
GROUP BY 1, 2
HAVING COUNT(DISTINCT f.user_id) >= 20
ORDER BY f.region, f.payment_method
LIMIT 200
