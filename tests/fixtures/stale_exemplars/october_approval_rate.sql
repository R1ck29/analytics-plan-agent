-- @id: october_approval_rate
-- @title: What was the approval rate by region and payment method in October 2025?
-- @intent: breakdown
-- @metrics: attempts, approved, approval_rate
-- @dimensions: region, payment_method
-- @tables: fact_transactions
-- @notes: Monthly gateway report using all payment attempts.
-- ---
SELECT f.region, f.payment_method, COUNT(1) AS attempts,
       SUM(CASE WHEN f.status = 'approved' THEN 1 ELSE 0 END) AS approved,
       CAST(SUM(CASE WHEN f.status = 'approved' THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(1) AS approval_rate
FROM fact_transactions AS f
WHERE f.txn_date >= DATE '2025-10-01' AND f.txn_date < DATE '2025-11-01'
GROUP BY 1, 2
HAVING COUNT(DISTINCT f.user_id) >= 20
ORDER BY f.region, f.payment_method
LIMIT 200
