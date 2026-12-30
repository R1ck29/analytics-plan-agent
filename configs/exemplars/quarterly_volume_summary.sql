-- @id: quarterly_volume_summary
-- @title: Quarterly approved volume, transactions and average order value
-- @intent: summary
-- @metrics: gross_volume, transactions, unique_users, avg_order_value
-- @dimensions:
-- @tables: fact_transactions
-- @dialects: trino, hive, databricks
-- @notes: Counts distinct transactions and users over the quarter.
-- ---
SELECT COALESCE(SUM(f.amount_usd), 0) AS gross_volume,
       COUNT(DISTINCT f.txn_id) AS transactions,
       COUNT(DISTINCT f.user_id) AS unique_users,
       SUM(f.amount_usd) / NULLIF(COUNT(DISTINCT f.txn_id), 0) AS avg_order_value
FROM fact_transactions AS f
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  AND f.status = 'approved'
LIMIT 1
