-- @id: category_breakdown_dim_join
-- @title: Quarterly approved volume and average order value by merchant category
-- @intent: breakdown
-- @metrics: gross_volume, avg_order_value
-- @dimensions: merchant_category
-- @tables: fact_transactions, dim_merchants
-- @dialects: trino, hive, databricks
-- @notes: Preserves uncategorized payments and suppresses categories below the user threshold.
-- ---
SELECT COALESCE(d.merchant_category, 'UNKNOWN') AS merchant_category,
       SUM(f.amount_usd) AS gross_volume,
       SUM(f.amount_usd) / NULLIF(COUNT(DISTINCT f.txn_id), 0) AS avg_order_value
FROM fact_transactions AS f
LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  AND f.status = 'approved'
GROUP BY 1
HAVING COUNT(DISTINCT f.user_id) >= 20
ORDER BY merchant_category
LIMIT 200
