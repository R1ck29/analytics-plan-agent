-- @id: yoy_top_categories_compare
-- @title: Compare top five merchant categories by quarterly approved volume year over year
-- @intent: period_compare
-- @metrics: gross_volume
-- @dimensions: merchant_category
-- @tables: fact_transactions, dim_merchants
-- @dialects: trino, hive, databricks
-- @notes: Ranks categories on the current quarter and compares the same categories in the previous year.
-- ---
WITH totals AS (
  SELECT 'current' AS period_label, COALESCE(d.merchant_category, 'UNKNOWN') AS merchant_category,
         SUM(f.amount_usd) AS gross_volume
  FROM fact_transactions AS f
  LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
    AND f.status = 'approved'
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20
  UNION ALL
  SELECT 'reference' AS period_label, COALESCE(d.merchant_category, 'UNKNOWN') AS merchant_category,
         SUM(f.amount_usd) AS gross_volume
  FROM fact_transactions AS f
  LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id
  WHERE f.txn_date >= DATE '2025-04-01' AND f.txn_date < DATE '2025-07-01'
    AND f.status = 'approved'
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), top_keys AS (
  SELECT merchant_category FROM totals WHERE period_label = 'current'
  ORDER BY gross_volume DESC, merchant_category LIMIT 5
)
SELECT t.period_label, t.merchant_category, t.gross_volume
FROM totals AS t INNER JOIN top_keys AS k ON t.merchant_category = k.merchant_category
ORDER BY t.merchant_category, t.period_label
LIMIT 10
