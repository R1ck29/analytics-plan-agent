WITH txn_agg AS (
SELECT 'current' AS period_label, f.channel AS channel, COUNT(DISTINCT f.txn_id) AS transactions
FROM fact_transactions AS f LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id
WHERE f.txn_date >= ? AND f.txn_date < ? AND status = 'approved' AND d.merchant_tier = ?
GROUP BY 2
HAVING COUNT(DISTINCT f.user_id) >= ?
UNION ALL
SELECT 'reference' AS period_label, f.channel AS channel, COUNT(DISTINCT f.txn_id) AS transactions
FROM fact_transactions AS f LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id
WHERE f.txn_date >= ? AND f.txn_date < ? AND status = 'approved' AND d.merchant_tier = ?
GROUP BY 2
HAVING COUNT(DISTINCT f.user_id) >= ?
),
sess_agg AS (
SELECT 'current' AS period_label, s.channel AS channel, COUNT(DISTINCT s.session_id) AS sessions
FROM fact_sessions AS s LEFT JOIN dim_merchants AS d ON s.merchant_id = d.merchant_id
WHERE s.session_date >= ? AND s.session_date < ? AND d.merchant_tier = ?
GROUP BY 2
HAVING COUNT(DISTINCT s.user_id) >= ?
UNION ALL
SELECT 'reference' AS period_label, s.channel AS channel, COUNT(DISTINCT s.session_id) AS sessions
FROM fact_sessions AS s LEFT JOIN dim_merchants AS d ON s.merchant_id = d.merchant_id
WHERE s.session_date >= ? AND s.session_date < ? AND d.merchant_tier = ?
GROUP BY 2
HAVING COUNT(DISTINCT s.user_id) >= ?
),
grouped AS (
SELECT COALESCE(t.period_label, s.period_label) AS period_label, COALESCE(t.channel, s.channel) AS channel, COALESCE(t.transactions, 0) AS transactions, COALESCE(s.sessions, 0) AS sessions FROM txn_agg AS t FULL OUTER JOIN sess_agg AS s ON t.period_label = s.period_label AND t.channel = s.channel
),
measures AS (SELECT period_label, channel, CAST(transactions AS DOUBLE) / NULLIF(sessions, 0) AS conversion_rate, transactions AS proof_transactions, sessions AS proof_sessions FROM grouped),
top_keys AS (SELECT channel FROM measures WHERE period_label = 'current' ORDER BY conversion_rate DESC, channel LIMIT ?)
SELECT m.period_label, m.channel, m.conversion_rate, m.proof_transactions, m.proof_sessions FROM measures AS m INNER JOIN top_keys AS k ON m.channel = k.channel ORDER BY m.channel, period_label LIMIT ?
