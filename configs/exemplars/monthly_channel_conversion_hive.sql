-- @id: monthly_channel_conversion_hive
-- @title: Monthly transactions, sessions and conversion rate by channel
-- @intent: trend
-- @metrics: transactions, sessions, conversion_rate
-- @dimensions: month, channel
-- @tables: fact_transactions, fact_sessions
-- @dialects: hive
-- @notes: Each fact is grouped independently before joining on month and channel.
-- ---
WITH txn_agg AS (
  SELECT CAST(TRUNC(f.txn_date, 'MM') AS DATE) AS month, f.channel,
         COUNT(DISTINCT f.txn_id) AS transactions
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
    AND f.status = 'approved'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), sess_agg AS (
  SELECT CAST(TRUNC(s.session_date, 'MM') AS DATE) AS month, s.channel,
         COUNT(DISTINCT s.session_id) AS sessions
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT t.month, t.channel, t.transactions, s.sessions,
       CAST(t.transactions AS DOUBLE) / NULLIF(s.sessions, 0) AS conversion_rate
FROM txn_agg AS t INNER JOIN sess_agg AS s ON t.month = s.month AND t.channel = s.channel
ORDER BY t.month, t.channel
LIMIT 200
