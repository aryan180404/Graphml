-- Turns the three raw Elliptic files into typed, joined and checked tables.
-- Placeholders {features_csv}, {classes_csv}, {edges_csv} and {columns} are filled in by data.py.

-- 1. Raw files. The features file has no header row, so data.py supplies names and types.
--    Without fixed types, DuckDB would guess them from the first rows and could round values.
CREATE OR REPLACE TABLE raw_features AS
SELECT * FROM read_csv('{features_csv}', header = false, columns = {columns});

CREATE OR REPLACE TABLE raw_classes AS
SELECT CAST("txId" AS BIGINT) AS tx_id, CAST("class" AS VARCHAR) AS class
FROM read_csv('{classes_csv}', header = true, all_varchar = true);

CREATE OR REPLACE TABLE raw_edges AS
SELECT CAST("txId1" AS BIGINT) AS src_tx, CAST("txId2" AS BIGINT) AS dst_tx
FROM read_csv('{edges_csv}', header = true, all_varchar = true);

-- 2. One row per transaction, with a stable position, a time step and a clean label.
--    In the files class 1 is illicit and class 2 is licit. Here illicit = 1, licit = 0
--    and unknown = -1.
CREATE OR REPLACE TABLE nodes AS
SELECT
    CAST(row_number() OVER (ORDER BY f.time_step, f.tx_id) - 1 AS BIGINT) AS node_idx,
    f.tx_id,
    f.time_step,
    CASE c.class WHEN '1' THEN 1 WHEN '2' THEN 0 ELSE -1 END AS label
FROM raw_features f
LEFT JOIN raw_classes c ON c.tx_id = f.tx_id;

-- 3. Payment links, rewritten from transaction ids to node positions.
CREATE OR REPLACE TABLE edges AS
SELECT
    s.node_idx  AS src,
    d.node_idx  AS dst,
    s.time_step AS src_step,
    d.time_step AS dst_step
FROM raw_edges e
JOIN nodes s ON s.tx_id = e.src_tx
JOIN nodes d ON d.tx_id = e.dst_tx;

-- 4. A profile of each time step. The report uses it to explain sudden drops.
CREATE OR REPLACE TABLE step_profile AS
WITH n AS (
    SELECT time_step,
           count(*)                           AS transactions,
           count(*) FILTER (WHERE label = 1)  AS illicit,
           count(*) FILTER (WHERE label = 0)  AS licit,
           count(*) FILTER (WHERE label = -1) AS unknown
    FROM nodes GROUP BY time_step
), e AS (
    SELECT src_step AS time_step, count(*) AS links FROM edges GROUP BY src_step
)
SELECT n.*,
       coalesce(e.links, 0) AS links,
       n.illicit / nullif(n.illicit + n.licit, 0) AS illicit_share_of_labelled
FROM n LEFT JOIN e USING (time_step)
ORDER BY time_step;

-- 5. Facts that must hold before training. data.py stops if a check fails.
CREATE OR REPLACE TABLE checks AS
SELECT
    (SELECT count(*) FROM nodes)                                  AS n_nodes,
    (SELECT count(DISTINCT tx_id) FROM nodes)                     AS n_distinct_tx,
    (SELECT count(*) FROM raw_edges)                              AS n_raw_edges,
    (SELECT count(*) FROM edges)                                  AS n_edges,
    (SELECT count(*) FROM edges WHERE src_step <> dst_step)       AS n_edges_across_time,
    (SELECT count(*) FROM nodes WHERE label = 1)                  AS n_illicit,
    (SELECT count(*) FROM nodes WHERE label = 0)                  AS n_licit,
    (SELECT count(*) FROM nodes WHERE label = -1)                 AS n_unknown,
    (SELECT min(time_step) FROM nodes)                            AS first_step,
    (SELECT max(time_step) FROM nodes)                            AS last_step;
