-- Exposure, risk and expected loss of the portfolio by rating grade.
SELECT
    grade,
    COUNT(*)                                                       AS loans,
    SUM(exposure)                                                  AS exposure,
    ROUND(100.0 * SUM(exposure) / SUM(SUM(exposure)) OVER (), 1)   AS exposure_share_pct,
    ROUND(AVG(score), 0)                                           AS avg_score,
    ROUND(100.0 * AVG(pd), 1)                                      AS avg_pd_pct,
    ROUND(SUM(ecl), 0)                                             AS ecl,
    ROUND(100.0 * SUM(ecl) / SUM(exposure), 2)                     AS coverage_pct
FROM scored_loans
GROUP BY grade
ORDER BY grade;
