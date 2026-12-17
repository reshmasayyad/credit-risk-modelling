-- The staging table contains only source columns relevant to this study.
-- Dates are converted to ISO YYYY-MM-DD during ingestion.
WITH eligible AS (
    SELECT *,
           CASE WHEN substr(disbursed, 6) = '02-29'
                THEN date(disbursed, '+24 months', '-1 day')
                ELSE date(disbursed, '+24 months') END AS observation_end
    FROM loans
    WHERE disbursed IS NOT NULL
      AND approval_date <= disbursed
      AND gross_approval > 0
      AND (charge_off_date IS NULL OR charge_off_date >= disbursed)
      AND ((status = 'CHGOFF' AND charge_off_date BETWEEN disbursed AND snapshot)
           OR (status IN ('PIF', 'EXEMPT') AND charge_off_date IS NULL))
)
SELECT disbursed,
       observation_end,
       gross_approval,
       CASE WHEN guaranteed_amount BETWEEN 0 AND gross_approval
            THEN guaranteed_amount / gross_approval END AS guarantee_share,
       CASE WHEN initial_rate > 0 THEN initial_rate END AS initial_rate,
       industry,
       processing,
       rate_type,
       business_type,
       revolver,
       CASE WHEN charge_off_date BETWEEN disbursed AND observation_end
            THEN 1 ELSE 0 END AS chargeoff_24m
FROM eligible
WHERE observation_end <= snapshot
  AND strftime('%Y', disbursed) BETWEEN '2010' AND '2019'
ORDER BY disbursed
