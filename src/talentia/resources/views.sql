-- Vues analytiques TALENTIA (PostgreSQL), utilisables telles quelles dans Power BI, Metabase ou psql.
-- « 12 mois » = 12 mois glissants jusqu'à la dernière offre chargée.

CREATE OR REPLACE VIEW v_offres_12m AS
SELECT *
FROM offers
WHERE created_at >= (SELECT max(created_at) FROM offers) - INTERVAL '12 months';

-- Volume mensuel par métier et variation par rapport au même mois un an plus tôt
CREATE OR REPLACE VIEW v_offres_mensuelles AS
WITH m AS (
    SELECT metier, date_trunc('month', created_at)::date AS mois, count(*) AS n_offres
    FROM offers
    GROUP BY 1, 2
)
SELECT m.metier, m.mois, m.n_offres,
       round(m.n_offres::numeric / nullif(p.n_offres, 0) - 1, 4) AS variation_annuelle
FROM m
LEFT JOIN m AS p ON p.metier = m.metier AND p.mois = (m.mois - INTERVAL '1 year')::date;

-- Part des offres d'un métier qui citent chaque compétence, avec son rang
CREATE OR REPLACE VIEW v_competences_par_metier AS
WITH total AS (SELECT metier, count(*) AS n FROM v_offres_12m GROUP BY metier)
SELECT o.metier, s.skill_id, s.label AS competence, s.category AS categorie,
       count(*) AS n_offres,
       round(count(*)::numeric / t.n, 4) AS part_offres,
       rank() OVER (PARTITION BY o.metier ORDER BY count(*) DESC) AS rang
FROM v_offres_12m AS o
JOIN offer_skills AS os USING (offer_id)
JOIN skills AS s USING (skill_id)
JOIN total AS t ON t.metier = o.metier
GROUP BY o.metier, s.skill_id, s.label, s.category, t.n;

-- Quartiles de salaire affiché par métier et niveau d'expérience
CREATE OR REPLACE VIEW v_salaires_par_metier AS
SELECT metier,
       CASE WHEN coalesce(experience_years, 0) = 0 THEN '0 an'
            WHEN experience_years <= 2 THEN '1-2 ans'
            WHEN experience_years <= 5 THEN '3-5 ans'
            ELSE '6 ans et plus' END AS experience,
       count(*) AS n_offres,
       round(percentile_cont(0.25) WITHIN GROUP (ORDER BY salary_annual)::numeric) AS p25,
       round(percentile_cont(0.50) WITHIN GROUP (ORDER BY salary_annual)::numeric) AS mediane,
       round(percentile_cont(0.75) WITHIN GROUP (ORDER BY salary_annual)::numeric) AS p75
FROM v_offres_12m
WHERE salary_annual IS NOT NULL
GROUP BY 1, 2;
