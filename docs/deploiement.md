# Déploiement

## Local
Voir « Démarrage » dans le README : PostgreSQL, `talentia run-all`, puis `talentia serve` (dashboard et API sur le port 8000).

## Docker Compose (un serveur)
```bash
cp .env.example .env                   # changer POSTGRES_PASSWORD, renseigner FT_CLIENT_ID/SECRET et ANTHROPIC_API_KEY (optionnels)
docker compose --profile pipeline run --rm pipeline
docker compose up -d --build app
```
Les ports 8000 et 5432 n'écoutent que sur la machine locale : placez un reverse proxy HTTPS devant l'application. Après un ré-entraînement ou un chargement, redémarrez-la (`docker compose restart app`).

## Cloud (exemples)
- **API** : l'image Docker sur Cloud Run, Azure Container Apps, AWS App Runner ou Render. Comptez 2 Go de RAM : le matcher est chargé en mémoire.
- **Base** : PostgreSQL managé (Cloud SQL, RDS, Neon, Supabase), via `DATABASE_URL`.
- **Artefacts et données** : un bucket (S3/GCS) synchronisé au démarrage, ou un volume persistant.
- **Planification** : Airflow, Cloud Scheduler + job, ou cron sur la machine du pipeline.
- **Secrets** : gestionnaire de secrets de la plateforme, jamais dans l'image.

## Avant d'ouvrir l'API au public
- CORS est fermé par défaut (le dashboard est servi par l'API). Pour un autre front : `CORS_ORIGINS='["https://mon-site.fr"]'`.
- Ajouter une authentification (clé d'API ou OAuth) et une limitation de débit sur `/candidate/*` et `/assistant/*`.
- Placer l'API derrière un reverse proxy HTTPS.
- Mettre en place la supervision : `/health`, temps de réponse, erreurs 5xx, dérive des données.
