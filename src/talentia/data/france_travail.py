"""Client de l'API « Offres d'emploi v2 » de France Travail.

Accès : créer une application sur https://francetravail.io, s'abonner à l'API
« Offres d'emploi v2 », puis renseigner FT_CLIENT_ID / FT_CLIENT_SECRET dans le .env.

Contraintes de l'API gérées ici :
- authentification OAuth2 « client credentials » (jeton renouvelé automatiquement) ;
- pagination par plage `range=debut-fin` (150 résultats max par appel, index max ~3149) ;
- limitation de débit (respect d'un nombre d'appels par seconde, reprise sur 429/5xx).

Pour dépasser la limite d'index d'une requête, la collecte découpe par fenêtre de dates
puis par département quand une fenêtre renvoie trop de résultats.
Vérifiez la documentation officielle : les paramètres peuvent évoluer.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from talentia.config import Settings, get_settings
from talentia.data.geo import DEPT_TO_REGION

log = logging.getLogger(__name__)

PAGE_SIZE = 150
MAX_INDEX = 3149


class FranceTravailError(RuntimeError):
    pass


class FranceTravailClient:
    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None):
        self.s = settings or get_settings()
        if not (self.s.ft_client_id and self.s.ft_client_secret):
            raise FranceTravailError("FT_CLIENT_ID et FT_CLIENT_SECRET doivent être définis (voir .env.example).")
        self.http = client or httpx.Client(timeout=30.0)
        self._token: str | None = None
        self._token_exp = 0.0
        self._min_interval = 1.0 / self.s.ft_max_requests_per_second
        self._last_call = 0.0

    # ---- authentification ---------------------------------------------------------
    def _get_token(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        r = self.http.post(
            self.s.ft_token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self.s.ft_client_id,
                "client_secret": self.s.ft_client_secret,
                "scope": self.s.ft_scope,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if r.status_code != 200:
            raise FranceTravailError(f"Échec d'authentification ({r.status_code}) : {r.text[:200]}")
        payload = r.json()
        self._token = payload["access_token"]
        self._token_exp = time.time() + float(payload.get("expires_in", 1499))
        return self._token

    # ---- appel avec limitation de débit et reprises -----------------------------------
    def _get(self, params: dict, max_retries: int = 5) -> httpx.Response:
        for attempt in range(max_retries):
            wait = self._min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            r = self.http.get(self.s.ft_search_url, params=params, headers={"Authorization": f"Bearer {self._get_token()}", "Accept": "application/json"})
            if r.status_code in (200, 206, 204):
                return r
            if r.status_code == 401:
                self._token = None
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                backoff = float(r.headers.get("Retry-After", 2 ** attempt))
                log.warning("HTTP %s, nouvelle tentative dans %.1fs", r.status_code, backoff)
                time.sleep(backoff)
                continue
            raise FranceTravailError(f"Erreur API {r.status_code} : {r.text[:300]}")
        raise FranceTravailError("Nombre maximal de tentatives atteint.")

    @staticmethod
    def _total(r: httpx.Response) -> int:
        # En-tête « Content-Range: offres 0-149/1234 »
        cr = r.headers.get("Content-Range", "")
        try:
            return int(cr.rsplit("/", 1)[1])
        except (IndexError, ValueError):
            return 0

    def search(self, **params) -> Iterator[dict]:
        """Itère sur toutes les offres d'une requête (dans la limite de MAX_INDEX)."""
        start = 0
        while start <= MAX_INDEX:
            end = min(start + PAGE_SIZE - 1, MAX_INDEX)
            r = self._get({**params, "range": f"{start}-{end}"})
            if r.status_code == 204 or not r.content:
                return
            results = r.json().get("resultats", [])
            yield from results
            total = self._total(r)
            if len(results) < PAGE_SIZE or end + 1 >= total:
                return
            start = end + 1

    def count(self, **params) -> int:
        r = self._get({**params, "range": "0-0"})
        return 0 if r.status_code == 204 else self._total(r)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_window(client: FranceTravailClient, start: datetime, end: datetime, extra: dict | None = None) -> Iterator[dict]:
    """Collecte une fenêtre de dates ; redécoupe par département si > MAX_INDEX résultats."""
    params = {"minCreationDate": _iso(start), "maxCreationDate": _iso(end), **(extra or {})}
    n = client.count(**params)
    if n <= MAX_INDEX + 1:
        yield from client.search(**params)
        return
    if (end - start) > timedelta(hours=6):
        mid = start + (end - start) / 2
        yield from collect_window(client, start, mid, extra)
        yield from collect_window(client, mid, end, extra)
        return
    for dept in DEPT_TO_REGION:
        yield from client.search(**params, departement=dept)


def collect_to_jsonl(start: datetime, end: datetime, out_path: Path, keywords: str | None = None,
                     settings: Settings | None = None) -> int:
    """Collecte jour par jour les offres créées entre `start` et `end` vers un fichier JSONL brut."""
    client = FranceTravailClient(settings)
    extra = {"motsCles": keywords} if keywords else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    n = 0
    day = start
    with out_path.open("a", encoding="utf-8") as f:
        while day < end:
            nxt = min(day + timedelta(days=1), end)
            for offer in collect_window(client, day, nxt, extra):
                if offer.get("id") in seen:
                    continue
                seen.add(offer["id"])
                offer["_collected_at"] = datetime.now(timezone.utc).isoformat()
                f.write(json.dumps(offer, ensure_ascii=False) + "\n")
                n += 1
            log.info("%s : %d offres cumulées", day.date(), n)
            day = nxt
    return n
