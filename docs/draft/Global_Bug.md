# Plan Directeur Unifié d’Architecture et de Refactorisation (Autonome)

> Document autonome consolidant l’audit technique complet et le séquencement par lots. Les statuts, références de code et identifiants des 73 points de suivi sont conservés; les arbitrages ci-dessous fixent les contrats et le séquencement, sans déclarer leur implémentation.
> **Guide d’onboarding développeur & conventions d’adaptation**
>
> - **Lire et exécuter :** suivre strictement la séquence de sous-lots L1 → L8 indiquée ci-dessous (y compris l’ordre exact L4.1 → L5.1 → L4.2). Chaque sous-lot est un commit exécutable. Les ARB-1 à ARB-16 sont des contrats bloquants : ne pas coder un lot qui les contourne. Chaque gate de clôture exige tests pertinents et validation visuelle de sa checklist; preuves absentes restent « non vérifiables ».
> - **Références d’implémentation :** constantes numériques, noms de champs/méthodes et signatures des blocs « Spécifications bas niveau & invariants (référence d’implémentation) » sont des valeurs cibles de référence. Les adapter aux conventions du code réel si nécessaire, sans violer les invariants mathématiques, l’ordre des transformations, la monotonie des identifiants ni les règles de concurrence/propriété. Aucune adaptation ne réintroduit un contrat temporaire rejeté. Les paramètres chiffrés ci-dessous qui ne sont pas calibrés sont des valeurs par défaut à calibrer (RuntimeConfig, ou configuration du composant concerné); des micro-arbitrages auront lieu lors de l’intégration.
> - **Pourquoi cette architecture :** pipeline hybride sur flux de jeu de type Rocket League : un Fast Path temps réel maintient une sortie à faible latence, tandis qu’un Slow Path OCR/détection asynchrone confirme les identités. La latence et le retard accumulé comptent; une erreur de frame ou une course peut laisser fuiter une zone sensible, et les buffers, événements, handles ou allocations cumulés menacent la stabilité des longues sessions.

## 1. Conventions & glossaire

- **ARB-n** : identifiant d’un arbitrage de ce document; ARB-1 à ARB-8 sont les arbitrages de séquencement/contrat, ARB-9 à ARB-16 intègrent des décisions héritées.
- **Lx.y** : sous-lot/commit autonome (par exemple L4.2); **L1…L8** désigne les lots. Les lots constituent l’unique référentiel de séquencement.
- **A*, P*, I*, D*, PH\*** : identifiants de points de suivi repris du registre source. Ils restent inchangés, y compris le point source **D2** (`target_fps=120`) et les points préfixés `PH` (par exemple PH0.1); ils ne désignent pas des arbitrages ni des lots.
- **Slow** : voie de détection lente qui analyse une frame capturée et produit des détections; **Fast** : voie de suivi rapide qui propose des mises à jour de suivi entre résultats Slow.
- **Proposeur** : worker qui calcule et transmet un résultat sans modifier l’état partagé; `main` est l’unique écrivain du registry.
- **FrameContext** : contexte immutable d’une frame (identité, timestamp de capture, image et métadonnées nécessaires au traitement).
- **SlowResult** : résultat Slow immuable attaché à la frame réellement analysée, avec ses zones et temps de traitement; il conserve notamment l’identité et le timestamp de la frame source.
- **event_frame_id** : identifiant entier obligatoire de la frame associée à un événement lifecycle, utilisé pour retrouver la bonne image dans le dumper.
- **source_frame_id** : identifiant entier obligatoire de la frame effectivement analysée par Slow; hors Slow, il est égal à `event_frame_id`.
- **RuntimeConfig** : configuration runtime complète et validée, agrégée avant utilisation; le reload appelé depuis `main.py` est désactivé en L1.1, l’appel de secours FastTrackThread est commenté en L1.2, et le reload/snapshot cohérent par cycle est réactivé en L8.2 avec validations/refus identiques.
- **timebase** : contrat/module partagé de temps métier fondé sur les timestamps de capture, notamment `core/timebase.py` et `is_elapsed`.
- **Ring dumper** : tampon temporel borné de frames capturées, permettant d’associer un événement à sa frame et, si prévu, aux frames de contexte autour.
- **Checklist visuelle** : vérification observable à l’écran ou dans la sortie décrite pour chaque lot/sous-lot; elle constitue son critère de clôture.
- **Critère général de clôture** : chaque commit/sous-lot laisse l’application démarrable et fonctionnelle; un lot n’est clos qu’après validation visuelle de sa checklist. Les preuves runtime qui ne sont pas disponibles restent non vérifiables.

## 2. Arbitrages

- **ARB-1 — Commits complets et exécutables.** Chaque sous-lot `Lx.y` forme un commit complet; l’application doit démarrer et tourner à chaque commit. Aucun état intermédiaire ne doit nécessiter des commits suivants pour fonctionner.
- **ARB-2 — Clôture visuelle et retrait du rejeu.** Un lot est clos sur validation visuelle de sa checklist. Le lot L0 (rejeu) est retiré du plan; aucun lot de rejeu générique n’est créé. Les preuves runtime ponctuelles non fournies demeurent explicitement non vérifiables.
- **ARB-3 — L5 Fast unifié.** P07, A10 et A7 sont fusionnés en L5. Fast devient proposeur; seul `main` applique au registry. `fast_lost_report` peut avoir au plus une frame de retard.
- **ARB-4 — RuntimeConfig dès L1.** `config/config.py` expose `build_runtime_config(flat)`, point d’entrée du mapping runtime et de la collecte unique des violations croisées, qui assemble `CaptureConfig` et `TrackerConfig` dans `RuntimeConfig`. `RuntimeConfig` est une dataclass frozen simple contenant uniquement ces deux objets; chaque validation locale demeure dans son domaine, y compris lors d’une construction isolée. Le même builder et les mêmes validations s’appliquent au démarrage et, lorsque le reload sera réactivé, au reload (règle « refus identique »). `main.py` appelle `build_runtime_config(cfg)` une seule fois en L1.2 et branche la configuration sans validation parallèle. Le chemin de reload déclenché par `main.py` est désactivé dès L1.1; l’appel interne `FastTrackThread.maybe_reload()` est commenté en L1.2. Le reload coordonné et le snapshot de configuration par cycle sont livrés en L8.2, avec les validations du builder; aucun snapshot par cycle n’est publié en L1.
- **ARB-5 — `event_frame_id`.** C’est un `int` obligatoire, introduit dans sa forme finale en L2.2; tous les appels `emit_lifecycle` sont adaptés dans le même commit. Le contrat nullable/transitoire est rejeté. Les événements hors cycle (purge au rechargement, arrêt) reprennent le contexte de la dernière frame traitée, sans sentinelle.
- **ARB-5a — `source_frame_id`.** C’est un `int` obligatoire; hors Slow, il vaut `event_frame_id`. Introduit en L3.1 en même temps que `SlowResult`, la correction du phash sur la frame analysée et tous ses consommateurs.
- **ARB-6 — Module temps.** Le module commun est `core/timebase.py`.
- **ARB-7 — Paramètres.** En L1.2, conserver `dt_cap = 0.35` sans changement de comportement et appliquer strictement `fast_lost_after_s > fast_max_drift_s`; `CaptureThread.target_fps` est obligatoire et provient uniquement de `screen.capture_fps` (`CaptureConfig.capture_fps`, actuellement 120), sans défaut caché dans `CaptureThread.__init__`. Les règles croisées de L1.2, C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s`, sont collectées par `build_runtime_config`; la règle sur `dt_cap` est retirée en L7.1 lorsque C4 est activée, après décision de `dt_cap` et test en jeu.
- **ARB-8 — P06.** Le point P06 est placé en L8.
- **ARB-9 — Suspicion levée par Slow seulement.** Un résultat Slow accepté lève `fast_suspect`; un résultat Slow rejeté ne modifie pas ce flag. Fast peut suivre la géométrie d’un masque suspect, mais ne blanchit ni ne réactive un masque. Un `fast_lost_report` accepté met à jour le cycle de perte; seul un Slow ultérieur lève la suspicion.
- **ARB-10 — Aucun seuil Fast de sortie de suspicion.** Les sorties déclenchées par le nombre ou la qualité des matchs Fast, ainsi que la clé de configuration proposée pour compter ces matchs, sont abandonnées.
- **ARB-11 — Contrat Fast en suspicion.** `fast_suspect` figure dans `FastMaskView` et dans la construction du snapshot. Fast ne repropose pas en boucle `fast_lost_report` pour un masque déjà suspect.
- **ARB-12 — Bypass NCC désactivé en suspicion.** Lorsque `fast_suspect` est vrai, le bypass est désactivé et un `matchTemplate` est exécuté pour chaque masque suspect et chaque tick; le surcoût est attendu et évite de prendre un score synthétique de bypass pour une validation.
- **ARB-13 — Cohérence documentaire des règles de suspicion.** Les règles antérieures contradictoires, notamment toute sortie déclenchée par un nombre de correspondances Fast, sont remplacées par les arbitrages ARB-9 à ARB-12.
- **ARB-14 — Cycle de vie et floutage (décision héritée, correspondance en annexe).** `PENDING` n’est jamais flouté. À la création, la détection Slow compte comme première détection: si `confirm_after <= 1`, création directement en `CONFIRMED`; sinon `PENDING`. Après le nombre requis de matchs Fast consécutifs, un masque `PENDING` devient `TENTATIVE`, jamais `CONFIRMED`; les matchs Fast maintiennent `TENTATIVE` sans confirmer. Une nouvelle détection Slow incrémente `slow_detection_count`; seul le seuil `confirm_after` atteint par Slow confirme. Un `fast_lost_report` accepté place `fast_suspect=true` en `PENDING`/`TENTATIVE` sans les faire passer à `LOST`, et fait passer un `CONFIRMED` à `LOST`; Fast ne réactive jamais et un résultat Fast sur `LOST` est ignoré. Un Slow accepté lève la suspicion; une détection Slow réactive `LOST→CONFIRMED` uniquement si le masque était déjà confirmé. Les états non confirmés sont directement supprimés sur TTL ou garde-fou `unconfirmed_max_slow_gap_s`; un `LOST` expiré est supprimé. Toute suppression émet une seule fois `REMOVED` avec un motif; la correspondance exacte des motifs est différée au lot L4.2 (point ouvert 2.3); `REMOVED` est un événement, jamais un état de masque. La priorité d’éviction est `LOST < PENDING < TENTATIVE < CONFIRMED`; toute montée d’état remet à zéro `fast_match_streak` et `fast_miss_count`, sans effacer `slow_detection_count` ni les totaux bench. Le snapshot Fast porte `fast_suspect`, exclut `LOST` et inclut les états non confirmés; le bypass NCC est désactivé sur les masques suspects. Le détail d’intégration est rattaché au sous-lot L4.2 et aux points associés.
- **ARB-15 — Slow vide et génération Fast (décision héritée, correspondance en annexe).** Un résultat Slow vide qui passe le contrôle de fraîcheur est un résultat frais: il compte pour la sortie du flou plein écran d’A1 et avance la génération globale `slow_generation`, invalidant les résultats Fast antérieurs. Il ne provoque pas de perte immédiate; les masques expirent selon l’échéance ARB-16 ou le garde-fou Slow-gap des états non confirmés. La règle `max_slow_age_s` reste applicable.
- **ARB-16 — Échéance calculée (décision héritée, correspondance en annexe).** Calculer `expire_at = max(last_slow_frame_ts + lost_after_s, last_fast_frame_ts + fast_lost_after_s)` en omettant le terme Fast si `last_fast_frame_ts is None`; comparer directement `frame_ts >= expire_at`. L’échéance est recalculée à partir des champs stockés, sans état mutable dédié, et n’utilise pas `is_elapsed`. Pour les états non confirmés, la suppression et le garde-fou `unconfirmed_max_slow_gap_s` demeurent prioritaires. Appliquer la cohérence `lost_after_s <= fast_max_drift_s + fast_lost_after_s`.

### Journal des décisions et points ouverts

- **H-capture — hypothèse de travail :** Aucune source ne renvoie une image répétée avec un nouvel horodatage. Ce n’est pas vérifié pour dxcam. On l’accepte pour ne pas faire diverger le plan. À réexaminer si on observe un flou décalé ou figé avec dxcam. Un script de test dédié main_freeze.py, couvrant toutes les sources, permettra de la vérifier si besoin.

- **M1 — Temps métier (L1.1).** Tout le temps métier passe par `frame_ts`, l’horodatage de la frame d’origine. Les usages de `time.perf_counter()` pris au moment du traitement pour `last_seen_ts`/TTL (`tracker/registry.py`, `tracker/tracker.py` et `core/mask.py`) sont remplacés par `frame_ts`. `is_elapsed` ramène un écart négatif à 0 : la durée n’est pas écoulée (choix conservateur pour la confidentialité, flouter trop plutôt que pas assez). `is_elapsed` reste pure; les petits compteurs thread-safe injectés `negative_dt_total` et `missing_ts_total` sont lus/publiés par bench; aucun état global. Si un `frame_ts` requis est absent, Slow/tick/expiration registry ignorent l’opération sans mutation ni expiration, conservent les masques, incrémentent `missing_ts_total` et émettent un warning rate-limité. Exception documentée: `event_ts` lifecycle reste un `time.perf_counter()` diagnostique, hors temps métier; le revoir en L2.2.
- **M2 — Identité d’événement Fast (L2.2).** Dès L2.2, Fast transmet le `frame_id` de la frame traitée; `force_lost` et les événements `CONFIRMED`/`LOST` émis par Fast ont un vrai `event_frame_id`. Ce code est temporaire et supprimé en L5.
- **Reload à chaud.** Le chemin de reload dans `main.py` est désactivé en L1.1; l’appel de secours `FastTrackThread.maybe_reload()` persiste jusqu’à son commentaire en L1.2. La coordination, `FastTrackConfig` et le snapshot par cycle sont reportés à L8.2.
- **M3 — `event_ts` diagnostique (L1.1, revue L2.2).** Conserver provisoirement l’horodatage `time.perf_counter()` de l’événement lifecycle comme diagnostic, sans le faire passer pour un timestamp métier/capture. L’exception est documentée dans L1.1; réexaminer le champ et son contrat en L2.2.
- **M4 — `frame_ts` absent (L1.1).** Ne pas lever d’exception pour absence de `frame_ts` dans Slow/tick/expiration registry: sauter la mise à jour, laisser les masques et expirations inchangés, compter dans un `MissingTimestampCounter` instance-owned/thread-safe injecté et publier `missing_ts_total` depuis Tracker vers bench; warning rate-limité. Même instance réutilisée par Tracker et MaskRegistry.
- **Compteur retenu.** Compteur distinct `MissingTimestampCounter` plutôt que généraliser `NegativeDtCounter`: plus petit changement, sémantique explicite et même modèle d’injection/lecture thread-safe.
- **Points ouverts 2.x/3.x.** Les points 2.1 (`dt_cap`) et 2.2 (contraintes A8 et répartition des validations) sont arbitrés ci-dessous pour L1.2; 2.3 (correspondance des motifs `REMOVED`) reste attribué à L4.2; 3.C (plafond `matchTemplate`) à L7.1; 3.D (taille du ring) et 3.E (copies de frames) à L7.2. Le point 3.A (proposition d’un `Event` pour Slow en L3.1) reste une proposition non décidée. Le point 3.B est décidé : `CaptureThread.target_fps` est obligatoire et dérive de `runtime.capture.capture_fps` dès L1.2.
- **Journal L1.2 — décisions consolidées (2026-12-04; remplace les entrées L1.2 du 2026-12-03).** **A1 — validation/assemblage.** `CaptureConfig.validate(values: dict)` et `TrackerConfig.validate(values: dict)` sont des `classmethod` qui valident les valeurs brutes et retournent `list[str]`; leurs `__post_init__` appellent cette validation et lèvent `ValueError` pour une construction invalide isolée. `build_runtime_config(flat)` recueille d’abord les validations locales, puis les règles croisées C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s`, et lève une seule `ConfigError` agrégée avant de publier `RuntimeConfig`, dataclass frozen `{capture: CaptureConfig, tracker: TrackerConfig}`. `CaptureRuntime` est supprimé. **A2.** Refuser `bool` là où un entier est attendu (`screen_w/h`, `capture_fps`, index, etc.). **A3.** Le builder convertit `source_priority` en tuple; le champ est `tuple[str, ...]` et la validation de `capture/config.py` est adaptée en conséquence. **A4.** Les erreurs portent le chemin YAML réel (par ex. `masks.motion.dt_cap`, `capture.cv2.device_name`); une table unique « champ → chemin YAML → défaut éventuel » dans `config/config.py` fait autorité, y compris pour les clés tracker sous `tracker.*`, `masks.*` et `masks.motion.*`. **A5.** L’absence de défaut dans cette table rend la clé obligatoire. Les six clés A8 (`fast_max_drift_s`, `fast_lost_after_s`, `lost_after_s`, `dt_cap`, `capture_gap_s`, `max_slow_age_s`) et `screen.capture_fps` sont sans défaut; les autres clés capture conservent leurs défauts actuels, déplacés des `default_factory` vers cette table. Supprimer `from config import cfg` de `capture/config.py`. **A6.** `TrackerConfig` est `frozen` dès L1.2; convertir `weights_source_*` en tuples dans le builder, sans `object.__setattr__`. Aucune mutation après création n’a été constatée; `Tracker.reload_config` remplace la référence. **A7 — C1 stricte et contrôle des valeurs.** C1 et C6 ne sont pas couplés : selon les valeurs, C6 peut échouer à l’égalité permise par C1; ce comportement est accepté. `fast_lost_after_s > fast_max_drift_s`; le YAML fourni contient respectivement `1.2` et `0.5`, donc respecte strictement C1. Il contient aussi `max_slow_age_s: 0.5` (déjà présent; ne pas modifier le YAML). C1/C2/C3/C6 sont appliquées en L1.2; `dt_cap=0.35` reste inchangé et la règle provisoire `dt_cap >= capture_gap_s` est retirée en L7.1 à l’activation de C4. **A8 — appel résiduel.** Commenter l’appel `maybe_reload()` dans la boucle de `FastTrackThread` (environ ligne 187) en L1.2; par conséquent, ne pas décrire avant cela le reload comme entièrement gelé. Le reload déclenché par `main.py` est désactivé en L1.1, mais l’appel de secours interne à Fast subsiste jusqu’à ce commentaire; le reload coordonné et le snapshot par cycle ne seront réactivés qu’en L8.2. **A9.** `FastTrackConfig`, qui lit encore `cfg`, est hors du snapshot RuntimeConfig et n’est pas touchée en L1.2; la traiter explicitement en L8.2 avec les méthodes `maybe_reload` de Tracker et de FastTrackThread. **A10.** Ajouter `capture/tools/test_sources.py` au périmètre L1.2 et y construire la configuration par `build_runtime_config(cfg.flat).capture` plutôt que `CaptureConfig()`. `main_freeze.py` reste inchangé, mais figure dans les tests de démarrage à vérifier. **Décisions compatibles fusionnées de l’ancien journal.** `main.py` appelle le builder une seule fois sur la configuration aplatie et journalise l’erreur agrégée avant `SystemExit(1)`; `CaptureThread.target_fps` vient obligatoirement de `runtime.capture.capture_fps`; `SourceSelector.resolve(config: CaptureConfig)` exige un argument. Importer `CaptureConfig` localement dans le builder pour éviter le cycle avec `capture/__init__.py` (note non-arbitrage: ne pas « corriger » cet import local); annoter `RuntimeConfig` via `TYPE_CHECKING` si nécessaire. `wgc.window_name=None` est accepté si `wgc.target == "monitor"`. C4 (`dt_cap >= max_slow_age_s`) reste reportée à L7.1, où sa valeur doit être décidée/calibrée et testée en jeu; C5 (`fast_max_drift_s < unconfirmed_max_slow_gap_s`) et `unconfirmed_max_slow_gap_s=1.0` restent reportés à L4.2 avec ARB-14. `max_slow_age_s=0.5` est consommée en L4.1; `capture_gap_s=0.25`; les valeurs de départ sont `fast_max_drift_s=0.5`, `fast_lost_after_s=1.2`, `lost_after_s=1.2`, `dt_cap=0.35`. Les validations C1/C3/C6 sont locales à `TrackerConfig`; C2 et la contrainte provisoire sur `dt_cap` sont croisées et agrégées par le builder. **B1 — reliquats temporels (L1.2; L1.1 n’est pas rouvert).** Traiter en L1.2 les calculs temporels hors `is_elapsed` listés ici. Dans `tracker/tracker.py` lignes 138–142, remplacer le test brut de la dérive `fast_ts - last_slow_ts` au seuil par `is_elapsed` ou une logique cohérente avec C1 stricte (A7); compter les écarts négatifs via `NegativeDtCounter`. Dans `tracker/motion.py`, écrêter le `dt` de prédiction à `[0, dt_cap]`, sans extrapolation arrière (T2; commentaire corrigé). Dans `core/mask.py` lignes 161–179, expliciter et uniformiser les latences diagnostiques négatives : compter l’écart, conserver la valeur brute diagnostique et documenter le contrat, sans incidence sur la logique métier. **B2 — commentaire lifecycle (L1.2).** Dans `bench/lifecycle.py` lignes 43–45, remplacer la description erronée « epoch s » de `event_ts` par « horloge monotone, diagnostic uniquement »; ce champ n’est pas un temps métier. Ajouter ces quatre fichiers au périmètre L1.2.\*\*
- **Constat temporel antérieur réaffecté à L1.2 (B1).** Le point historique sur la dérive Fast (`tracker.py:142`) n’est plus une tâche L2.2 : L1.2 la traite via `is_elapsed` ou une logique cohérente avec C1 stricte (A7), compte les écarts négatifs et vérifie le cas frontière. L1.1 demeure appliqué/vérifié.
- **Constat à traiter en L7.1 — amortissement (2026-12-03).** Dans `motion.py:158` et `motion.py:171`, l’amortissement emploie `abs(dt)` sans plafonnement par `dt_cap`; corriger/calibrer ce comportement dans le lot qui modifie `motion`.

## 3. Ordre des lots

Chaque `Lx.y` est un commit autonome, l’application tourne à l’issue du commit et la validation visuelle est le critère de clôture. Les sous-lots sont ordonnés pour limiter les contrats temporaires. Tous les points sources gardent leurs identifiants originaux; le statut et la référence de code sont dans le registre de la section 4.

**Ordre d’exécution exact :** L1.1 → L1.2 → L1.3 → L2.0 → L2.1 → L2.2 → L3.1 → L4.1 (Slow/A1 en observation) → L5.1 (Fast proposeur / écrivain unique) → L4.2 (cycle lifecycle/drain intégral) → L6.1 → L7.1 → L7.2 → L8.1 → L8.2 → L8.3. L4 est donc volontairement livré en deux sous-lots autour de L5 afin d’éviter que les transitions lifecycle précèdent l’application Fast exclusivement par `main`; l’application tourne après chaque commit.

**Prochaines étapes :** après L1.2, L1.3 assainit la capture; viennent ensuite L2.0 (expiration, sans renommage) puis L2.1 (renommage des champs). Voir l’ordre d’exécution ci-dessus. La fiche n’énumère pas d’arbitrage ouvert propre à L2.1; L2.2 demeure le sous-lot ultérieur pour `event_frame_id`.

**Points ouverts/à suivre encore consignés au plan :** P09 demeure Non conforme/à faire et est affecté à L8.2 (après P07/L5), avec reconstruction coordonnée et snapshot cohérent par cycle; FastTrackConfig et les reloads de Tracker/Fast sont explicitement reportés à cette fiche. P05.2 est clos avec L1.1 : base de temps commune vérifiée sans réserve (cv2, dxcam, mss et wgc utilisent perf_counter(); frame_ts est transmis sans modification jusqu’à la sortie). La fiche L1.1 indique `core/mask.py` et `bench/bench.py` vérifiés; le commit 2 valide les changements latence négative de `core/mask.py` selon la déclaration utilisateur. `bench/bench.py` n’est pas dans les fichiers des deux commits L1.2; aucune nouvelle vérification de ce fichier n’est rapportée pour L1.2. Les statuts de validation runtime restent fondés sur les déclarations utilisateur, non rejouées indépendamment ici. Le risque de confidentialité des masques `LOST` non floutés reste OUVERT. Autres éléments explicitement ouverts ou différés dans le plan : point 2.3 (motifs REMOVED, L4.2), 3.A (proposition Event Slow, non décidée), 3.C (plafond `matchTemplate`, L7.1), 3.D (taille du ring) et 3.E (copies de frames, L7.2), P08.1 (Partiel/ouvert, décision notification après profilage), P02.2/P03.4 (Non vérifiables sans preuves runtime), P06 (Partiel), ainsi que P05.4/P08 et les lots L2–L8 encore à exécuter.

### L1 — Base de temps, RuntimeConfig complet et cohérence des paramètres

**Points rattachés :** P05.2, A5.1, A5.2, A5.3, A8, A8.1, W2-c, W2-d, D2, P05.7.1, P09 (contrat RuntimeConfig en L1; après désactivation du chemin main en L1.1 et commentaire de l’appel Fast en L1.2, reload coordonné et snapshot par cycle reportés à L8.2).

**Sous-lots / commits :**

- **L1.1** — P05.2, `core/timebase.py`, règles temporelles et audit complet; désactiver le chemin de reload depuis `main.py` jusqu’à L8.2. L’appel de secours `maybe_reload()` dans FastTrackThread subsiste jusqu’à son commentaire en L1.2.
- **L1.2** — Assembler les domaines dans `RuntimeConfig` frozen `{capture: CaptureConfig, tracker: TrackerConfig}` avec `build_runtime_config(flat)`; activer C1, C2, C3 et C6, garder `dt_cap=0.35` avec contrôle croisé provisoire `dt_cap >= capture_gap_s`, et utiliser `screen.capture_fps` comme source unique de cadence. `main.py` appelle le builder une fois et gère `ConfigError`; traiter aussi B1/B2 sans rouvrir L1.1. FastTrackConfig et les méthodes de reload restent hors snapshot jusqu’à L8.2.
- **L1.3 — Assainissement de la capture.** Définir dans `capture/base.py` le contrat `frame_ts` : « l’instant où l’image devient disponible pour le programme »; pour WGC, cet instant est l’arrivée au callback, horodatée avec `perf_counter()`; l’horodatage n’est pas déplacé. Centraliser dans `CaptureThread` une règle commune de validation shape/dtype/résolution et retirer les contrôles propres aux sources. Une image non conforme est écartée avant toute entrée dans le pipeline et fait passer le programme en `ERROR`, au démarrage comme en cours de partie. Chaque image mal formée incrémente le compteur existant `max_consecutive_errors` (seuil 30; arrêt à la 30e erreur consécutive, environ 0,5 s à 60 fps); limiter les journaux au premier écart puis à chaque changement de cause, sans limiter le comptage. Une règle commune évite les divergences; une image mal formée pourrait provoquer un flou au mauvais endroit, avec risque de confidentialité.

**Point différé hors lot :** remplacer le booléen d’erreur du callback WGC par un compteur. Ce point n’appartient pas à L1.3 et ne conditionne la clôture d’aucun lot.

**Périmètre / résultat :** Créer `core/timebase.py` avec `is_elapsed` et le compteur `negative_dt_total`; auditer exhaustivement les champs/horloges. L1.2 crée le `RuntimeConfig` simple dans `config/config.py` après agrégation des configurations capture/tracker; `build_runtime_config` collecte les contrôles croisés C2 et `dt_cap >= capture_gap_s`. `main.py` assure l’appel unique au builder et le branchement; les fichiers de configuration capture/tracker, le sélecteur et le thread de capture sont également au périmètre L1.2. Le chemin de reload `main.py` est désactivé en L1.1; l’appel résiduel Fast est commenté en L1.2; aucun reload coordonné ni snapshot complet par cycle n’est publié avant L8.2. Le builder et ses validations/refus sont réutilisés alors au démarrage et au reload. Appliquer strictement `fast_lost_after_s > fast_max_drift_s`; rendre le paramètre `CaptureThread.target_fps` obligatoire avec la valeur `screen.capture_fps: 120` et supprimer le défaut caché 120 du constructeur `CaptureThread`. Garder `dt_cap=0.35` sans changement et appliquer provisoirement `dt_cap >= capture_gap_s` dans `build_runtime_config`. Déclarer `tracker.lifecycle.max_slow_age_s = 0.5` (à calibrer) dès L1.2; elle sera consommée par le rejet Slow trop vieux en L4.1. Ne pas déclarer `unconfirmed_max_slow_gap_s` avant L4.2. Le point source D2 reste un identifiant de suivi distinct des arbitrages ARB-\*.
**Fichiers touchés (références du document source) :** pour L1.1, `tracker/registry.py`, `tracker/tracker.py`, `tracker/motion.py`, `bench/bench.py` (vérifié), `capture/base.py`, `core/timebase.py` et `core/mask.py` (vérifié). Statut L1.1 : vérifié sans réserve; voir le contrat de base de temps dans la fiche L1.1. Les reliquats B1/B2 relèvent de L1.2 sans rouvrir L1.1. Pour L1.2, voir la fiche dédiée et le journal unique. `config/config.yaml` ne change pas : `max_slow_age_s: 0.5` y est déjà présent.
**Dépendances :** P01/P03/W2-c/W2-d et configuration de capture déjà présentes; l’audit P05.2 précède toute règle/helper. `build_runtime_config(flat)` collecte les validations locales sur valeurs brutes, puis agrège C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s` avant de construire les objets. Les validations `classmethod validate(values) -> list[str]` sont aussi appelées par `__post_init__`, qui lève `ValueError` pour une construction isolée invalide; le builder produit une seule `ConfigError` agrégée. Aucun contrôle croisé ne doit être dupliqué ailleurs.
**Checklist visuelle (écran / sortie observable) :** Capture, attente et cadence demeurent cohérentes; l’écran reste sur le dernier buffer déjà flouté en absence de frame. Le temps métier, notamment `last_seen_ts`/TTL, utilise `frame_ts` de la frame d’origine; un écart négatif ramené à 0 n’expire pas le masque. Configuration valide : l’application démarre et continue; toute violation des contraintes activées en L1.2 (C1, C2, C3, C6 et règle provisoire `dt_cap >= capture_gap_s`) est collectée par le builder puis refusée par une seule `ConfigError`. L8.2 réutilisera le builder pour le reload coordonné. Vérifier les tests de démarrage, dont `main_freeze.py` sans le modifier.
**Risques / effets de bord :** respecter l’autorité de chaque configuration de domaine et sa validation locale; `build_runtime_config` réalise le mapping, l’assemblage et la collecte des violations croisées. Cela n’empêche pas les validations de chaque domaine d’être exécutées à la construction isolée. Un contrôle incomplet peut rejeter une configuration valide; pas de repli silencieux ni comparaison temporelle brute hors exception event_timeout_s. Vérifier la désactivation du reload main en L1.1 et le commentaire de l’appel Fast en L1.2; `negative_dt_total` ne doit dépendre d’aucun état global.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L1 capture / configuration

- **Contrat de source.** `GrabStatus` canonique : `OK`, `NO_NEW_FRAME`, `ERROR`, `CLOSED` (ne pas renommer `ERROR` en `TRANSIENT_ERROR`; ce dernier n’est pas le contrat source). `GrabResult` ne garantit `frame` et `captured_monotonic_ns` que pour `OK`; timestamp monotone au moment où l’image devient disponible pour le programme; pour WGC, horodatage à l’arrivée du callback. Chaque backend intercepte ses exceptions et retourne `ERROR`; fermeture terminale distincte. Les statuts de l’attente A3 (`FRAME`, `TIMEOUT`, `STOPPED`) sont un autre enum.
- **Sonde et tolérance.** Compter une capture seulement sur `OK`; `NO_NEW_FRAME` entraîne `sleep(0.005)` (5 ms; valeur par défaut à calibrer (RuntimeConfig)), sans avancer compteur ni erreur. `CLOSED` échoue/arrête immédiatement, sans nouvelle attente. `ERROR` incrémente le streak; `max_consecutive_errors = 30` (valeur par défaut à calibrer (RuntimeConfig); config injectée, validation `> 0`), arrêt à la trentième erreur consécutive avec `stop_reason=max_errors` et notification `STOPPED`; remise à zéro sur `OK`, inchangé sur `NO_NEW_FRAME`. Le thread de capture compte aussi les `NO_NEW_FRAME`, `ERROR`, `CLOSED`; un éventuel compteur succès ne compte que `OK`.
- **Nuances backend à respecter.** WGC associe frame, timestamp et séquence sous le même verrou et signale `CLOSED`. Pour les images répétées, voir H-capture. cv2/MSS peuvent rendre une image à chaque appel et surestimer le FPS; distinguer un flux fini arrivé à EOF d’une caméra live, sans ajouter mode fichier/`video_fps` sans contrat explicite. La whitelist actuelle est `("dxcam", "cv2", "mss", "wgc")`; aucun contrat GDI n’est établi ici. Le contrat et la centralisation du timestamp sont définis en L1.3; H-capture est l’hypothèse relative aux images répétées.
- **RuntimeConfig.** `config/config.py` assemble `CaptureConfig` + `TrackerConfig` depuis la configuration aplatie dans `build_runtime_config(flat)`; cette fonction réalise le mapping YAML→RuntimeConfig et collecte les contrôles croisés capture/tracker C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s` jusqu’à L7.1. Même builder et mêmes refus au démarrage et au reload coordonné futur; le reload déclenché par `main.py` est désactivé en L1.1, mais l’appel interne `FastTrackThread.maybe_reload()` n’est commenté qu’en L1.2. FastTrackConfig et les méthodes `maybe_reload` restent hors snapshot jusqu’à L8.2. `main.py` appelle le builder une fois au démarrage puis branche la configuration. `CaptureThread.target_fps` est obligatoire et dérive de `screen.capture_fps: 120` via `runtime.capture.capture_fps`, sans défaut caché dans le thread. Un `TrackerConfig` ou un `CaptureConfig` construit seul reste validé pour ses contraintes locales (tests/bench). `CaptureConfig` demeure l’autorité de ses clés; respecter les lots/formules A8.

### L2 — FrameContext et identité des événements

**Sous-lots / commits :**

- **L2.0** — Supprimer les valeurs de repli et choisir le champ d’autorité pour l’expiration selon la formule ARB-16; aucun renommage de champ dans ce lot.
- **L2.1** — Renommer les champs temporels pour expliciter leur base frame, après le choix fait en L2.0.
- **L2.2** — `event_frame_id: int` obligatoire final; mise à jour de tous les appels dans le même commit.

**Points rattachés :** I1, A9.1, A9.1a, A9.2, P05.7.5.

**Sous-lots / commits :**

- **L2.0** — Champ d’expiration faisant foi : timestamps frame d’ARB-16; supprimer les valeurs de repli, sans renommer de champ.
- **L2.1** — Renommage des champs temporels en `*_frame_ts`, FrameContext et A9 mécanique.
- **L2.2** — `event_frame_id: int` obligatoire final; mise à jour de tous les appels dans le même commit.

**Périmètre / résultat :** L2.0 fixe comme source d’expiration les timestamps frame de la formule ARB-16 (`last_slow_frame_ts` et, s’il existe, `last_fast_frame_ts`), supprime les valeurs de repli et ne renomme aucun champ. L2.1 renomme les champs temporels en noms `*_frame_ts`, dérive `last_seen_frame_ts`, introduit `last_fast_frame_ts` et `lost_since_frame_ts`, adapte TypedDict et `snap_wall_ts`. L2.2: ajouter event_frame_id: int obligatoire, sans nullable/sentinelle, modifier tous les appels emit_lifecycle/registry/transition dans le même commit et transmettre dès ce lot le `frame_id` traité par Fast; `force_lost` et les événements `CONFIRMED`/`LOST` émis par Fast reçoivent un vrai `event_frame_id`. Ce raccordement Fast est temporaire et sera supprimé en L5. Les événements hors cycle (purge au reload, arrêt) réutilisent le contexte de la dernière frame traitée.
**Fichiers touchés (références du document source) :** `core/mask.py`, `tracker/tracker.py`, `tracker/registry.py`, `bench/lifecycle.py`, `bench/bench.py`, `bench/frame_dumper.py`, `core/bank.py`.
**Dépendances :** L1.3; L2.0 précède L2.1 et L2.2; aucun sous-lot ne publie un contrat temporaire incomplet. L2.2 prépare L4 (tampon, dumper).
**Checklist visuelle (écran / sortie observable) :** Dans les records lifecycle affichés/JSONL, event_frame_id est toujours un entier et désigne la frame de l’événement; last_detected_frame_id reste distinct. À l’arrêt ou purge hors cycle, les événements restent liés à la dernière frame réelle, jamais un sentinel/null.
**Risques / effets de bord :** Le changement mécanique des champs exige recherche des lecteurs/écrivains et outils JSONL. Tous les appels emit_lifecycle adaptés en même commit, sinon rupture d’exécution; préserve source frame/dernière détection indépendamment.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L2 identité temporelle

- `frame_id` est monotone strictement croissant, incrémenté uniquement à la publication d’une frame valide `GrabStatus.OK`; `NO_NEW_FRAME`, erreurs et fermetures ne créent pas d’ID. L’attente main consomme le slot atomique `(frame_id, frame_ts, frame)` uniquement si l’ID est supérieur au dernier traité; timeout ne ticke pas.
- Propager explicitement `event_frame_id: int` de la Sonde/capture au Fast Path, Slow Path, événements lifecycle et Dumper. Il est non nullable dès L2.2, sans sentinelle et sans recalcul implicite à partir de `last_detected_frame_id`; adapter dans le même commit tous les `emit_lifecycle`, registry et `mask.transition`. Pour purge/reload/arrêt hors cycle, réutiliser l’ID de la dernière frame réellement traitée. `last_detected_frame_id` garde son sens distinct.

### L3 — Propagation de frame source et des signatures Slow

**Points rattachés :** A2, P05.3.10, P05.3.12–3.13.

**Sous-lots / commits :**

- **L3.1** — `SlowResult` figé, `source_frame_id: int`, phash de la frame analysée et mise à jour de tous les consommateurs, atomiquement.

**Périmètre / résultat :** L3.1 livre dataclass immuable SlowResult(seq, frame_id, frame_ts, frame, zones, done_ts) et `source_frame_id: int` obligatoire, égal à `event_frame_id` hors Slow. Le résultat porte l’identifiant source et tous ses consommateurs (tracker, associator, main, bench/records lifecycle et dumper) le propagent sans substitution par l’ID courant; recalculer phash sur la frame effectivement analysée. done_ts reste mesure bench, jamais temps métier.
**Fichiers touchés (références du document source) :** `threads/detect_thread.py`, `tracker/tracker.py`, `tracker/associator.py`, `main.py`, `bench/bench.py`, `bench/lifecycle.py`, `bench/frame_dumper.py`.
**Dépendances :** L2.2 (contrat final event_frame_id); transfert atomique existant A3; précède application Slow L4.
**Checklist visuelle (écran / sortie observable) :** Frame/id/temps, zones et phash affichés se rapportent à la même capture; résultat frais ou ancien attribuable à son ID réel, jamais ID courant substitué.
**Risques / effets de bord :** La politique de copies de frames est différée au lot L7.2 (point 3.E); frame source immuable. Une signature/empreinte de frame différente ou l’attribution de l’ID courant créerait association erronée.
**Proposition 3.A (non décidée) :** introduire un `Event` pour Slow en L3.1.

### L4 — Application Slow, lifecycle et tampon atomique — observation A1

**Points rattachés :** A4, A6.1, A6.2, A1/P05.3.15 (observation), P05.3.14, P05.3.11; ARB-15 (avancement de génération en L4.1), ARB-16, ARB-14, P05.3.6/.9, P05.7.6/.8, P5-9, P5-1…P5-9, P05.7.6a, P05.7.8a. L4.1 livre l’application Slow, l’observation A1 et l’avancement de génération; L4.2, après L5, livre les comportements lifecycle/expiration actifs et le drain atomique.

**Sous-lots / commits :**

- **L4.1** — A4/A6 et A1 en observation: application Slow, fraîcheur, monotonie, grâce, capture-frame time et avancement de `slow_generation` sur tout Slow frais, même vide (ARB-15); aucune activation de l’expiration ni des transitions lifecycle.
- **L4.2** — Après L5: `expire_at` et règles lifecycle actives (ARB-16/ARB-14), `REMOVED`, FIFO/drain atomique et compteurs associés.

**Périmètre / résultat :** L4.1 implémente la création Slow uniquement, A6 (fraîcheur, monotonie, grâce), le temps de capture et l’instrumentation A1 avec `a1_enforce=false`; tout résultat Slow frais, y compris vide, avance `slow_generation` (ARB-15), sans activer l’expiration ARB-16 ni les transitions lifecycle. Cette génération est consommée par L5 pour rejeter les Fast obsolètes. Après L5, L4.2 livre `expire_at` (ARB-16), le lifecycle `REMOVED`, la FIFO bornée et son drain atomique unique vers JSONL/Dumper, l’ordre et les transitions ARB-14, dans un ensemble cohérent. Chaque record utilise `event_frame_id` de L2.2. Vérifier frame skipping et compteurs canoniques.
**Fichiers touchés (références du document source) :** `tracker/registry.py`, `core/mask.py`, `tracker/models.py`, `tracker/tracker.py`, `threads/capture_thread.py`, `threads/detect_thread.py`, `bench/bench.py`, `bench/lifecycle.py`, `bench/frame_dumper.py`, `threads/send_thread.py`, `main.py`, `bench/jsonl_writer.py`.
**Dépendances :** L1-L3. L4.1 (application Slow, A4/A6 et A1 en observation) précède L5; la génération Slow livrée en L4.1 est consommée par L5 pour rejeter les propositions Fast obsolètes. L4.2 suit L5, car les transitions/rapports lifecycle sont appliqués par `main` seul. L2.2 est obligatoire avant les événements; L4 complet précède L6 strict.
**Checklist visuelle (écran / sortie observable) :** En L4.1, vérifier le rejet/comptage Slow périmé avec `max_slow_age_s=0.5` (valeur initiale à calibrer), la monotonie et le suivi A1 en observation, sans voile ni changement de cycle lifecycle; tout résultat Slow frais, même vide, avance `slow_generation` sans perte immédiate. En L4.2, vérifier expiration conforme, transitions/REMOVED et drain FIFO sans perte silencieuse; la frame lifecycle du dumper correspond à `event_frame_id`. Le gel/reprise reste observé sans activer le flou avant L6.
**Tâches correspondantes :** L4.1 consomme le seuil déclaré dès L1.2 pour le rejet Slow trop vieux; tester la frontière du seuil et le compteur de rejet, sans déplacer sa déclaration. L4.2 déclare `unconfirmed_max_slow_gap_s=1.0` (à calibrer) et active C5 avec ARB-14.
**Risques / effets de bord :** L4.1 évite délibérément l’activation du flou et des transitions; surveiller les faux positifs de gel. L4.2 comporte les changements actifs de cycle de vie après mise en place de l’écrivain unique Fast/main; un drain concurrent ou second lecteur répartit les événements. FIFO pleine: drop compté dans `events_dropped_total`; jamais de mutation du registry hors `main`.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L4 lifecycle et tampon d’événements

- **Nomenclature normative cible :** enum `LifecycleEvent` exactement six valeurs `CREATED`, `DETECTED`, `CONFIRMED`, `LOST`, `REVIVE`, `REMOVED` (et non les six noms supposés `UPDATED/SUSPECT/RECOVERED`; les noms source exacts prévalent). `REMOVED` est un événement, jamais un `MaskState`. Toute suppression émet un seul `REMOVED`, avec un motif correspondant à une et une seule des quatre causes sémantiques explicites : TTL d’un état non confirmé, garde-fou `unconfirmed_max_slow_gap_s`, purge d’un `LOST` expiré, éviction de capacité/priorité. La correspondance exacte de ces motifs est différée au lot L4.2 (point 2.3); ne pas figer de chaînes littérales avant ce lot. `manual_reset` et `superseded_merge` ne sont pas des raisons prescrites par la source. Ne pas conserver `EXPIRED`/`EVICTED` comme événements séparés.
- **Ordre et tampon.** Conserver l’ordre déterministe d’émission des transitions pour un masque dans un tick (ex. `CREATED` puis `CONFIRMED` si confirmation immédiate). Remplacer l’indexation par `mask_id` par une FIFO bornée `max_events = 1024` (valeur par défaut à calibrer (RuntimeConfig)), protégée par `_probe_lock`; au-delà, drop explicite et incrément de `events_dropped_total`. `drain()` est l’unique vidage atomique; le même lot drainé est transmis au JSONL et au Dumper, sans second lecteur/drain. `snapshot_events() -> None` quand vide; alors `push_events()` n’écrit rien et ne crée aucun fichier vide.
- **Règles lifecycle conservées par ARB-14.** Slow accepté seul retire `fast_suspect`; Fast ne confirme/réactive jamais; états `PENDING`, `TENTATIVE`, `CONFIRMED`, `LOST` et `REMOVED` événement restent distincts. `PENDING` jamais flouté; seule détection Slow atteint `confirm_after`; `fast_lost_report` suspecte les états non confirmés sans les faire passer `LOST`, mais un confirmé passe `LOST`. Une montée d’état remet à zéro streak/miss Fast sans effacer les compteurs Slow/bench.

### L5 — Fast proposeur; main seul écrivain du registry

**Points rattachés :** A10, A7, P07, P05.3.3–3.4, A7/P07a.

**Sous-lots / commits :**

- **L5.1** — Un commit complet fusionnant A10+A7+P07: FastResult/fast_lost_report proposeur, application main, générations et snapshot isolé.

**Périmètre / résultat :** Fusionner A10, A7 et P07: Fast calcule/propose FastResult et `fast_lost_report`; `main` seul applique au registry. Fast consomme la génération globale `slow_generation` fournie par L4.1, y compris après un résultat Slow vide; les résultats Fast d’une génération antérieure sont rejetés. Snapshot Fast immuable/détaché, payload typé, retrait du registry du worker et de `force_lost` direct. `fast_lost_report` a au plus une frame de retard conformément à la décision.
**Fichiers touchés (références du document source) :** `threads/fast_track_thread.py`, `tracker/tracker.py`, `tracker/registry.py`, `core/mask.py`, `main.py`, `tracker/models.py`.
**Dépendances :** L2-L4.1 (frame IDs, Slow generation et observation); contrat SlowResult L3. ARB-14 et drain sont finalisés en L4.2 après L5.
**Checklist visuelle (écran / sortie observable) :** Après Slow, le tour accepte/rejette le résultat Fast selon génération; un rapport de perte modifie l’état au plus au cycle suivant. Fast ne confirme, ne réactive et ne lève pas fast_suspect; les masques `LOST` non floutés constituent un risque de confidentialité OUVERT. Toutes mutations visibles sont exécutées par main.
**Risques / effets de bord :** Priorité et rejet de rapport (âge, génération, grâce, déjà LOST/supprimé) critiques. Pour le seul cas d’un événement Fast perdu par l’accumulateur FAST_LOST_REPORT/UPDATED, le retard non négatif maîtrise le risque associé à la prolongation du masque. Cette garantie ne couvre pas les masques `LOST` non floutés : ce risque de confidentialité reste OUVERT. Pas de registry partagé mutable.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L5 concurrence et écrivain unique

- Fast est un proposeur : résultat typé, vue snapshot immuable/détachée (copier notamment `template`; pas de mutation imbriquée par le worker), rapports `fast_lost_report` inclus. `registry` est absent du worker Fast; `main` est l’unique écrivain des masques/registry et applique les résultats selon génération, ordre Slow/Fast et gardes. Conserver la priorité `FAST_LOST_REPORT` dans l’accumulateur jusqu’à lecture main même si un `UPDATED` survient ensuite; un résultat pour un masque purgé est ignoré.
- Séparer les verrous Fast et Slow : aucun chemin ne garde un verrou d’un worker en attendant l’autre; pas de cycle d’acquisition croisée. Le verrou critique protège uniquement le transfert/snapshot mutable nécessaire et la cohérence des états; aucune I/O, attente, `vcam.send()`, traitement OCR/NCC ni copie lourde d’image sous verrou. Capture publie un slot atomique (frame/id/timestamp), puis les consommateurs travaillent hors verrou sur une référence immuable (`writeable=False`). Vérifier la contention par test concurrent; ne pas optimiser la sémantique des compteurs avant profilage.
- **RuntimeConfig/P09.** Le chemin de reload `main.py` est désactivé en L1.1, l’appel de secours FastTrackThread est commenté en L1.2, et aucun snapshot de config par cycle n’est publié en L1. En L8.2, lors de la réactivation coordonnée, utiliser le snapshot dans `_build_params`, Tracker/Registry/Associator et Fast pour tout le cycle; quand la version change, reconstruire les objets détenteurs de manière coordonnée avant publication, avec writer unique. Les paramètres « nouveaux masques seulement » ne modifient pas rétroactivement les masques existants. Validation post-agrégation identique au démarrage et au reload réactivé (cf. L1).

### L6 — Flou de sûreté au timeout Slow et activation stricte

**Points rattachés :** A1/P05.3.15.

**Sous-lots / commits :**

- **L6.1** — Basculer a1_enforce=true après observation et contrôles de sûreté.

**Périmètre / résultat :** Après validation visuelle du mode observation en L4 et de la hiérarchie Fast en L5, activer a1_enforce=true. Timeout sans callback ne vieillit pas l’état; à reprise, plein écran flouté dès première nouvelle frame jusqu’au premier résultat Slow frais avec frame_ts >= timestamp de cette frame. Capture morte sans notification demeure un risque disponibilité connu.
**Fichiers touchés (références du document source) :** `main.py`, `threads/send_thread.py`, `tracker/tracker.py`.
**Dépendances :** L4 observation; L5; contrat ARB-15 résultat Slow vide; écran et résultat Slow alimentés depuis L3.
**Checklist visuelle (écran / sortie observable) :** À gel, dernière image déjà floutée maintenue; à la première image reprise, flou plein écran; seule arrivée de Slow frais retire ce voile; aucune frame figée tardive ou sortie nette intermédiaire.
**Risques / effets de bord :** Impact visible: écran intégralement flou jusqu’au Slow frais. Risque de faux négatifs si fraîcheur incorrecte; ne pas substituer capture_gap_s à détecteur de gel.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L7 géométrie P3/P4

- **Vérité et ancres.** L’ancre Slow (`last_detected_rect`) reste vérité persistée. Position Fast n’est admissible que si l’ancre Fast appartient à la génération Slow globale courante; après un Slow, l’ancre est Slow. Taille de l’ancre toujours Slow; extrapolation jamais rétrécissante. Zone morte comparée à l’ancre Slow, jamais à `display_rect`. `display_rect` est une projection dérivée du tick; il ne rétroagit jamais sur l’état.
- **Ordre mathématique strict dans le tick :** `projection → croissance suspecte → cap → floor → clamp écran`. Projeter l’ancre en flottants; conserver une taille au moins celle de l’ancre. La croissance suit la formule `suspect_growth_k × max(|v|, |v_f|) × dt`, vitesse Fast `v_f` figée à l’entrée en suspicion; sa valeur aberrante ne déplace pas le masque (centre suit `vx/vy` Slow). Le plafond ne limite que la croissance : taille finale bornée par `max(projetée, ancre × suspect_max_scale)`, donc projection non rognée. Appliquer ensuite `min_mask_size = 10` (floor tracker/masque; valeur par défaut à calibrer (RuntimeConfig)); les planchers détecteur restent `min_width = 30`, `min_height = 10` (valeurs par défaut à calibrer (RuntimeConfig)). Enfin clamp écran : décaler puis rogner, aucun x/y négatif ni débordement; coordonnées négatives/hors-cadre sont conservées jusqu’à cette étape finale, non clampées avant croissance/floor.
- **Valeurs de référence à adapter/calibrer :** `suspect_max_scale = 2.0`, gain `suspect_growth_k`, `dt_cap = 0.35` actuellement; valeur à décider/calibrer en L7.1 avant activation de C4; seuls les paramètres explicitement dits calibrables le restent. Arrondi flottant unique vers l’extérieur à la fin (floor x0/y0, ceil x1/y1). Garde-fous : croissance/plafond ne peuvent écraser mutuellement boîte projetée et ancre; dimensions non dégénérées après clamp; compteur `motion_size_capped_total`, `motion_size_floor_total`. Désactiver le bypass NCC sur masque suspect (ARB-12) : appeler `matchTemplate` pour chaque masque suspect à chaque tick.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L7 ring et Dumper

- `FrameDumperConfig` : `ring_duration_s = 3.0`, `ring_max_frames` (taille à arbitrer au lot L7.2, point 3.D), `queue_maxsize = 256`, `tail_frames >= 0`, `shutdown_drain_timeout_s = 2.0` (valeurs par défaut à calibrer (RuntimeConfig/configuration dumper)); valider les seuls champs propres au dumper ici. La contrainte croisée `queue_maxsize >= ring_max_frames` est validée après agrégation par le validateur de configuration dumper à définir dans son lot; elle ne relève pas du `RuntimeConfig` L1.2, limité aux configurations capture et tracker. Le ring évince selon timestamps de capture et `is_elapsed(cur_frame_ts, frame_ts, ring_duration_s)`, avec plafond mémoire dur. La politique de copies de frames est différée au lot L7.2 (point 3.E).
- L’événement demande la frame exactement `event_frame_id`; si déjà évincée, émettre warning et incrémenter `ring_miss_total`, jamais substituer la dernière frame. Pre-roll/post-roll sélectionnent les frames dans leur fenêtre et une requête future reste en attente jusqu’à l’arrivée de sa frame cible; elle expire après `ring_duration_s` si la cible n’arrive pas. Dédupliquer les tails chevauchants via `_seen`; purger les ID strictement inférieurs au plus ancien `frame_id` encore présent dans le ring.
- Arrêt : drain borné à `shutdown_drain_timeout_s`; traiter explicitement l’échec du `queue.put` de sentinelle quand la file est pleine (signaler, vider/fermer ou chemin de repli et libérer le worker) sans blocage ni deadlock; jamais supposer la place disponible.

### L7 — Géométrie P3/P4 et dumper temporel

**Points rattachés :** P3/P4, P3/P4 calibration, P05.3.7–3.8, P05.7.2, P05.7.3, P05.7.4, P05.7.7.

**Sous-lots / commits :**

- **L7.1** — Géométrie/ancres P3/P4 et recalibrage dépendant.
- **L7.2** — Dumper: référence immuable, ring temporel, association/tail, saturation et arrêt borné.

**Périmètre / résultat :** Construire ancres Slow/Fast et display_rect selon ordre P3/P4; recalibrer fast_tentative_min_matches après géométrie. Dumper: partage référence immuable, FrameDumperConfig/ring temporel, sélection event_frame_id, tail future/dédoublonnage borné, ring_miss_total, arrêt borné shutdown_drain_timeout_s et drops writer comptés. Confirmer LOST/REMOVED dans dumper uniquement par event_frame_id.
**Fichiers touchés (références du document source) :** `core/mask.py`, `tracker/motion.py`, `tracker/associator.py`, `config/config.yaml`, `capture/selector.py`, `threads/capture_thread.py`, `bench/frame_dumper.py`, `bench/jsonl*writer.py`.
**Dépendances :** L1 timebase; L2 event_frame_id; L4 tampon lifecycle/REMOVED; L5 Fast snapshot; L3 signatures/frames.
**Checklist visuelle (écran / sortie observable) :** Overlay suit une géométrie d’affichage contenue et stable sans réduire l’ancre Slow; événement LOST/REMOVED sauvegarde la frame exacte, miss signalé plutôt que substitué par dernière image; tail futurs se résolvent à l’arrivée sans doublon; arrêt dumper se termine dans délai configuré.
**Risques / effets de bord :** Risque charge mémoire et dérive de géométrie; capacité ring/queue et tail bornées. La copie du dumper ne doit pas contourner l’immuabilité. Calibrage, valeurs de croissance et seuil restent à mesurer comme indiqué par la source.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L8 ressources et recette

- **Ressources longues sessions.** Borne dure sur ring, FIFO lifecycle, files writer et tails; pas de frame dupliquée dans `_seen` au-delà de la fenêtre du ring. Les trois buffers de sortie `(height, width, 3) uint8` ont chacun un propriétaire exclusif (écriture/prêt/envoi); worker ne rend le buffer qu’après le retour `vcam.send()`. Vérifier la rétention PyVirtualCam/OBS avant recyclage. Éviter copies plein-frame hors pipeline explicite, copies lourdes ou I/O sous locks, fuite de handles/backend et références de frame conservées au-delà des queues bornées. Suivre les allocations CPU et GPU, libérer ressources de capture/détection à l’arrêt et borner templates/cache/queues pour éviter la croissance mémoire sur longues sessions. Surveiller les compteurs de drops, ring miss, stale, `negative_dt_total`, CPU/latence/allocation; aucun gain de performance n’est présumé.
- **Pièges connus à ne pas réintroduire :** pas de `event_frame_id=None` transitoire ni d’ID recalculé; pas de registry mutable dans Fast; pas de drain distinct JSONL/Dumper; pas de fichier vide sur snapshot vide; pas de frame courante substituée à un ring miss; pas de bypass NCC sur suspicion; pas d’optimisation verrou/polling avant profilage.
- **Matrice de tests unitaires/intégration obligatoire (P05.5, P05.7 et recettes lots) :** (1) capture `OK`/`NO_NEW_FRAME`/`ERROR`/`CLOSED`, monotonie des IDs et frame/timestamp seulement sur `OK`; 5 ms sur no-new, arrêt terminal CLOSED, streak 30 (valeur par défaut à calibrer (RuntimeConfig)) remis à zéro par OK et non par no-new; (2) événements même tick conservant leur ordre (dont CREATED→CONFIRMED), FIFO à 1024 (valeur par défaut à calibrer (RuntimeConfig)) saturée et `events_dropped_total`, drain vide sans fichier, lot byte-for-byte/identique en JSONL et Dumper; (3) événement dont frame est présente, déjà évincée, future (résolue à l’arrivée), jamais arrivée (expiration), tails chevauchantes sans doublon et purge `_seen`; (4) saturation queue + échec sentinelle shutdown, arrêt dans 2 s (valeur par défaut à calibrer (RuntimeConfig/configuration dumper)) sans thread bloqué; (5) contention Fast/Slow et reload concurrent : pas de deadlock, pas de mutation worker, snapshots cohérents, résultat Fast d’ancienne génération rejeté; (6) géométrie séquence exacte aux bords écran, rectangles à coordonnées négatives, dépassement et petite boîte, assertions d’ordre projection/croissance/cap/floor/clamp, jamais boîte dégénérée; (7) `queue_maxsize < ring_max_frames` rejeté par le validateur dumper et égalité acceptée; (8) send artificiellement lent : buffer en cours stable jusqu’au retour de send; (9) P01 : accès `Config.version` propriété entière, changements chauds/froids seuls/mixtes, YAML invalide sans remplacement de config active ni boucle d’alerte, et version incrémentée seulement si clé chaude change; (10) P02 : modifier chacun des quatre seuils `white_gray_threshold=210`, `sobel_threshold=40`, `saturation_variance_threshold=10000`, `total_variance_threshold=28500` (valeurs par défaut à calibrer (RuntimeConfig)) agit à son point d’application, sans bloc HSV/paramètres orphelins, à valider sur images; (11) P03 : whitelist canonique `("dxcam", "cv2", "mss", "wgc")`, `capture_fps > 0`, règles WGC conditionnelles `monitor_index >= 0` / nom window non vide, et choix maintenu `target=monitor`, `window_name=Player`; (12) P04 : création `confirm_after<=1` directement CONFIRMED avec ordre `CREATED→CONFIRMED`, sinon PENDING non flouté, confirmation Slow-only, first-frame/privacy, `is_blurrable`, et propagation cohérente Bank/bench/JSONL.

### L8 — Performance, buffers de sortie et recette finale

**Points rattachés :** P06, P08, P08.1, P09, P05.4, P02.2, P03.4.

**Sous-lots / commits :**

- **L8.1** — Pool triple P06 et propriété de buffer.
- **L8.2** — Après P07, réactivation du reload à chaud et reconstruction coordonnée des objets détenteurs de RuntimeConfig; le contrat RuntimeConfig est établi en L1 et le snapshot par cycle est livré ici.
- **L8.3** — P08/P08.1, compteurs et recettes runtime/non-régression.

**Périmètre / résultat :** Terminer P06: pool triple, propriété exclusive jusqu’au retour send et arrêt/drop. Le reload appelé depuis `main.py` est désactivé en L1.1, l’appel de secours dans FastTrackThread est commenté en L1.2, et aucun snapshot de configuration par cycle n’est publié en L1. Pour L8.2, réactiver et coordonner le reload après P07 et reconstruire les objets détenteurs, avec publication du snapshot cohérent par cycle (P09). Mesurer P08/P08.1 après P05-P07, sans prétendre à un gain préalable; faire les recettes runtime/images qui rendent vérifiables P02.2 et P03.4. Vérifier l’ensemble des compteurs P05.4.
**Fichiers touchés (références du document source) :** `detection/mask.py`, `capture/selector.py`, `capture/config.py`, `bench/bench.py`, `tracker/motion.py`, `threads/send_thread.py`, `threads/detect_thread.py`, `detection/detect.py`, `config/config.py`, `tracker/tracker.py`, `threads/fast_track_thread.py`, `main.py`, `core/blur.py`, `tracker/models.py`.
**Dépendances :** RuntimeConfig complète et validations de L1; chemin de reload main désactivé en L1.1 et appel Fast commenté en L1.2; reload/snapshot par cycle réactivés et coordonnés en L8.2; L4-L7 intégrés; P07/L5 préalable à la reconstruction coordonnée (P09); P06 positionné ici par ARB-8.
**Checklist visuelle (écran / sortie observable) :** Sous send artificiellement lent, image du buffer en cours reste stable; détection/associations/états/frame floutée cohérents dans un scénario de test, contrôle visuel; aucun cycle config hybride pendant reload; profilage et recette s’exécutent sur scènes spécifiées.
**Risques / effets de bord :** Le pool triple consomme mémoire additionnelle et doit respecter la rétention PyVirtualCam/OBS. Ne pas optimiser sans profil. Les statuts Non vérifiable de P02.2/P03.4 ne changent qu’après preuve runtime explicitement observée.

## Fiches de sous-lots (un commit par fiche)

Pour chacun, la checklist visuelle est le critère de clôture; chaque commit doit laisser l’application exécutable selon ARB-1. Les fichiers cités sont les modules/fichiers du source, complétés uniquement par `core/timebase.py` explicitement demandé.

### L1.1

**Statut :** vérifié, sans réserve. L1.1 — Base de temps commune : vérifiée. Les quatre sources (cv2, dxcam, mss, wgc) horodatent avec `perf_counter()`, et `frame_ts` est transmis sans modification de la capture jusqu’à la sortie. Pourquoi : il faut une seule horloge pour que tous les calculs d’écart de temps (`dt`) aient un sens. Le point P05.2/L1.1 est clos. `core/mask.py` et `bench/bench.py` sont vérifiés; les reliquats B1/B2 relèvent de L1.2 et ne rouvrent pas L1.1.

**Points :** P05.2, A5.1, A5.2, A5.3.
**Fichiers :** tracker/registry.py, tracker/tracker.py, tracker/motion.py, bench/bench.py (vérifié), core/timebase.py, main.py, core/mask.py (vérifié).
**Dépendances :** P01/P03/W2 validés; inventaire total préalable.
**Contrat :** Tout le temps métier passe par `frame_ts` de la capture (contrat commun défini en L1.3); les écarts négatifs ne font pas expirer un masque. Si `frame_ts` manque dans Slow/tick/expiration registry, l’opération est ignorée sans mutation ni expiration, `missing_ts_total` est incrémenté et un warning rate-limité est émis. `event_ts` lifecycle reste un diagnostic monotone, hors temps métier (renvoi L2.2). Le détail complet des compteurs et de la politique reload est conservé dans le journal L1.2.
**Checklist visuelle :** Capture sans frame: sortie inchangée; expirations temporelles visibles suivent `frame_ts`, `is_elapsed` et le compteur d’écarts négatifs. Absence de `frame_ts` dans Slow/tick/registry: aucune exception, aucun changement ni expiration des masques; `missing_ts_total` augmente et un warning rate-limité est émis.
**Risques / effets :** Le risque d’horloge mixte est traité par L1.1; `event_timeout_s` et `event_ts` lifecycle sont des exceptions documentées. Revoir le contrat diagnostique `event_ts` en L2.2.

### L1.2

**Points :** A1–A10, B1, B2, T1, T2, W2-c, W2-d, D2, P05.7.1.
**Statut : TERMINÉ — livré en deux commits testés et validés par l’utilisateur (déclaration du 2026-12-04).**

**Commit 1 — snapshot config/reload, arbitrages A1–A10.** Fichiers : `config/config.py`, `tracker/models.py`, `capture/config.py`, `capture/selector.py`, `threads/capture_thread.py`, `main.py`, `threads/fast_track_thread.py`, `capture/tools/test_sources.py`. `main_freeze.py` a été vérifié non modifié. A1 : validation agrégée en une `ConfigError`, méthodes `validate` classmethod, règles croisées C2 et `dt_cap >= capture_gap_s`. A2 : `bool` refusé pour les entiers. A3 : `source_priority` convertie en tuple par le builder. A4 : table unique champ → chemin YAML → défaut. A5 : les clés sans défaut sont obligatoires (les six clés A8 et `screen.capture_fps`). A6 : `TrackerConfig` frozen. A7 : C1 stricte (`>`). A8 : appel de secours `maybe_reload()` Fast commenté. A9 : `FastTrackConfig` explicitement reportée à L8.2. A10 : `capture/tools/test_sources.py` construit la configuration avec `build_runtime_config(cfg.flat).capture`.

**Commit 2 — alignement temporel B1, B2, T1, T2.** Fichiers : `tracker/tracker.py`, `tracker/motion.py`, `core/mask.py`, `bench/lifecycle.py`. T1 : un Fast à dérive négative, donc antérieur au dernier Slow, est rejeté et compté; auparavant `max(0, drift)` l’acceptait. T2 : le `dt` de prédiction est écrêté à `[0, dt_cap]`, sans extrapolation arrière; commentaire corrigé. `core/mask.py` compte les latences négatives tout en conservant la valeur brute. B2 : commentaire de `bench/lifecycle.py` précise l’horloge monotone `perf_counter` comme diagnostique. Le chemin du module motion est `tracker/motion.py` (et non `core/motion.py`). Les calculs temporels de L1.2 et des lots précédents sont considérés alignés. C1 et C6 ne sont pas couplés : C6 peut échouer à l’égalité de C1 selon les valeurs, comportement accepté.

**Surveillance en session réelle :** suivre le taux de Fast rejetés (T1) et les compteurs de latences négatives de mask.

`config/config.yaml` n’est pas modifié : `tracker.lifecycle.max_slow_age_s: 0.5` y est déjà présent. `capture/__init__.py` n’est pas modifié.
**Dépendances :** L1.1; la configuration aplatie `cfg.flat` est assemblée une fois au démarrage par `build_runtime_config`. Le chemin de reload depuis `main.py` a été désactivé en L1.1 et l’appel résiduel Fast a été commenté au commit 1 L1.2. `FastTrackConfig` et les méthodes `maybe_reload` ne sont pas intégrées au snapshot L1.2; elles sont reportées à L8.2.
**Contrat :** `RuntimeConfig` est une dataclass frozen simple `{capture: CaptureConfig, tracker: TrackerConfig}`; elle n’introduit pas de troisième objet runtime. `CaptureRuntime` est supprimé. `target_fps` n’est pas une source séparée : `CaptureThread` reçoit obligatoirement `runtime.capture.capture_fps`, issu uniquement de `screen.capture_fps`. `CaptureConfig.validate(values: dict)` et `TrackerConfig.validate(values: dict)` sont des classmethods sur dicts de valeurs brutes qui retournent `list[str]`; leurs `__post_init__` appellent validate et lèvent `ValueError`. `build_runtime_config(flat)` exécute les validations locales, puis C2 (`tracker.lifecycle.max_slow_age_s > capture.capture_gap_s`) et `dt_cap >= capture_gap_s`; il lève une seule `ConfigError` agrégée. Dans `config/config.py`, une table unique associe chaque champ à son chemin YAML et à son défaut éventuel, y compris les clés tracker sous `tracker.*`, `masks.*` et `masks.motion.*`; les messages d’erreur utilisent le chemin YAML complet. Toute clé sans défaut dans cette table est obligatoire. Les six clés A8 (`fast_max_drift_s`, `fast_lost_after_s`, `lost_after_s`, `dt_cap`, `capture_gap_s`, `max_slow_age_s`) et `screen.capture_fps` sont sans défaut; les autres clés capture conservent leurs défauts actuels, déplacés des `default_factory` vers la table. `source_priority` est convertie en tuple dans le builder, son type est `tuple[str, ...]` et sa validation est adaptée; refuser `bool` là où un entier est attendu (`screen_w/h`, `capture_fps`, index, etc.). `TrackerConfig` est frozen; les conversions de `weights_source_*` en tuples ont lieu dans le builder, jamais par `object.__setattr__`. Aucune mutation post-création n’a été constatée; `Tracker.reload_config` remplace la référence. Le YAML fourni respecte C1 strictement (`fast_lost_after_s=1.2 > fast_max_drift_s=0.5`) et contient déjà `max_slow_age_s=0.5`. C1/C2/C3/C6 sont activées en L1.2; C4 demeure reportée à L7.1 et C5 à L4.2.

**Import et cycle (note non-arbitrage) :** importer `CaptureConfig` localement dans `build_runtime_config` afin d’éviter le cycle avec `capture/__init__.py`; ne pas « corriger » ce choix. L’annotation de `RuntimeConfig` peut utiliser `from __future__ import annotations` et `if TYPE_CHECKING:`. `capture/__init__.py` ne fait pas partie des fichiers modifiés.

**Sélecteur et tests :** `SourceSelector.resolve(config: CaptureConfig)` exige son paramètre; `capture/tools/test_sources.py` utilise `build_runtime_config(cfg.flat).capture` au lieu de `CaptureConfig()`. `main_freeze.py` n’est pas modifié mais les tests de démarrage doivent vérifier ce chemin également.
**Checklist visuelle / vérifications :** exécutée, testée et validée par l’utilisateur pour les deux commits L1.2 (déclaration du 2026-12-04). La checklist portait sur démarrage et agrégation `ConfigError` avec chemins YAML, C1 stricte et règles de configuration, refus des bools pour les entiers, tuple `source_priority`, valeurs par défaut/obligatoires, circulation de `capture_fps`, T1/T2/B1 (dérive Fast négative rejetée et comptée; dt prédit clampé sans extrapolation arrière), compteurs de latences négatives avec valeur brute conservée dans `core/mask.py`, commentaire monotone diagnostique de `event_ts`, les fichiers des deux commits et `main_freeze.py` vérifié non modifié. `main_freeze.py` n’a pas été modifié.
**Risques / effets :** les imports globaux de capture peuvent charger les backends trop tôt ou créer un cycle; respecter l’import local et les annotations TYPE_CHECKING. La table unique évite des chemins d’erreur et valeurs par défaut dupliqués. Le chemin `main.py` de reload est déjà désactivé, mais le chemin de secours Fast subsiste jusqu’au commentaire en L1.2; ne pas qualifier le reload de complètement gelé avant cette étape. Aucun snapshot cohérent par cycle n’est livré avant L8.2.

### L2.1

**Points :** I1, A9.1, A9.1a, A9.2.
**Fichiers :** core/mask.py, tracker/registry.py, tracker/tracker.py, bench/lifecycle.py, bench/bench.py, core/bank.py.
**Dépendances :** L1; audit des lecteurs et écrivains.
**Checklist visuelle :** Lifecycle affiche temps nommés par sens; snap_wall_ts est mural, temps frame monotones.
**Risques / effets :** Changement de schéma aval et risque de lecteur JSONL obsolète.

### L2.2

**Points :** P05.7.5.
**Fichiers :** bench/lifecycle.py, bench/bench.py, bench/frame_dumper.py, tracker/registry.py, core/mask.py, main.py, threads/fast_track_thread.py.
**Dépendances :** L2.1; contrat définitif sans nullable; inclure tous les appels emit_lifecycle dans ce commit. Le frame_id Fast assure temporairement l’ID des événements `force_lost`, `CONFIRMED` et `LOST`; suppression de ce raccordement temporaire en L5.
**Checklist visuelle :** Chaque record a un event_frame_id entier exact, y compris événements hors cycle basés sur dernière frame traitée; les événements Fast utilisent le frame_id réellement traité; jamais sentinel. Réexaminer le contrat de `event_ts` lifecycle: la valeur actuelle `time.perf_counter()` est conservée provisoirement comme diagnostic, et ne doit pas être interprétée comme temps métier/capture.
**Tâches correspondantes :** Le traitement de la dérive Fast et sa comparaison au seuil sont attribués à L1.2 (B1), avec cohérence C1 stricte (A7); L2.2 conserve l’identité `event_frame_id` et la révision documentaire de `event_ts`.
**Risques / effets :** Signature interrompue si un appel reste ancien; l’ID événement reste distinct de la provenance de détection traitée en L3.1; le code Fast temporaire doit être supprimé en L5.

### L3.1

**Points :** A2, P05.3.10, P05.3.12–3.13.
**Fichiers :** threads/detect_thread.py, main.py, tracker/tracker.py, tracker/associator.py.
**Dépendances :** L2.2; A3 slot atomique existant.
**Contrat :** `source_frame_id: int` obligatoire, égal à `event_frame_id` hors Slow. L3.1 l’introduit avec `SlowResult`, le phash de la frame effectivement analysée et la migration de tous ses consommateurs (tracker, associator, main, bench/records lifecycle et dumper), sans substitution par l’ID courant.
**Checklist visuelle :** Frame Slow, ID, timestamp, phash concordent visiblement dans record/overlay/bench.
**Risques / effets :** Immuabilité, coûts copies et consumers intégralement migrés.

### L4.1

**Points :** A4, A6.1, A6.2, A1/P05.3.15 (observation), ARB-15 (Slow vide frais/génération), P05.3.14 et P05.3.11.
**Fichiers :** tracker/registry.py, core/mask.py, tracker/models.py, tracker/tracker.py, main.py, bench/bench.py.
**Dépendances :** L1-L3; résultats Slow de L3.1; précède L5; aucun comportement lifecycle/expiration activé.
**Checklist visuelle :** Rejet Slow périmé compté; âge d’ancre basé sur `frame_ts`; génération avancée sur Slow frais, y compris vide; gel/reprise observés sans voile ni perte immédiate.
**Tâches correspondantes :** Consommer `max_slow_age_s=0.5` (valeur déclarée L1.2, à calibrer) pour rejeter un résultat Slow trop vieux; tester la frontière de fraîcheur et le compteur associé.
**Risques / effets :** Monotonie/grâce peut prolonger masque; aucune substitution de `perf_counter`.

### L5.1

**Points :** A10, A7, P07, P05.3.3–3.4, A7/P07a.
**Fichiers :** threads/fast_track_thread.py, tracker/registry.py, tracker/tracker.py, core/mask.py, main.py, tracker/models.py.
**Dépendances :** L4.1 et L3.1; un seul écrivain registry.
**Checklist visuelle :** Fast propose, main applique; rapport effet au plus une frame plus tard; résultats stale rejetés et visibles en compteurs.
**Risques / effets :** Course de snapshot/double application; FAST_LOST_REPORT préserve priorité.

### L4.2

**Points :** ARB-16, ARB-14, P5-9, P5-1…P5-9, P05.3.6/.9, P05.7.6/.8, P05.7.6a, P05.7.8a.
**Fichiers :** main.py, tracker/registry.py, tracker/models.py, core/mask.py, bench/bench.py, bench/lifecycle.py, bench/frame_dumper.py, bench/jsonl_writer.py.
**Dépendances :** L4.1, L5.1, L2.2; event_frame_id final obligatoire; Fast proposeur et `main` écrivain unique.
**Checklist visuelle :** Expiration suit `expire_at`; transitions lifecycle cohérentes avec les rapports Fast déjà appliqués par `main`; FIFO garde CREATED+CONFIRMED; REMOVED unique avec raisons visibles (correspondance des motifs différée à L4.2, point 2.3); frame dumper exacte.
**Tâches correspondantes :** Déclarer et calibrer `unconfirmed_max_slow_gap_s=1.0`; activer C5 dans `TrackerConfig.__post_init__` avec ARB-14, et tester que le garde-fou lifecycle des masques non confirmés est cohérent avec la borne de dérive Fast.
**Risques / effets :** États de confidentialité et saturation événements; abandon compté, aucune perte silencieuse.

### L6.1

**Points :** A1/P05.3.15.
**Fichiers :** main.py, threads/send_thread.py, tracker/tracker.py.
**Dépendances :** L4 complet et L5.1 validés visuellement.
**Checklist visuelle :** Gel garde dernière frame floutée; reprise floutée plein écran jusqu’à Slow frais concordant.
**Risques / effets :** Faux négatif possible si âge/source frame erroné; impact écran entièrement flou.

### L7.1

**Points :** P3/P4, P3/P4 calibration, P05.3.7–3.8.
**Fichiers :** core/mask.py, tracker/motion.py, tracker/associator.py, config/config.yaml.
**Dépendances :** L4.2 cycle de vie et L5 Fast; A10 génération en place.
**Checklist visuelle :** Rectangle d’affichage stable, contenu écran; la taille d’ancre ne rétrécit pas; recalibrage après changement géométrie. **C4 / recalage :** décider et calibrer `dt_cap` (0.35 serait refusé par C4), activer `dt_cap >= max_slow_age_s` dans `TrackerConfig.__post_init__`, retirer alors la règle provisoire `build_runtime_config` `dt_cap >= capture_gap_s`, et tester en jeu le recalage d’un Slow ancien jusqu’à la frame courante sans troncature. Traiter aussi l’amortissement `abs(dt)` non plafonné (`motion.py:158,171`) dans le même lot.
**Risques / effets :** Croissance, clamp et arrondi à valider visuellement; plafond `matchTemplate` différé à L7.1 (point 3.C).

### L7.2

**Points :** P05.7.2, P05.7.3, P05.7.4, P05.7.7.
**Fichiers :** capture/selector.py, threads/capture_thread.py, bench/frame_dumper.py, config/config.yaml, bench/jsonl_writer.py.
**Dépendances :** L1 timebase, L2.2 event_frame_id, L4.2 drain/REMOVED.
**Checklist visuelle :** Ring temporel retient durée; event frame exact ou miss explicite; tail futurs sans doublons; shutdown dans délai défini. Taille du ring (point 3.D) et copies de frames (point 3.E) différées à L7.2, sans arbitrage dans ce plan.
**Risques / effets :** Mémoire bornée par capacités; perte enqueue comptabilisée par mode.

### L8.1

**Points :** P06.
**Fichiers :** threads/send_thread.py, main.py, core/blur.py.
**Dépendances :** L6/L7 pour contrat final de flou; ARB-8 place P06 en L8.
**Checklist visuelle :** Buffer envoyé reste stable durant send lent; aucun frame net/remplacé inattendu sur sortie.
**Risques / effets :** Rétention PyVirtualCam/OBS à vérifier; pool triple accroît la mémoire.

### L8.2

**Points :** P09 (reconstruction coordonnée après P07; contrat/snapshot en L1). **FastTrackConfig est explicitement hors périmètre L1.2 et reportée à ce lot.**
**Fichiers :** `detection/detect.py`, `config/config.py`, `tracker/models.py`, `tracker/tracker.py` (`Tracker.maybe_reload` / `Tracker.reload_config`), `threads/fast_track_thread.py` (`FastTrackThread.maybe_reload`), `fast_track_config.py` (`FastTrackConfig`), `tracker/registry.py`.
**Dépendances :** RuntimeConfig et validations livrées en L1; réactivation du reload et du snapshot cohérent par cycle ici, après P07; Fast snapshot isolé L5/P07. `FastTrackConfig`, qui lit encore `cfg`, reste hors du snapshot jusqu’à L8.2. Réactiver l’appel `maybe_reload()` commenté dans la boucle FastTrackThread en L1.2 et coordonner les méthodes de reload de Tracker et FastTrackThread.
**Checklist visuelle :** Après reconstruction coordonnée des objets et réactivation des deux méthodes `maybe_reload`, reload pendant détection n’affiche aucun mélange de versions; masques existants gardent leurs paramètres.
**Risques / effets :** Reconstruction coordonnée des objets et threads peut perturber cycle actif.

#### Gate d’intégration — scénarios opérationnels complémentaires

La matrice détaillée est centralisée dans le bloc L8; cette fiche constitue le gate d’intégration : scénario de test, contrôle visuel des cas concrets (frame présente/évincée/future/expirée), de l’ordre multi-événements même tick, du fan-out identique, de la saturation FIFO 1024 (valeur par défaut à calibrer (RuntimeConfig)) et de son compteur, de la sentinelle échouée sur queue pleine, de la contention Fast/Slow et de la séquence géométrique aux bords écran. Inclure aussi un scénario de test, contrôle visuel du reload pendant détection (snapshot unique), du résultat Slow vide frais (avance `slow_generation`, sans perte immédiate) et de la cohérence entre frames envoyées et masques floutés.

### L8.3

**Points :** P08, P08.1, P05.4, P02.2, P03.4.
**Fichiers :** bench/bench.py, main.py, tracker/tracker.py, threads/fast_track_thread.py, threads/capture_thread.py, threads/send_thread.py, threads/detect_thread.py, detection/mask.py, capture/selector.py.
**Dépendances :** P05-P07 et P09 intégrés; recette runtime dans environnement applicatif.
**Checklist visuelle :** Scénario de test, contrôle visuel : détections, associations, états et frames floutées cohérents; profilage compare même scène et durée; preuves P02.2/P03.4 archivées.
**Risques / effets :** Protocole P08 dans source est proposé à valider, pas une performance acquise; pas d’optimisation sans mesure.

## 4. Registre exhaustif des 73 points source

Le statut reprend le champ « Statut de suivi » du source; la preuve de lecture statique reproduit l’audit initial et ses références de code. Pour les points L1.2 clos ci-dessous, les statuts d’avancement ont été actualisés sur la base de la déclaration utilisateur du 2026-12-04 (commits testés et validés), sans prétendre à une rejouabilité indépendante. L’affectation lot→point est indiquée pour chaque entrée.

### Clos

Repères effectivement achevés ou déclarés validés dans la source. Les références de validation déclarée utilisateur restent attribuées comme telles, sans les présenter comme rejouées indépendamment.

- **P01.1 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** config/config.py:Config.version, L99–107; tracker/tracker.py:Tracker.**init**/maybe_reload, L27, 233–244; threads/fast_track_thread.py:maybe_reload, L448–459 — version est un @property entier, consulté sans parenthèses; les consommateurs comparant les versions sont compatibles.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Version de configuration comme propriété » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P01.2 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement source : Terminé; décision source : décidé).
  - **Références de code / preuve source :** `config/config.py:Config._watch_loop` mémorise séparément le YAML observé et l’état actif, avance `_file_mtime` après tout parsing valide, conserve les valeurs froides lors d’un reload mixte et n’incrémente `version` que si une clé chaude change.
  - **Validation source / action de vérification :** Rechargements chaud/froid dans `config/config.py` déclarés exécutés et OK par l’utilisateur le 1er décembre 2026; preuve non examinée indépendamment ici.
- **P02.1 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** detection/detect.py:\_build_params et \_run_pipeline, L13–111, 113–135; detection/mask.py:saturation_variance_mask/compute_white_mask/compute_sobel_interior_unified, L8–71; config/config.yaml, L33–37 — Les quatre seuils attendus sont configurés et lus directement au point d’application. Aucun bloc hsv: inactif n’apparaît dans le YAML. Le seuil gris et le Sobel ne sont pas codés en dur.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Seuils réellement consommés, suppression HSV et paramètres orphelins » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P03.1 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/sources.py:ALLOWED_SOURCES, L1–4; capture/config.py:CaptureConfig.**post_init**, L71–80; capture/selector.py:\_SOURCE_REGISTRY/resolve, L34–50, 94–103 — Whitelist unique ("dxcam", "cv2", "mss", "wgc"), importée par validation/sélecteur et associée au registre.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Whitelist capture canonique partagée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P03.2 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/config.py:CaptureConfig.**post_init**, L59–69, 105–122; capture/config.py:CaptureConfig, L21–47 — La fréquence doit être un entier positif; cible monitor exige un index >=0, cible window un nom non vide.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contrat capture : capture_fps strictement positif et validation WGC conditionnelle » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P03.3 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** config/config.yaml, L22–26; capture/wgc_source.py:WgcSource.start, L72–104 — Le YAML garde target: monitor, monitor_index: 1, window_name: Player; c’est précisément le choix volontaire consigné, et non un défaut.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Choix WGC monitor / Player maintenu, changement de cible reporté » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P04.1 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.create, L45–74 — État initial sélectionné selon confirm_after, frames_matched=1; le seuil est copié au nouveau masque.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Création directe CONFIRMED si confirm_after <= 1; sinon PENDING » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P04.2 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** tracker/tracker.py:Tracker.apply_slow_detections, L94–109 — Après create, le chemin émet CREATED, puis immédiatement CONFIRMED lorsque l’état initial est confirmé; pas de seconde transition ici.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Événements CREATED puis CONFIRMED à la création immédiate » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P04.3 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement source : Terminé; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L211–237; core/blur.py:apply_blur, L101–182; core/bank.py:Bank.add_observation, L195–211; bench/bench.py:BenchRegistry.emit_lifecycle, L212–260 — Retour utilisateur : validation bout en bout avec `confirm_after=2` déclarée OK. Les autres scénarios précis (floutage de la première frame, `is_blurrable`, ordre/présence dans Bank, bench et JSONL) ne sont pas précisés et ne sont pas réputés couverts.
  - **Validation source / action de vérification :** Validation `confirm_after=2` déclarée OK par l’utilisateur le 1er décembre 2026; autres scénarios bank/bench/JSONL et `is_blurrable` non précisés.
- **PH0.1 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement source : Terminé; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L39–47, 73–80, 101–110; main_freeze.py:\_run, L131–140 — L’utilisateur déclare que la comparaison à la version de référence a été exécutée et est OK; détail/référence non fourni ici.
  - **Validation source / action de vérification :** Comparaison de `main(hooks)` à la référence : exécutée et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.
- **PH0.2 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement source : Terminé; décision source : ouvert).
  - **Références de code / preuve source :** capture/tools/test_sources.py:\_parse_args/\_run, L23–31, 85–129; capture/dxcam_source.py:DXCamSource.grab, L65–77 — L’utilisateur déclare les scénarios DXCam `png_fixe`, `menu` et `partie` exécutés et OK.
  - **Validation source / action de vérification :** Scénarios DXCam `png_fixe`, `menu`, `partie` : exécutés et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.
- **PH0.3 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement source : Terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/tools/test_sources.py:\_run, L85–165; main_freeze.py:\_inject_errors/\_run, L124–140; threads/capture_thread.py:CaptureThread.\_worker, L123–145 — L’utilisateur déclare les essais main_freeze et la comparaison à la référence exécutés et OK; les détails de ces essais ne sont pas fournis ici.
  - **Validation source / action de vérification :** `main_freeze` (freeze/error) et comparaison à la référence : exécutés et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.
- **A9.3 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L119–123, 142, 238–269 — Le compteur FPS avance seulement après retour FRAME (ID nouveau); loop_hz est calculé par tours de boucle, y compris les attentes.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « FPS sur frame_id distincts et loop_hz » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **W1 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** threads/capture_thread.py:CaptureThread.\_publish, L84–93 — La frame est copiée, rendue writeable=False, puis publiée sous condition.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Frame source immuable avant publication » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **W2 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** threads/send_thread.py:SendThread.publish/\_worker, L62–96 — Condition avec gap_timeout_s, ré-envoi du buffer envoyé après timeout et compteur send_overwritten quand ready est écrasé.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Condition d’envoi avec timeout, dernière frame au timeout, mesure overwrites » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A3 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** threads/capture_thread.py:wait_for_frame/\_publish/stop, L59–93; main.py:main, L126–153; threads/detect_thread.py:give_frame, L36–42 — Slot atomique (id, timestamp, frame), attente FRAME/TIMEOUT/STOPPED, arrêt notifié, aucune répétition à ID inchangé; main ne ticke pas au timeout.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Lecture atomique nouvelle frame, attente conditionnelle, arrêt prioritaire, frame immuable » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.1–3.2 — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** threads/capture_thread.py:wait_for_frame/\_publish, L70–93; main.py:main, L126–153 — Conforme au segment A3 du contrat : ID distinct, slot atomique, notification et transfert triplet; l’exposition Slow reste traitée à part en A2.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Nouvelle frame par ID, transfert atomique et attente conditionnelle » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.1a — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/selector.py:SourceSelector.\_probe, L148–165; capture/tools/test_sources.py:\_run, L115–128 — Compteur de probe et compte d’essai ne s’incrémentent que pour OK; NO_NEW_FRAME dort 5 ms; CLOSED interrompt la sonde/test.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Test de source distingue statuts et ne compte que OK » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L1

Statut L1.1 : vérifié sans réserve; le contrat de base de temps est indiqué dans la fiche L1.1. B1/B2 sont affectés à L1.2 sans réouverture. **L1.2 : TERMINÉ, deux commits testés et validés par l’utilisateur (détails dans la fiche et le journal ci-dessus).** Base de temps et contrat complet de configuration. P05.7.1 est clos sous hypothèse H-capture. Points: P05.2, A5.1/A5.2/A5.3, A8/A8.1, P05.7.1, W2-c/W2-d, point source D2 (target_fps), P09 (contrat/assemblage RuntimeConfig en L1; réalisation du reload et snapshot complet cohérent par cycle en L8.2 après P07; chemin main désactivé en L1.1 et appel Fast commenté en L1.2).

- **P05.2 — statut : Clos** (avancement L1.1 : vérifié sans réserve; décision source : décidé).
  - **Références de code / preuve source :** `capture/base.py` et les quatre sources `cv2`, `dxcam`, `mss`, `wgc` — La vérification L1.1 conclut à une horloge commune `perf_counter()` et à la transmission inchangée de `frame_ts` jusqu’à la sortie; point clos sans réserve.
  - **Validation source :** Vérifié sans réserve dans L1.1; aucune tâche d’audit/validation temporelle supplémentaire ne reste ouverte au titre de P05.2.
- **A5.1 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement L1.1 : appliqué/vérifié; décision source : décidé).
  - **Références de code / preuve source :** Aucun module time_utils/temps commun parmi les sources; tracker/registry.py:MaskRegistry.tick_and_expire, L111–117 — Le plan demande explicitement un petit module de base de temps; aucun n’est présent et les comparaisons restent locales.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Créer le module temps commun et is_elapsed » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A5.2 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement L1.1/L1.2 : appliqué; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire, L111–117; tracker/motion.py:compute_predicted_rect/predict_position, L151–169, 179–185; bench/bench.py:BenchRegistry, L98–136 — Soustractions/comparaisons directes, abs(dt) et absence de negative_dt_total; >= est utilisé pour le TTL mais sans helper ni contrat général.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Remplacer les contrôles temps, gérer écarts négatifs et compteur » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A8 — statut : Validé en exécution (déclaré par l’utilisateur)** (L1.2 terminé; les activations ultérieures C4/C5 restent affectées à L7.1/L4.2; décisions consolidées le 2026-12-04).
  - **Références de code / preuve source :** `tracker/models.py:TrackerConfig.__post_init__` (dont `models.py:73`, qui accepte actuellement l’égalité Fast) et `config/config.yaml`. Les valeurs YAML vérifiées sont `fast_lost_after_s=1.2`, `fast_max_drift_s=0.5` et `max_slow_age_s=0.5`; le couple C1 respecte bien l’inégalité stricte `1.2 > 0.5`.
  - **Définitions A8 — contraintes temporelles (formule, garantie, lot d’activation, emplacement de validation) :** - **C1** - **Formule normative** : `fast_lost_after_s > fast_max_drift_s` (strict) - **Garantie** : Un masque Fast vit plus longtemps que la dérive tolérée. `models.py:73` accepte actuellement l’égalité; la
    corriger. - **Activation** : **L1.2** - **Emplacement** : `TrackerConfig.__post_init__` - **C2** - **Formule normative** : `max_slow_age_s > capture_gap_s` - **Garantie** : Un Slow retardé d’un seul trou de capture normal n’est pas rejeté; seuil utilisé pour rejeter un Slow trop vieux
    en L4.1. - **Activation** : **L1.2** - **Emplacement** : `build_runtime_config(flat)` après agrégation capture/tracker (contrôle croisé) - **C3** - **Formule normative** : `max_slow_age_s < lost_after_s` - **Garantie** : Ne pas accepter un Slow plus vieux que la durée de vie d’un masque, qui viserait alors un masque déjà `LOST`. - **Activation** : **L1.2** - **Emplacement** : `TrackerConfig.__post_init__` - **C4** - **Formule normative** : `dt_cap >= max_slow_age_s` - **Garantie** : Au recalage sur un Slow ancien, l’extrapolation de la frame Slow à la frame courante n’est pas tronquée. - **Activation** : **L7.1** (reportée) - **Emplacement** : `TrackerConfig.__post_init__`; décider la valeur de `dt_cap` et valider par test en jeu. La valeur actuelle 0.35
    serait refusée. - **C5** - **Formule normative** : `fast_max_drift_s < unconfirmed_max_slow_gap_s` - **Garantie** : Pour les masques non confirmés, la limite de dérive Fast reste utile avant que le garde-fou Slow-gap ne les
    supprime; cohérence de paramètres, pas une sécurité du flou. - **Activation** : **L4.2** (reportée avec ARB-14) - **Emplacement** : `TrackerConfig.__post_init__` - **C6** - **Formule normative** : `lost_after_s <= fast_max_drift_s + fast_lost_after_s` - **Garantie** : Borne la durée de vie maximale sans Slow, conformément à l’échéance combinée ARB-16. Valeurs actuelles : `1.2 <=
1.7`, donc cohérentes. - **Activation** : **L1.2** - **Emplacement** : `TrackerConfig.__post_init__`

                        C4 et C5 sont reportées car elles ne doivent pas changer le comportement en L1.2 : chacune entre avec le code qu’elle protège (recalage en L7.1; garde-fou lifecycle des non-confirmés en L4.2). En L1.2, conserver provisoirement dans `build_runtime_config` la règle `dt_cap >= capture_gap_s`; retirer cette règle en L7.1 lorsque C4 est activée. C2+C4 impliquent `dt_cap > capture_gap_s`. Les validations locales de `TrackerConfig` restent exécutables lorsque ce seul objet est construit, notamment en tests et bench.

  - **Validation source / action de vérification :** En L1.2, vérifier chaque formule, opérateur strict/non strict, lot et emplacement avec tests positifs/négatifs incluant les frontières; C1 doit vérifier strictement `1.2 > 0.5` pour les valeurs du YAML actuel, distinguer C2 croisée des contrôles propres à `TrackerConfig`, et couvrir les valeurs/defaults de la table de mapping. Aucune exécution de ces tests n’est attestée par l’audit.

- **W2-c — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/config.py:CaptureConfig, L31–39, **post_init**, L63–66; main.py:main, L110, 129–131 — Snapshot de capture dédié; valeur YAML 0,25 s strictement >0 et transmis à SendThread/attente main.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « capture_gap_s dans CaptureConfig, défaut/contrainte et transmission main » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **W2-d — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/config.py:CaptureConfig.**post_init**, L67–69; main.py:main, L59–60, 79; threads/capture_thread.py:CaptureThread.**init**, L28–41 — Valeur validée et transmise dans le constructeur; CaptureThread n’en relit pas une copie de cfg. Main_freeze passe par main(hooks=...).
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « max_consecutive_errors injecté par config et transmis par main » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **D2 — statut source maintenu : Conforme** (avancement source : terminé; arbitrage d’implémentation L1.2 : terminé, livré et validé par l’utilisateur le 2026-12-04).
  - **Références de code / preuve source :** La valeur actuelle `capture_fps: 120` reste le point source; l’arbitrage L1.2 rend obligatoire `target_fps` et exige sa transmission explicite depuis `runtime.capture.capture_fps`, sans défaut caché dans `CaptureThread.__init__`.
  - **Validation source / action de vérification :** Vérifier qu’une seule valeur configurée est transmise explicitement jusqu’à CaptureThread et qu’une configuration sans target_fps est refusée; aucune exécution n’est attestée par l’audit.
- **P05.7.1 — statut : Clos sous hypothèse H-capture** (avancement source : clos sous hypothèse; décision source : décidé).
  - **Références de code / preuve source :** capture/base.py:GrabStatus/GrabResult, L19–34; capture/\*\_source.py:grab (DXCam L65–77, cv2 L163–179, MSS L108–122, WGC L171–183); threads/capture_thread.py:\_worker, L105–175; main_freeze.py, L124–140 — Les contrats et compteurs `NO_NEW_FRAME`/`ERROR`/`CLOSED` sont consignés; le timestamp WGC est pris au callback. La répétition d’image avec nouvel horodatage n’est pas vérifiée pour dxcam et est acceptée sous H-capture; aucune mesure préalable n’est bloquante.
  - **Validation source :** P05.7.1 est clos sous H-capture, sans mesure préalable. Réexaminer l’hypothèse si le flou avec dxcam paraît décalé ou figé; le script de test dédié couvrant toutes les sources est décrit dans H-capture.
- **A5.3 — statut : Validé en exécution (déclaré par l’utilisateur)** (avancement L1.1/L1.2 : appliqué; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire, L111–120; absence de module temps commun — Le code a certains opérateurs >=, mais aucun helper partagé; purge/TTL comparés directement. La formule d’échéance absolue ARB-16 n’existe pas.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « TTL >=, helper commun sur les échéances et exception ARB-16 » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A8.1 — statut : Validé en exécution (déclaré par l’utilisateur)** (L1.2 terminé; décision source : décidé le 2026-12-03).
  - **Références de code / preuve source :** `tracker/models.py:TrackerConfig.__post_init__`, L52–75 — Le contrôle Fast actuel accepte l’égalité; les contrôles temporels A8 sont absents. Les validations sont réparties comme dans le tableau A8 : seul C2 est un contrôle croisé capture/tracker agrégé par `build_runtime_config`; C1/C3/C6 sont L1.2, C5 L4.2 et C4 L7.1 dans `TrackerConfig`.
  - **Validation source / action de vérification :** Vérifier les six contraintes A8 par lot, avec test des opérateurs stricts/non stricts et contrôle `build_runtime_config` de C2 après agrégation; ne pas exiger `RuntimeConfig` pour valider seule `TrackerConfig` ou `CaptureConfig` en tests/bench. Aucune exécution n’est attestée par l’audit.

### Points affectés à L2

Contrats de frame et enregistrement des événements. I1, A9.1/A9.1a/A9.2 et P05.7.5; L2.1 pose les champs historiques dédiés, L2.2 impose event_frame_id entier obligatoire et final.

- **I1 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask/MaskKinematics, L19–29, 87–131; tracker/tracker.py:apply_slow_detections/apply_fast_detections/tick, L40–43, 117–121, 169–173; tracker/registry.py, L49–50, 86–89, 101–102 — Les champs stockés historiques last_slow_ts, last_fast_ts, last_seen_ts, lost_since_ts demeurent; last_seen_frame_ts est stocké, non dérivé. Des replis vers perf_counter/ts sont présents.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Champs dédiés \*\_frame_ts, temps métier capture et suppression des replis » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A9.1 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord, L18–68; bench/bench.py:emit_lifecycle, L212–260; bench/frame_dumper.py:on_events, L76–89 — Aucun event_frame_id/last_detected_frame_id; frame_id reste unique et sert au dumper. emit_lifecycle n’accepte pas frame ID explicite.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contrat LifecycleRecord et renommages event_frame_id/last_detected_frame_id » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A9.2 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/bank.py:Bank.add_observation, L195–211; en-tête core/bank.py, L6–9 — Le schéma/record écrit toujours snap_ts: time.time(); snap_wall_ts absent.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Renommer snap_ts en snap_wall_ts et mettre à jour les lecteurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.5 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord, L18–68; bench/bench.py:emit_lifecycle, L212–260; bench/frame_dumper.py:on_events, L76–89 — Pas d’ID d’événement distinct, ID explicite aux transitions ou propagation aux records; le dumper utilise la dernière détection potentiellement ancienne.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Cycle de vie record et sélection par event_frame_id » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A9.1a — statut : Partiel** (avancement source : en cours; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord, L18–68; bench/bench.py:emit_lifecycle, L224–257 — TypedDict et enregistrement de champs de base existent, mais les champs requis conservent l’ancien frame_id/lost_since_ts; géométrie provient de mask.rect, temps event_ts est monotone plutôt que l’instant bench prévu dans le contrat et manque event_frame_id.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contenu LifecycleRecord, timestamp/geometry/provenance selon contrat » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L3

Propagation des signatures et du résultat Slow : A2, P05.3.10, P05.3.12–3.13. L3.1 livre ensemble SlowResult, source_frame_id entier obligatoire, phash de la frame analysée et tous consommateurs.

- **A2 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/detect_thread.py:DetectThread.give_frame/get_result/\_worker, L36–66; main.py:main, L153, 162–180; tracker/tracker.py:apply_slow_detections, L33–57 — Aucun SlowResult figé. L’ID est reçu mais le worker ne le capture pas avec le résultat; get_result() rend le tuple zones/temps/version/timestamp et main attribue frame_id courant à Detection. Phash découpe la frame courante de main.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « SlowResult figé, seq/frame_id/frame/frame_ts/zones/done_ts, phash depuis source » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.10 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/tracker.py:Tracker.apply_slow_detections, L39–43, 71–93; tracker/associator.py:Associator.associate, L100–110 — L’association prend le temps de traitement ts=perf_counter(); mutations Slow aussi. F_s n’est pas le temps métier du cycle.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Origine Slow F_s utilisée pour association et mutations métier » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.12–3.13 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker/get_result, L47–66; main.py:main, L162–180; tracker/tracker.py:apply_slow_detections, L49–68 — Le worker sauvegarde l’ID à l’entrée mais le résultat n’expose pas ID/frame; main crée Detection avec l’ID courant et le tracker croppe la frame courante, pas l’image analysée.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Phash et frame_id source liés à la frame Slow analysée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L4

Application Slow, lifecycle et événements; observation A1. A4, A6.1/A6.2, A1/P05.3.15 (mode observation), P05.3.14/.6/.9/.11, ARB-15/ARB-16 et point combiné, ARB-14, P05.7.6/.8 et points d’audit associés. Les appels lifecycle utilisent event_frame_id final de L2.2.

- **A4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.create, L45–71; core/mask.py:Mask, L87–131 — Aucun champ obligatoire last_slow_frame_ts; création Slow laisse last_slow_ts à 0. create permet également source fast et choisit un TTL fast.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Créer Slow uniquement et initialiser last_slow_frame_ts depuis SlowResult.frame_ts » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A6.1 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/models.py:TrackerConfig, L9–50; main.py:main, L162–180; tracker/tracker.py:apply_slow_detections, L33–43 — Pas de seuil d’âge ni de rejet/comptage à l’application.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « max_slow_age_s, rejet résultats Slow périmés et compteur » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A6.2 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.mark_matched, L81–90; core/mask.py:Mask.transition, L142–181 — Pas de seq, source arbitrée ni gardes monotones. La transition générique « matched » promeut PENDING/LOST sans distinguer Slow/Fast; aucune grâce dédiée.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Monotonie Slow seq, monotonie Fast par source, grâce/réactivation contrôlée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A1/P05.3.15 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L136–140, 146, 168–198, 211–220; tracker/tracker.py:tick, L163–183 — Timeout ne ticke ni n’émet (partie A3 ok), mais tick utilise now=perf_counter() et last_detected_frame_ts (dernier Slow) plutôt que frame_ts courant; pas de a1_enforce, suivi fraîcheur Slow ni flou plein écran/reprise selon première frame.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « État métier fondé sur frame_ts, gel/reprise floutage strict et aucun repli » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.14 — statut : Partiel** (avancement source : en cours; décision source : décidé).
  - **Références de code / preuve source :** threads/capture_thread.py:\_publish, L84–93; threads/detect_thread.py:give_frame/\_worker, L36–60; main.py:main, L126–153 — Le slot latest et la mailbox Slow implémentent le remplacement plutôt que l’accumulation; aucun main_frame_skipped_total ni slow_result_overwritten_total, ni tests de décompte exact.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Dernière frame plutôt qu’une file et compteurs explicites de frames sautées/écrasées » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P5-9 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:MaskState/Mask.transition/Mask.to_fast_view, L14–17, 142–182, 184–214; tracker/registry.py:tick_and_expire, L92–129; main.py:main, L155, 211–220 — Enum seulement PENDING/CONFIRMED/LOST; transition générique accepte Fast, pas TENTATIVE, fast_suspect, is_blurrable, slow_detection_count ou REMOVED. Main floute seulement CONFIRMED, contrairement aux états floutables prescrits (CONFIRMED/TENTATIVE).
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Cycle de vie PENDING/TENTATIVE/CONFIRMED/LOST, fast_suspect, floutage et suppression » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.6 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/bench.py:BenchRegistry.**new**/emit_lifecycle/snapshot_events/last_events, L64–65, 212–260, 424–430, 461–467; main.py:main, L233–237 — Événements indexés par mask_id, donc événements successifs du même masque écrasés; aucune FIFO/capacité/drain. last_events est une lecture distincte du snapshot/drain JSONL; les deux consommateurs ne partagent pas un lot drainé atomiquement.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Tampon FIFO borné, drain atomique et fan-out identique JSONL/dumper » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.8 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleEvent et bloc **main**, L8–15, 70–73; tracker/registry.py:tick_and_expire/\_evict_one, L115–121, 145–162; bench/frame_dumper.py, L13 — Enum contient encore EXPIRED/EVICTED (7 membres), alors que son bloc **main** affirme qu’il y en a 6 et échoue si exécuté. Pas de REMOVED; frame_dumper commente à tort que LifecycleRecord est une dataclass; suppression/raisons non conformes.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Événement REMOVED et motifs, six membres LifecycleEvent, assertions/consommateurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **ARB-15 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L162–180; tracker/tracker.py:apply_slow_detections, L33–110 — La branche if slow_updated and new_plates ignore les résultats vides; pas d’appel/avancement de génération ni lien au flou.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Slow vide frais fait avancer génération et participe à sortie flou » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **ARB-16 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire, L92–120; tracker/models.py:TrackerConfig, L14–20, 52–75 — Expiration historique basée sur une durée depuis last_seen_ts; aucune formule max(last_slow+lost_after, last_fast+fast_lost_after) ni garde PENDING/TENTATIVE.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Échéance absolue combinée et expiration non confirmés/garde-fou Slow-gap » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.6 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask.transition, L142–181; tracker/registry.py:MaskRegistry.mark_matched, L81–90 — mark_matched déclenche la transition générique sans refuser timestamp non monotone/seq répété; champs mêlant bases capture et traitement.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Monotonie temporelle par source dans les champs masque » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.9 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask/to_dict, L87–131, 216–243; bench/bench.py:BenchRegistry — Aucun champ fast_suspect, sérialisation ou compteur fast_lost_report_total/rejets.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_suspect exposé et compteurs de perte associés » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.11 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L162–180; tracker/tracker.py:Tracker.apply_slow_detections, L33–110 — Pas de mesure d’âge, seuil max_slow_age_s, rejet sélectif ou compteur slow_result_stale_total.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Résultats Slow âgés rejetés sans tuer les masques, avec compte bench » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.15 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L136–140, 211–226; threads/send_thread.py:SendThread.\_worker, L73–96 — Timeout laisse le dernier buffer en place, mais aucune règle de plein écran à la reprise, d’âge Slow, d’a1_enforce ni de rejet des résultats en retard.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Gel/reprise sans publication tardive et flou plein écran jusqu’à résultat Slow frais » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P5-1…P5-9 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:MaskState/Mask.transition, L14–17, 142–182; tracker/registry.py:MaskRegistry.tick_and_expire, L92–129 — Distinguer l’absence TENTATIVE/fast_suspect, transition générique Slow/Fast, confirmation/réactivation et TTL; les états et motifs REMOVED de la table normative ne sont pas codés.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Règles complètes de transitions et de confidentialité » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **ARB-15/ARB-16 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L162–198; tracker/registry.py:MaskRegistry.tick_and_expire, L92–120 — Liste vide ignorée; pas de génération globale, de rejet Fast obsolète ni de calcul expire_at à partir des timestamps Slow/Fast.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Résultat Slow vide frais, génération et échéance combinée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.6a — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L233–237; bench/bench.py:snapshot_events/last_events, L424–430, 461–467 — Dumper lit last_events séparément, puis push_events draine le snapshot JSONL; ce ne sont pas les mêmes copies atomiquement drainées et l’ordre d’appel peut séparer ou écraser.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fan-out atomique vers même lot events, JSONL et dumper » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.8a — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleEvent/**main**, L8–15, 70–73; tracker/registry.py:tick_and_expire/\_evict_one, L115–121, 145–162 — EXPIRED/EVICTED présents, pas de REMOVED ni des quatre motifs unifiés; assertion attend 6 alors que la source possède 7 événements.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « REMOVED avec motifs exacts, assertions et contrôles de consommateurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L5

Fast proposeur, application exclusivement par main et snapshot isolé; fusion P07+A10+A7. Inclut P05.3.3–3.4, A7/P07a. Pas de mutation registry par worker.

- **A10 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L160–198; threads/fast_track_thread.py:get_results/\_worker, L140–142, 175–225, 422–425; tracker/tracker.py:apply_fast_detections, L112–161 — Main bloque Fast lorsque Slow_updated (if fast_enabled and not slow_updated); un Slow vide n’est pas appliqué (slow_updated and new_plates). Pas de génération dans résultats ni garde de génération.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Ordre Slow→Fast à chaque tour, slow_generation globale et rejet générations anciennes » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A7 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/\_worker, L50–53, 350–359; tracker/registry.py:force_lost, L131–142; main.py:main, L181–195 — Fast reçoit registry et appelle directement force_lost; aucun payload fast_lost_report transmis au main ni gardes/reasons A7.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_lost_report transmis/appliqué par main, gardes de grâce/âge/génération » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P07 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/give_frame_and_views/reset_from_snapshot/\_worker, L50–53, 111–138, 350–359; core/mask.py:FastMaskView/to_fast_view, L31–62, 184–214; main.py, L93–97, 155–158 — Le worker reçoit le registry, mute par force_lost, et partage des views mutables (template/signature/fast_kin); payload est tuple, sans FastTrackResult/statut/génération. get() retourne aussi le Mask mutable.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fast à écrivain unique, vues détachées et résultats typés, plus de registry worker » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.3–3.4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L181–195; threads/fast_track_thread.py:\_worker, L347–368; tracker/registry.py:force_lost, L131–142 — Aucune hiérarchie de génération Slow; Fast émet CONFIRMED et peut forcer directement LOST dans registry au lieu de renvoyer un rapport non confirmant au main.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Priorité Slow et signal Fast de perte/suspicion sans confirmation » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **A7/P07a — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.get/masks, L21–28; threads/fast_track_thread.py:FastTrackThread.**init**, L50–53 — get renvoie le Mask mutable du dictionnaire; masks liste les mêmes objets. Le constructeur Fast reçoit registry.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « get()/masks renvoient snapshots détachés/figés et Fast ne possède pas registry » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L6

Application stricte de sûreté A1 après L4/L5 : a1_enforce=true après observation et validation visuelle du fonctionnement conservateur. Ce jalon est un sous-volet de A1/P05.3.15, dont le point principal est L4.

### Points affectés à L7

Géométrie P3/P4 et compléments dumper/ring après contrats et event_frame_id : P3/P4, recalibrage, P05.3.7–3.8, P05.7.2/.3/.4/.7. L7 n’altère pas l’ID d’événement rendu obligatoire en L2.2.

- **P3/P4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask, L87–131; tracker/motion.py:apply_detection/compute_predicted_rect/predict_position, L32–202; tracker/associator.py:associate, L76–135 — Un mask.rect mutable/EMA sert simultanément vérité et affichage; pas de display_rect, generation, réinitialisation Fast après Slow ni ordre de projection/croissance/plafond/clamp prescrit. smooth_alpha reste actif et dt_cap YAML est 0,35.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Ancre Slow/Fast par génération, display_rect dérivé, projection et géométrie ordonnée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P3/P4 calibration — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:MaskState, L14–17; config/config.yaml:detect.fast, L38–48 — Aucune fast_tentative_min_matches ni nouvelle géométrie P3/P4 n’est implémentée; le recalibrage dépendant ne peut donc pas être réalisé.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Recalibrer fast_tentative_min_matches après géométrie » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.2 — statut : Partiel** (avancement source : en cours; décision source : décidé).
  - **Références de code / preuve source :** capture/selector.py:SourceSelector.\_probe, L148–165; threads/capture_thread.py:\_publish, L84–93; bench/frame_dumper.py:FrameDumperWriter.\_select, L91–105 — La sonde compte uniquement OK, dort 5 ms sur NO_NEW_FRAME, sort sur CLOSED; frame immuable. Mais le dumper copie systématiquement la frame (frame.copy()), sans partage par référence; validation et tests immuabilité du dumper absents.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Sonde ne compte que OK, attente 5 ms, frame dumper immuable sans copie » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.3 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/capture_thread.py:CaptureThread.**init**/\_publish, L43–45, 91–93; config/config.yaml, L225–232; bench/frame_dumper.py:**init**, L29–44 — Pas de FrameDumperConfig; ring à capacité fixe ring_size=240, sans timestamps ni éviction temporelle; pas de validations queue_maxsize >= ring_max_frames.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « FrameDumperConfig, ring temporel durée 3s, limites et validations » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/frame_dumper.py:on_events/\_select, L76–105; threads/capture_thread.py:get_ring_frame, L95–103 — Le dumper cherche le frame_id masque, pas event_frame_id; miss local seulement, pas de compteur contractuel; demandes tail futures immédiatement traitées comme misses et \_seen est non borné.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Association event_frame_id, ring misses, tail futur et \_seen borné » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.7 — statut : Partiel** (avancement source : en cours; décision source : décidé).
  - **Références de code / preuve source :** bench/jsonl*writer.py:BenchJsonlWriter.stop/\_enqueue/\_writer_loop, L158–190, 324–350, 355–398; bench/frame_dumper.py:stop, L62–71 — La queue writer est bornée et les drops sont comptés par mode (bench_writer*{mode}\_dropped), sans le nom canonique writer_events_dropped_total. Le dumper stop ignore silencieusement l’échec sentinelle et attend jusqu’à 5 s au lieu de gérer un drain borné configurable de 2 s.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Saturation JSONL comptabilisée par mode et arrêt dumper à drain borné » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.7–3.8 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** tracker/motion.py:compute_predicted_rect/predict_position, L139–202; core/mask.py:MaskState, L14–17 — La prédiction fait varier la taille via vw/vh et abs(dt), pas de taille Slow immuable, croissance suspecte bornée, fast_max_drift_s comme décision, ni tentative/suspicion.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Taille Slow ancre, croissance suspecte plafonnée et sortie suspicion Slow-seulement » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L8

P06, P08/P08.1, réactivation coordonnée du reload et reconstruction des objets P09 après P07, instrumentation P05.4; fermeture des validations de P02.2/P03.4 au vu des preuves requises. Le contrat RuntimeConfig, l’assemblage par `build_runtime_config` et les validations de domaine sont en L1; FastTrackConfig et le reload/snapshot complet par cycle sont intégrés en L8.2 (après désactivation du chemin main en L1.1 et commentaire de l’appel Fast en L1.2). P06 est volontairement déplacé ici.

- **P02.2 — statut : Non vérifiable** (avancement source : bloqué; décision source : décidé).
  - **Références de code / preuve source :** detection/mask.py, L8–81; détection du rapport de test fourni — Les chemins de consommation sont visibles, mais aucune exécution runtime ni jeu d’images n’est fourni; les tests ne sont pas exécutés dans cet audit.
  - **Validation source / action de vérification :** Fournir la preuve absente puis rejouer « Validation runtime des seuils et pipeline sur images » (scénario matériel, images, test ou référence selon le cas); l’audit ne permet pas de conclure.
- **P03.4 — statut : Non vérifiable** (avancement source : bloqué; décision source : décidé).
  - **Références de code / preuve source :** capture/selector.py:SourceSelector.resolve, L71–129; capture/config.py:CaptureConfig.**post_init**, L49–122 — Le code satisfait visiblement le contrat, mais les imports stubbés/compilations rapportés n’ont pas été rejoués.
  - **Validation source / action de vérification :** Fournir la preuve absente puis rejouer « Essais d’intégration/imports P03 » (scénario matériel, images, test ou référence selon le cas); l’audit ne permet pas de conclure.
- **P05.4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/bench.py:BenchRegistry, L98–174; tracker/motion.py, L6–23, 177–202; main.py, L228–269 — Seuls des compteurs/probes historiques sont présents; la grande majorité de la liste canonique (lost_report, stale generation, negative_dt, events_dropped, ring_miss, motion_size, etc.) est absente.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Compteurs canoniques P05/P07/P08 et compteurs de taille/staleness » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P06 — statut : Partiel** (avancement source : en cours; décision source : décidé).
  - **Références de code / preuve source :** threads/send_thread.py:SendThread.**init**/borrow/publish/\_worker/stop, L20–36, 47–69, 73–96; main.py:main, L213–226 — Pool triple explicite et worker garde \_send_buf jusqu’au retour de vcam.send(), ce qui répond à l’essentiel de la propriété exclusive. Restent à démontrer rétention PyVirtualCam/OBS, buffer stable sous send lent, gestion sortie/flush/drop et politique gel.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Propriété buffers sortie, buffer stable pendant envoi et arrêt/drop » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P08 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker, L47–60; bench/bench.py:BenchRegistry; test_sources.py ne teste que capture — Le polling actif 1 ms est présent; aucun protocole de profilage/recette ou résultats/mesures du cycle tracking ne sont livrés. Le plan déclare ce lot à faire.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Profilage après P05–P07 et recette de non-régression » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P09 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** detection/detect.py:\_build_params, L13–111; config/config.py:Config.get/version, L90–107; tracker/tracker.py:maybe_reload, L227–244; threads/fast_track_thread.py:maybe_reload, L443–459 — \_build_params réalise de nombreuses lectures cfg.get séparées; les objets tracker/Fast sont reconstruits indépendamment et sans snapshot/version atomique de tout le cycle. Un reload concurrent peut produire un cycle hybride.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Snapshot de configuration cohérent par cycle et reconstruction coordonnée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P08.1 — statut : Partiel** (avancement source : en cours; décision source : ouvert).
  - **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker, L47–60 — Polling sleep(0.001) confirmé et reconnu au plan comme sujet P08; aucune mesure CPU/ordonnancement présente pour décider s’il faut remplacer par notification.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Mesurer le polling actif Slow et choisir notification après profilage » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

## Journal de mise à jour documentaire (étapes 1 à 7)

1. **L1.1/P05.2** — Ancien : P05.2 non conforme et audit temporel à faire; L1.1 avec réserves/reliquats. Nouveau : base `perf_counter()` commune vérifiée sans réserve sur cv2/dxcam/mss/wgc, `frame_ts` inchangé jusqu’à la sortie; P05.2 clos et tâche d’horloge WGC retirée.
2. **L1.3** — Ancien : lot absent. Nouveau : contrat `frame_ts`, validation format centralisée dans CaptureThread, rejet des images invalides, bascule ERROR, chaque image invalide compte dans `max_consecutive_errors=30`; journal limité.
3. **H-capture/P05.7.1** — Ancien : partiel et mesure DXCam préalable bloquante. Nouveau : texte H-capture complet défini une seule fois dans le journal des décisions; P05.7.1 clos sous hypothèse, sans mesure préalable.
4. **Callback WGC** — Ancien : aucun point différé explicite. Nouveau : remplacement du booléen par un compteur reporté hors lot et hors critère de clôture.
5. **Ordre** — Ancien : L2.1 et L2.2 suivant L1.2. Nouveau : L1.3 → L2.0 (expiration, sans renommage) → L2.1 (renommage) → L2.2; tables et fiches réordonnées.
6. **L5.1** — Ancien : la garantie de retard non négatif pouvait sembler générale. Nouveau : elle concerne uniquement un événement Fast perdu; risque des masques LOST non floutés explicitement OUVERT.
7. **Lisibilité** — Redondances temporelles remplacées par des renvois; terminologie source harmonisée; les raisons confidentialité/horloge commune sont conservées.

## 5. Après refacto

- Mettre à jour et vérifier `docs/bench-jsonl-schema.md`, notamment §7, uniquement après l’achèvement de la refactorisation.
- Documenter précisément les deux champs : `event_frame_id` (int requis; frame de l’événement, utilisée par le dumper) et `source_frame_id` (int requis; frame réellement analysée par Slow; hors Slow, égal à `event_frame_id`).
- Mettre à jour les outils annexes/consommateurs JSONL cités par le source, notamment agrégation, Fast, writer et lecteurs de `snap_wall_ts`; vérifier qu’ils tolèrent les records lifecycle avec les deux identifiants distincts.
- La documentation est une passe post-refacto, et non une permission de reporter les contrats de champs ou les mises à jour obligatoires des appelants aux sous-lots ultérieurs.
