# Plan Directeur Unifié d’Architecture et de Refactorisation (Autonome)

> Document autonome consolidant l’audit technique et le séquencement des lots du refactor du floutage des nameplates Rocket League. L1.1, L1.2, L1.3, L2.0, L2.1, L2.2 et L2.1b sont réalisés selon les validations consignées; L2.1b est **validé (run réel OK)**. E2/CT-1 et le lot continuité CT-2/CT-3/CT-4 sont **validés par run réel**; la précondition runtime de L3.1 est donc satisfaite. Le lot R3, L3.1 et L4.1 sont **validés par run réel (2026-12-12)**. Pour L4.1, les compteurs `slow_result_stale_total`, `slow_result_nonmonotonic_total`, `slow_generation` et `a1_*` ont été observés lors d’un run réussi. Le prochain lot est L5.1T (après L5.1a). Les autres travaux restent à faire sauf statut explicite.
> **Guide d’onboarding développeur & conventions d’adaptation**
>
> - **Lire et exécuter :** suivre strictement la séquence de sous-lots L1 → L8 indiquée ci-dessous (y compris l’ordre exact L4.1 → L5.1a → L5.1T → L5.1b → L5.1c → L4.2). Chaque sous-lot est un commit exécutable. Les ARB-1 à ARB-16 sont des contrats bloquants : ne pas coder un lot qui les contourne. Chaque gate de clôture exige tests pertinents et validation visuelle de sa checklist; preuves absentes restent « non vérifiables ».
> - **Références d’implémentation :** constantes numériques, noms de champs/méthodes et signatures des blocs « Spécifications bas niveau & invariants (référence d’implémentation) » sont des valeurs cibles de référence. Les adapter aux conventions du code réel si nécessaire, sans violer les invariants mathématiques, l’ordre des transformations, la monotonie des identifiants ni les règles de concurrence/propriété. Aucune adaptation ne réintroduit un contrat temporaire rejeté. Les paramètres chiffrés ci-dessous qui ne sont pas calibrés sont des valeurs par défaut à calibrer (RuntimeConfig, ou configuration du composant concerné); des micro-arbitrages auront lieu lors de l’intégration.
> - **Pourquoi cette architecture :** pipeline hybride sur flux de jeu de type Rocket League : un Fast Path temps réel maintient une sortie à faible latence, tandis qu’un Slow Path OCR/détection asynchrone confirme les identités. La latence et le retard accumulé comptent; une erreur de frame ou une course peut laisser fuiter une zone sensible, et les buffers, événements, handles ou allocations cumulés menacent la stabilité des longues sessions.

## 1. Conventions & glossaire

- **ARB-n** : identifiant d’un arbitrage de ce document; ARB-1 à ARB-8 sont les arbitrages de séquencement/contrat, ARB-9 à ARB-16 intègrent des décisions héritées.
- **Lx.y** : sous-lot/commit autonome (par exemple L4.2); **L1…L8** désigne les lots. Les lots constituent l’unique référentiel de séquencement.
- **A*, P*, I*, D*, PH*, W*** : identifiants de points de suivi répertoriés en section 4; ils ne désignent pas des arbitrages ni des lots. Ils restent inchangés, notamment D2 (`target_fps=120`) et les points `PH` (par exemple PH0.1). Les identifiants de contraintes C1–C6 sont définis dans la fiche L1.2.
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

### Règles générales — timestamps absents

- **TS-1 — Timestamp absent :** on ignore l'opération et on incrémente un compteur dédié (un compteur nommé par opération), jamais de valeur de repli.
- **TS-2 — Sentinelles :** absent = `None`.

| Contrat                    | Champs                                                                         |
| -------------------------- | ------------------------------------------------------------------------------ |
| Déjà `None`                | `last_fast_frame_ts`, `lost_since_tick_frame_ts`, `lost_since_detect_frame_ts` |
| `0.0` → `None` via CT-3    | `last_slow_frame_ts` (`Mask`, `FastMaskView`)                                  |
| `0.0` par défaut; à revoir | Champs de frame listés ci-dessous; voir détails juste après le tableau.        |
| Obligatoire                | `last_detected_frame_ts`                                                       |

- Les sentinelles numériques et les gardes `template_capture_frame_ts > 0` dans `threads/fast_track_thread.py` (env. emplacement de code, 326–337, 367–387) restent à revoir en L5.1c. Les champs concernés sont `template_capture_frame_ts`, `last_matched_tick_frame_ts`, `created_frame_ts` et `last_seen_detect_frame_ts`; ne pas modifier leurs défauts dans ce lot.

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
- **ARB-14 — Cycle de vie et floutage.** En L4.2, `PENDING` n’est jamais flouté; une création Slow compte comme première détection (`confirm_after <= 1` crée directement `CONFIRMED`, sinon `PENDING`). Fast ne confirme ni ne réactive. Le contrat de rapports Fast livré en L5.1a suit strictement `force_lost`: `PENDING` et `CONFIRMED` peuvent passer à `LOST`; les autres états ne changent pas. Toute suppression émet une seule fois `REMOVED` avec un motif (motifs définis en L4.2); `REMOVED` est un événement, jamais un état de masque. La purge d’un `LOST` expiré reste distincte de sa transition en `LOST`. Les règles lifecycle détaillées, la grâce par masque A6.2, le drain atomique, la priorité d’éviction et les transitions de suppression sont intégrés ensemble en L4.2. Le snapshot Fast exclut `LOST`; bypass NCC pour les masques suspects relève des décisions d’intégration L4.2.
- **ARB-15 — Slow vide et génération Fast (décision héritée, correspondance en annexe).** Un résultat Slow vide qui passe le contrôle de fraîcheur est frais: L4.1 incrémente `slow_generation` et invalide ainsi les résultats Fast antérieurs, sans appliquer de détections ni provoquer de perte immédiate. Il alimente le suivi A1 en observation; l’enforcement du voile plein écran reste différé à L6.1 après validation visuelle. Les masques demeurent régis par l’échéance ARB-16 ou le garde-fou Slow-gap des états non confirmés; `max_slow_age_s` reste applicable.
- **ARB-16 — Échéance de passage en LOST (dérogation temporaire jusqu’à L5.1b).** La cible est `expire_at = max(last_slow_frame_ts + lost_after_s, last_fast_frame_ts + fast_lost_after_s)`, en omettant le terme Fast si `last_fast_frame_ts is None`; comparer à la frame, sans horloge murale. Cette échéance gouverne exclusivement le passage en `LOST`, pas la purge d’un masque déjà `LOST`. La purge demeure `lost_since_tick_frame_ts + expire_after_lost_s` selon ARB-14. Jusqu’à la fin de L5.1b, le passage en `LOST` reste le comportement historique `last_matched_tick_frame_ts + lost_after_s`, évalué par `is_elapsed`: les matchs Fast rafraîchissent `last_matched_tick_frame_ts` mais ne rafraîchissent pas `last_slow_frame_ts`; appliquer maintenant la formule ARB-16 ferait perdre plus tôt les masques suivis seulement par Fast. L5.1b retire cette dérogation et applique la formule d’échéance sur la première frame où `frame_ts >= expire_at`. `is_elapsed` est conservé partout, notamment pour la purge et le garde-fou de dérive Fast/Slow; il n’est pas remplacé par des comparaisons brutes. Les états non confirmés et le garde-fou `unconfirmed_max_slow_gap_s` restent régis par ARB-14, appliqué en L4.2. Appliquer `lost_after_s <= fast_max_drift_s + fast_lost_after_s`.

### Journal des décisions et points ouverts

- **H-capture — hypothèse de travail :** Aucune source ne renvoie une image répétée avec un nouvel horodatage. Ce n’est pas vérifié pour dxcam. On l’accepte pour ne pas faire diverger le plan. À réexaminer si on observe un flou décalé ou figé avec dxcam. Un script de test dédié main_freeze.py, couvrant toutes les sources, permettra de la vérifier si besoin.

- **Temps métier (L1.1).** Tout le temps métier passe par `frame_ts`, l’horodatage de la frame d’origine. Les usages de `time.perf_counter()` pris au moment du traitement pour `last_matched_tick_frame_ts`/TTL (`tracker/registry.py`, `tracker/tracker.py` et `core/mask.py`) sont remplacés par `frame_ts`. `is_elapsed` ramène un écart négatif à 0 : la durée n’est pas écoulée (choix conservateur pour la confidentialité, flouter trop plutôt que pas assez). `is_elapsed` reste pure; les petits compteurs thread-safe injectés `negative_dt_total` et `missing_ts_total` sont lus/publiés par bench; aucun état global. Si un `frame_ts` requis est absent, Slow/tick/expiration registry ignorent l’opération sans mutation ni expiration, conservent les masques, incrémentent `missing_ts_total` et émettent un warning rate-limité. Exception documentée et résolue en L2.2 : `event_ts` lifecycle reste `time.perf_counter()`, à usage diagnostique uniquement, hors temps métier; voir § « L2.2 — identité lifecycle par frame ».
- **Identité d’événement Fast (L2.2).** Dès L2.2, Fast transmet le `frame_id` de la frame traitée; `force_lost` et les événements `CONFIRMED`/`LOST` émis par Fast ont un vrai `event_frame_id`. Ce code est temporaire et supprimé en L5.
- **Reload à chaud.** Le chemin de reload dans `main.py` est désactivé en L1.1; l’appel de secours `FastTrackThread.maybe_reload()` persiste jusqu’à son commentaire en L1.2. La coordination, `FastTrackConfig` et le snapshot par cycle sont reportés à L8.2.
- **`event_ts` diagnostique (décision résolue en L2.2).** Conserver l’horodatage `time.perf_counter()` de l’événement lifecycle comme diagnostic uniquement, sans le faire passer pour un timestamp métier/capture; décision détaillée dans § « L2.2 — identité lifecycle par frame ».
- **`frame_ts` absent (L1.1).** Ne pas lever d’exception pour absence de `frame_ts` dans Slow/tick/expiration registry: sauter la mise à jour, laisser les masques et expirations inchangés, compter dans un `MissingTimestampCounter` instance-owned/thread-safe injecté et publier `missing_ts_total` depuis Tracker vers bench; warning rate-limité. Même instance réutilisée par Tracker et MaskRegistry.
- **Compteur retenu.** Compteur distinct `MissingTimestampCounter` plutôt que généraliser `NegativeDtCounter`: plus petit changement, sémantique explicite et même modèle d’injection/lecture thread-safe.
- **Points ouverts.** La valeur de `dt_cap` et la répartition des validations sont définies en L1.2. Les motifs `REMOVED` sont à fixer en L4.2. Le plafond `matchTemplate` est à décider en L7.1; la taille du ring et les copies de frames restent à décider en L7.2. Aucun `Event` Slow n’est ajouté en L3.1, car `seq` suffit. `CaptureThread.target_fps` est obligatoire et dérive de `runtime.capture.capture_fps` dès L1.2.
- **Journal L1.2 — décisions consolidées (2026-12-04; remplace les entrées L1.2 du 2026-12-03).** **A1 — validation/assemblage.** `CaptureConfig.validate(values: dict)` et `TrackerConfig.validate(values: dict)` sont des `classmethod` qui valident les valeurs brutes et retournent `list[str]`; leurs `__post_init__` appellent cette validation et lèvent `ValueError` pour une construction invalide isolée. `build_runtime_config(flat)` recueille d’abord les validations locales, puis les règles croisées C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s`, et lève une seule `ConfigError` agrégée avant de publier `RuntimeConfig`, dataclass frozen `{capture: CaptureConfig, tracker: TrackerConfig}`. `CaptureRuntime` est supprimé. **A2-L1.2.** Refuser `bool` là où un entier est attendu (`screen_w/h`, `capture_fps`, index, etc.). **A3.** Le builder convertit `source_priority` en tuple; le champ est `tuple[str, ...]` et la validation de `capture/config.py` est adaptée en conséquence. **A4.** Les erreurs portent le chemin YAML réel (par ex. `masks.motion.dt_cap`, `capture.cv2.device_name`); une table unique « champ → chemin YAML → défaut éventuel » dans `config/config.py` fait autorité, y compris pour les clés tracker sous `tracker.*`, `masks.*` et `masks.motion.*`. **A5.** L’absence de défaut dans cette table rend la clé obligatoire. Les six clés A8 (`fast_max_drift_s`, `fast_lost_after_s`, `lost_after_s`, `dt_cap`, `capture_gap_s`, `max_slow_age_s`) et `screen.capture_fps` sont sans défaut; les autres clés capture conservent leurs défauts actuels, déplacés des `default_factory` vers cette table. Supprimer `from config import cfg` de `capture/config.py`. **A6.** `TrackerConfig` est `frozen` dès L1.2; convertir `weights_source_*` en tuples dans le builder, sans `object.__setattr__`. Aucune mutation après création n’a été constatée; `Tracker.reload_config` remplace la référence. **A7 — C1 stricte et contrôle des valeurs.** C1 et C6 ne sont pas couplés : selon les valeurs, C6 peut échouer à l’égalité permise par C1; ce comportement est accepté. `fast_lost_after_s > fast_max_drift_s`; le YAML fourni contient respectivement `1.2` et `0.5`, donc respecte strictement C1. Il contient aussi `max_slow_age_s: 0.5` (déjà présent; ne pas modifier le YAML). C1/C2/C3/C6 sont appliquées en L1.2; `dt_cap=0.35` reste inchangé et la règle provisoire `dt_cap >= capture_gap_s` est retirée en L7.1 à l’activation de C4. **A8 — appel résiduel.** Commenter l’appel `maybe_reload()` dans la boucle de `FastTrackThread` (environ emplacement de code) en L1.2; par conséquent, ne pas décrire avant cela le reload comme entièrement gelé. Le reload déclenché par `main.py` est désactivé en L1.1, mais l’appel de secours interne à Fast subsiste jusqu’à ce commentaire; le reload coordonné et le snapshot par cycle ne seront réactivés qu’en L8.2. **A9.** `FastTrackConfig`, qui lit encore `cfg`, est hors du snapshot RuntimeConfig et n’est pas touchée en L1.2; la traiter explicitement en L8.2 avec les méthodes `maybe_reload` de Tracker et de FastTrackThread. **A10.** Ajouter `capture/tools/test_sources.py` au périmètre L1.2 et y construire la configuration par `build_runtime_config(cfg.flat).capture` plutôt que `CaptureConfig()`. `main_freeze.py` reste inchangé, mais figure dans les tests de démarrage à vérifier. **Décisions compatibles fusionnées de l’ancien journal.** `main.py` appelle le builder une seule fois sur la configuration aplatie et journalise l’erreur agrégée avant `SystemExit(1)`; `CaptureThread.target_fps` vient obligatoirement de `runtime.capture.capture_fps`; `SourceSelector.resolve(config: CaptureConfig)` exige un argument. Importer `CaptureConfig` localement dans le builder pour éviter le cycle avec `capture/__init__.py` (note non-arbitrage: ne pas « corriger » cet import local); annoter `RuntimeConfig` via `TYPE_CHECKING` si nécessaire. `wgc.window_name=None` est accepté si `wgc.target == "monitor"`. C4 (`dt_cap >= max_slow_age_s`) reste reportée à L7.1, où sa valeur doit être décidée/calibrée et testée en jeu; C5 (`fast_max_drift_s < unconfirmed_max_slow_gap_s`) et `unconfirmed_max_slow_gap_s=1.0` restent reportés à L4.2 avec ARB-14. `max_slow_age_s=0.5` est consommée en L4.1; `capture_gap_s=0.25`; les valeurs de départ sont `fast_max_drift_s=0.5`, `fast_lost_after_s=1.2`, `lost_after_s=1.2`, `dt_cap=0.35`. Les validations C1/C3/C6 sont locales à `TrackerConfig`; C2 et la contrainte provisoire sur `dt_cap` sont croisées et agrégées par le builder. **Reliquats temporels (L1.2; L1.1 n’est pas rouvert).** Traiter en L1.2 les calculs temporels hors `is_elapsed` listés ici. Dans `tracker/tracker.py` emplacement de code, remplacer le test brut de la dérive `fast_ts - last_slow_frame_ts` au seuil par `is_elapsed` ou une logique cohérente avec inégalité stricte `fast_lost_after_s > fast_max_drift_s`; compter les écarts négatifs via `NegativeDtCounter`. Lors du lot CT-3, auditer ce calcul pour le cas `last_slow_frame_ts is None` avant d’effectuer toute soustraction. Dans `tracker/motion.py`, écrêter le `dt` de prédiction à `[0, dt_cap]`, sans extrapolation arrière; commentaire corrigé. Dans `core/mask.py` emplacement de code, expliciter et uniformiser les latences diagnostiques négatives : compter l’écart, conserver la valeur brute diagnostique et documenter le contrat, sans incidence sur la logique métier. **Commentaire lifecycle (L1.2).** Dans `bench/lifecycle.py` emplacement de code, remplacer la description erronée « epoch s » de `event_ts` par « horloge monotone, diagnostic uniquement »; ce champ n’est pas un temps métier. Ajouter ces quatre fichiers au périmètre L1.2. Le contrat TS-2 de valeurs absentes inclut également `last_slow_frame_ts=None` jusqu’à la première mise à jour Slow (CT-3).\*\*
- **Constat temporel antérieur réaffecté à L1.2.** La dérive Fast (`tracker.py:<fonction>`) n’est plus une tâche L2.2 : L1.2 la traite avec `is_elapsed` ou une logique cohérente avec `fast_lost_after_s > fast_max_drift_s`, compte les écarts négatifs et vérifie le cas frontière. L1.1 demeure appliqué/vérifié.
- **Constat à traiter en L7.1 — amortissement (2026-12-03).** Dans `motion.py:<fonction>` et `motion.py:<fonction>`, l’amortissement emploie `abs(dt)` sans plafonnement par `dt_cap`; corriger/calibrer ce comportement dans le lot qui modifie `motion`.

### Identifiants du lot continuité / transition

Les identifiants normatifs de continuité et transition utilisent le préfixe CT. Les anciens repères informels de travail sont remplacés par les descriptions suivantes :

- La correction de E2 réinitialise `lost_since_detect_frame_ts` au match; identifiant normatif : CT-1.
- La règle de continuité et l’accessor unique sont définis par CT-2.
- La valeur `None`, l’audit des usages et la création registry/bank sont définis par CT-3.
- L’invariant LOST, son instrumentation et sa validation avant L3.1 sont définis par CT-4.
- Le lot dumper traite `frame_ts`, le format des records et l’ordre d’émission sous CT-5.

Les identifiants CT-1 à CT-5 sont les seules références normatives des cinq sujets de continuité/transition; le diagnostic `event_ts` et l’absence de `frame_ts` sont traités séparément dans le journal des décisions.

**Correspondance des règles de timestamps (arbitrage L2.0) :**

| Identifiant actuel | Ancien repère | Contrat                                                                                                        |
| ------------------ | ------------- | -------------------------------------------------------------------------------------------------------------- |
| TS-1               | —             | Timestamp absent : ignorer l’opération et incrémenter un compteur nommé par opération; aucune valeur de repli. |
| TS-2               | —             | Sentinelles : absent = `None`.                                                                                 |

## 3. Ordre des lots

Chaque `Lx.y` est un commit autonome, l’application tourne à l’issue du commit et la validation visuelle est le critère de clôture. Les sous-lots sont ordonnés pour limiter les contrats temporaires. Tous les points sources gardent leurs identifiants originaux; le statut et la référence de code sont dans le registre de la section 4.

**Ordre d’exécution exact :** L1.1 → L1.2 → L1.3 → L2.0 → L2.1 → L2.2 → L2.1b → E2 (CT-1) → lot continuité CT-2/CT-3/CT-4 instrumenté sans fail-fast → R3 (lecture Bench synchronisée, validé par run réel le 2026-12-12) → L3.1 (validé par run réel le 2026-12-12) → L4.1 (validé par run réel le 2026-12-12; compteurs Slow/A1 observés) → L5.1a (prochain lot : Fast proposeur / écrivain unique) → L5.1b → L5.1c → L4.2 (cycle lifecycle/drain intégral) → L6.1 → L7.1 → lot dumper L7.2 (CT-5) → L8.1 → L8.2 → L8.3. L4 est donc volontairement livré en deux sous-lots autour de L5 afin d’éviter que les transitions lifecycle précèdent l’application Fast exclusivement par `main`; l’application tourne après chaque commit. L’invariant LOST est instrumenté sans exception; sa validation par run réel a précédé L3.1.

**Prochaines étapes :** L2.1b, E2/CT-1, le lot continuité CT-2/CT-3/CT-4, R3 et L3.1 sont **validés par run réel** (R3 et L3.1 le 2026-12-12); la précondition CT-4 de L3.1 est satisfaite. **L4.1 est validé par run réel le 2026-12-12; les compteurs `slow_result_stale_total`, `slow_result_nonmonotonic_total`, `slow_generation` et `a1_*` ont été observés. Le prochain lot est L5.1a**, puis L5.1b, L5.1c et L4.2 selon l’ordre de séquencement. Le lot dumper CT-5 est rattaché à L7.2. La séquence complète figure ci-dessus.

**Points ouverts/à suivre encore consignés au plan :** P09 demeure Non conforme/à faire et est affecté à L8.2 (après P07/L5), avec reconstruction coordonnée et snapshot cohérent par cycle; FastTrackConfig et les reloads de Tracker/Fast sont explicitement reportés à cette fiche. P05.2 est clos avec L1.1 : base de temps commune vérifiée sans réserve (cv2, dxcam, mss et wgc utilisent perf_counter(); frame_ts est transmis sans modification jusqu’à la sortie). La fiche L1.1 indique `core/mask.py` et `bench/bench.py` vérifiés; le commit 2 valide les changements latence négative de `core/mask.py` selon la déclaration utilisateur. `bench/bench.py` n’est pas dans les fichiers des deux commits L1.2; aucune nouvelle vérification de ce fichier n’est rapportée pour L1.2. Les statuts de validation runtime restent fondés sur les déclarations utilisateur, non rejouées indépendamment ici. Le risque de confidentialité des masques `LOST` non floutés reste OUVERT. Autres éléments explicitement ouverts ou différés dans le plan : motifs REMOVED à définir en L4.2, plafond de `matchTemplate` à décider en L7.1, taille du ring et politique de copies de frames à décider en L7.2, P08.1 (Partiel/ouvert, décision notification après profilage), P02.2/P03.4 (Non vérifiables sans preuves runtime), P06 (Partiel), ainsi que P05.4/P08 et les lots restants des phases L2–L8 à exécuter.

### L1 — Base de temps, RuntimeConfig complet et cohérence des paramètres

**Points rattachés :** P05.2, A5.1, A5.2, A5.3, A8 (contraintes temporelles), A8.1, W2-c, W2-d, D2, P05.7.1, P09 (contrat RuntimeConfig en L1; après désactivation du chemin main en L1.1 et commentaire de l’appel Fast en L1.2, reload coordonné et snapshot par cycle reportés à L8.2).

**Sous-lots / commits :**

- **L1.1** — P05.2, `core/timebase.py`, règles temporelles et audit complet; désactiver le chemin de reload depuis `main.py` jusqu’à L8.2. L’appel de secours `maybe_reload()` dans FastTrackThread subsiste jusqu’à son commentaire en L1.2.
- **L1.2** — Assembler les domaines dans `RuntimeConfig` frozen `{capture: CaptureConfig, tracker: TrackerConfig}` avec `build_runtime_config(flat)`; activer C1, C2, C3 et C6, garder `dt_cap=0.35` avec contrôle croisé provisoire `dt_cap >= capture_gap_s`, et utiliser `screen.capture_fps` comme source unique de cadence. `main.py` appelle le builder une fois et gère `ConfigError`; traiter aussi les reliquats temporels et le contrat TS-2 sans rouvrir L1.1. FastTrackConfig et les méthodes de reload restent hors snapshot jusqu’à L8.2.
- **L1.3 — Assainissement de la capture (réalisé).** Contrat de frame : `uint8`, 3 dimensions, RGB (contrat existant inchangé), avec 3 canaux; l’ordre ne peut pas être vérifié par la shape. Résolution de référence : la résolution de référence vient de `CaptureConfig.screen_w/screen_h` (mappés depuis `screen.width`/`screen.height`); après `source.start()`, `CaptureThread.start()` exige l’annonce exacte de `(largeur, hauteur)` et échoue au démarrage sinon. Chaque frame est ensuite contrôlée contre cette même référence. Les contrôles de forme/résolution propres aux sources ont été retirés; elles exposent toutes `resolution` selon le contrat de base. Le seuil d’erreurs de capture invalide provoque `stop_reason="invalid_frame"`, distinct de `max_errors` (réservé aux erreurs source). Une frame rejetée n’est jamais publiée et ne fait pas avancer `frame_id`. Le streak n’est réinitialisé qu’après validation réussie; chaque frame invalide l’incrémente. Les logs d’écart sont limités au premier écart puis aux changements de cause, sans limiter le comptage. Le ring de `CaptureThread` relève de L7.2 et n’est pas modifié en L1.3. Le timestamp reste `perf_counter()` au moment où l’image devient disponible; pour WGC, à l’arrivée au callback, sans déplacement. Une frame invalide est rejetée avant le pipeline et son seuil d’arrêt est présenté par `main.py` comme `ERROR` runtime.

**Périmètre / résultat L1.1–L1.2 (déjà livré; détails dans les fiches dédiées) :** Créer `core/timebase.py` avec `is_elapsed` et le compteur `negative_dt_total`; auditer exhaustivement les champs/horloges. L1.2 crée le `RuntimeConfig` simple dans `config/config.py` après agrégation des configurations capture/tracker; `build_runtime_config` collecte les contrôles croisés C2 et `dt_cap >= capture_gap_s`. `main.py` assure l’appel unique au builder et le branchement; les fichiers de configuration capture/tracker, le sélecteur et le thread de capture sont également au périmètre L1.2. Le chemin de reload `main.py` est désactivé en L1.1; l’appel résiduel Fast est commenté en L1.2; aucun reload coordonné ni snapshot complet par cycle n’est publié avant L8.2. Le builder et ses validations/refus sont réutilisés alors au démarrage et au reload. Appliquer strictement `fast_lost_after_s > fast_max_drift_s`; rendre le paramètre `CaptureThread.target_fps` obligatoire avec la valeur `screen.capture_fps: 120` et supprimer le défaut caché 120 du constructeur `CaptureThread`. Garder `dt_cap=0.35` sans changement et appliquer provisoirement `dt_cap >= capture_gap_s` dans `build_runtime_config`. Déclarer `tracker.lifecycle.max_slow_age_s = 0.5` (à calibrer) dès L1.2; elle sera consommée par le rejet Slow trop vieux en L4.1. Ne pas déclarer `unconfirmed_max_slow_gap_s` avant L4.2. Le point source D2 reste un identifiant de suivi distinct des arbitrages ARB-\*.
**Fichiers touchés (références du document source) :** pour L1.1, `tracker/registry.py`, `tracker/tracker.py`, `tracker/motion.py`, `bench/bench.py` (vérifié), `capture/base.py`, `core/timebase.py` et `core/mask.py` (vérifié). Statut L1.1 : vérifié sans réserve; voir le contrat de base de temps dans la fiche L1.1. Les reliquats temporels et le contrat TS-2 relèvent de L1.2 sans rouvrir L1.1. Pour L1.2, voir la fiche dédiée et le journal unique. `config/config.yaml` ne change pas : `max_slow_age_s: 0.5` y est déjà présent.
**Dépendances :** P01/P03/W2-c/W2-d et configuration de capture déjà présentes; l’audit P05.2 précède toute règle/helper. `build_runtime_config(flat)` collecte les validations locales sur valeurs brutes, puis agrège C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s` avant de construire les objets. Les validations `classmethod validate(values) -> list[str]` sont aussi appelées par `__post_init__`, qui lève `ValueError` pour une construction isolée invalide; le builder produit une seule `ConfigError` agrégée. Aucun contrôle croisé ne doit être dupliqué ailleurs.
**Checklist visuelle (écran / sortie observable) :** Capture, attente et cadence demeurent cohérentes; l’écran reste sur le dernier buffer déjà flouté en absence de frame. Le temps métier, notamment `last_matched_tick_frame_ts`/TTL, utilise `frame_ts` de la frame d’origine; un écart négatif ramené à 0 n’expire pas le masque. Configuration valide : l’application démarre et continue; toute violation des contraintes activées en L1.2 (C1, C2, C3, C6 et règle provisoire `dt_cap >= capture_gap_s`) est collectée par le builder puis refusée par une seule `ConfigError`. L8.2 réutilisera le builder pour le reload coordonné. Vérifier les tests de démarrage, dont `main_freeze.py` sans le modifier.
**Risques / effets de bord :** respecter l’autorité de chaque configuration de domaine et sa validation locale; `build_runtime_config` réalise le mapping, l’assemblage et la collecte des violations croisées. Cela n’empêche pas les validations de chaque domaine d’être exécutées à la construction isolée. Un contrôle incomplet peut rejeter une configuration valide; pas de substitution temporelle implicite ni comparaison temporelle brute hors exception event_timeout_s. Vérifier la désactivation du reload main en L1.1 et le commentaire de l’appel Fast en L1.2; `negative_dt_total` ne doit dépendre d’aucun état global.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L1 capture / configuration

- **Contrat de source (mise à jour L1.3).** `GrabStatus` canonique : `OK`, `NO_NEW_FRAME`, `ERROR`, `CLOSED` (ne pas renommer `ERROR` en `TRANSIENT_ERROR`; ce dernier n’est pas le contrat source). `GrabResult` transporte `frame` et `frame_ts` pour `OK`; `frame_ts` est l’instant monotone où l’image devient disponible pour le programme, `perf_counter()`; pour WGC, à l’arrivée du callback. Chaque backend intercepte ses exceptions et retourne `ERROR`; fermeture terminale distincte. La source annonce `resolution` sous forme `(largeur, hauteur)` via le contrat commun de `capture/base.py`. Les statuts de l’attente A3 (`FRAME`, `TIMEOUT`, `STOPPED`) sont un autre enum.
- **Sonde et tolérance.** Compter une capture seulement sur `OK`; `NO_NEW_FRAME` entraîne une attente bornée (le sélecteur attend 5 ms en probe; le worker capture conserve son délai propre), sans avancer `frame_id` ni streak. `CLOSED` échoue/arrête immédiatement. Une erreur de source `ERROR` incrémente le streak et, au seuil configuré `max_consecutive_errors`, arrête avec `stop_reason=max_errors`. Une frame `OK` mal formée ou ayant une résolution incorrecte incrémente le même streak; elle est rejetée, et au seuil l’arrêt est `stop_reason=invalid_frame`. Seule une frame `OK` validée remet le streak à zéro. `NO_NEW_FRAME` ne le modifie pas. Dans les deux arrêts, l’attente est notifiée `STOPPED`.
- **Nuances backend (résolution, L1.3).** Référence unique : configuration `screen.width`/`screen.height` → `CaptureConfig.screen_w/screen_h`; la source ne choisit pas la résolution attendue. cv2 annonce les dimensions réellement lues par `VideoCapture` (d’abord les valeurs retournées par `CAP_PROP_FRAME_WIDTH/HEIGHT`, puis dimensions effectives de frame); MSS annonce `width/height` du moniteur sélectionné; DXCam annonce les dimensions de sa première frame reçue (y compris pendant la probe), réinitialise cette annonce au redémarrage et actualise depuis chaque frame; sa sortie RGB est conservée sans conversion; WGC annonce les dimensions de la frame reçue dans le callback. `CaptureThread.start()` compare l’annonce à la configuration; sa validation par frame est l’autorité en fonctionnement. RGB est contractuel mais non vérifié par la shape. WGC associe frame, timestamp et séquence sous le même verrou et signale `CLOSED`. Pour les images répétées, voir H-capture. cv2/MSS peuvent rendre une image à chaque appel et surestimer le FPS; distinguer un flux fini arrivé à EOF d’une caméra live, sans ajouter mode fichier/`video_fps` sans contrat explicite. La whitelist actuelle est `("dxcam", "cv2", "mss", "wgc")`; aucun contrat GDI n’est établi ici.
- **RuntimeConfig.** `config/config.py` assemble `CaptureConfig` + `TrackerConfig` depuis la configuration aplatie dans `build_runtime_config(flat)`; cette fonction réalise le mapping YAML→RuntimeConfig et collecte les contrôles croisés capture/tracker C2 (`max_slow_age_s > capture_gap_s`) et `dt_cap >= capture_gap_s` jusqu’à L7.1. Même builder et mêmes refus au démarrage et au reload coordonné futur; le reload déclenché par `main.py` est désactivé en L1.1, mais l’appel interne `FastTrackThread.maybe_reload()` n’est commenté qu’en L1.2. FastTrackConfig et les méthodes `maybe_reload` restent hors snapshot jusqu’à L8.2. `main.py` appelle le builder une fois au démarrage puis branche la configuration. `CaptureThread.target_fps` est obligatoire et dérive de `screen.capture_fps: 120` via `runtime.capture.capture_fps`, sans défaut caché dans le thread. Un `TrackerConfig` ou un `CaptureConfig` construit seul reste validé pour ses contraintes locales (tests/bench). `CaptureConfig` demeure l’autorité de ses clés; respecter les lots/formules A8.

### L1.3

**Statut : TERMINÉ — implémentation; py_compile de tous les `.py` de `outputs` effectué à cette révision. Test Windows matériel/runtime non exécuté ici.**

**Contrats livrés.** Frame valide = `numpy.ndarray`, `uint8`, 3 dimensions, RGB (contrat existant inchangé), 3 canaux; l’ordre RGB est déclaratif, non inféré. Référence de résolution = `CaptureConfig.screen_w/screen_h` (source YAML `screen.width`/`screen.height`), annoncée par chaque source et comparée au démarrage; la forme réelle de chaque frame est ensuite comparée à la configuration dans `CaptureThread` avant publication. `frame_ts` date la disponibilité pour le programme (`perf_counter()`; arrivée du callback WGC, non déplacé). Une frame invalide n’est pas publiée et `frame_id` ne progresse pas. Le streak ne se remet à zéro qu’après une frame validée; au seuil invalide, `stop_reason="invalid_frame"`, distinct de `max_errors`. Journalisation au premier écart et à chaque changement de cause. Le ring de `CaptureThread` est réservé à L7.2, non modifié ici.

**Annonce résolution par backend.** cv2 annonce les valeurs lues par `CAP_PROP_FRAME_WIDTH/HEIGHT`, puis actualise avec les dimensions de la frame; MSS annonce `width/height` du moniteur sélectionné; DXCam et WGC n’ont pas de résolution annoncée juste après `start()`: DXCam la fixe à la première frame retournée par `get_latest_frame()` et l’actualise ensuite, WGC la fixe au callback de la première frame et l’actualise ensuite. DXCam réinitialise la valeur au redémarrage. Pour DXCam/WGC, si l’annonce est absente juste après `source.start()`, `CaptureThread.start()` appelle lui-même `grab()` jusqu’à `capture.probe_timeout_s` (défaut 3 s). `CLOSED` interrompt la sonde; seul un résultat `OK` avec résolution annoncée la valide et est conservé comme `_initial_result`; les autres résultats non terminaux sont suivis d’un `sleep(0.005)`. Si aucune annonce utilisable n’apparaît à l’échéance, ou si la résolution ne correspond pas à la configuration, le thread arrête la source, pose `stop_reason="invalid_frame"` et lève `RuntimeError`. En cas de succès, le worker consomme d’abord `_initial_result`, donc cette frame ne fait pas l’objet d’un second appel `grab()`.

**Fichiers modifiés :** `capture/base.py`, `capture/cv2_source.py`, `capture/mss_source.py`, `capture/dxcam_source.py`, `capture/wgc_source.py`, `threads/capture_thread.py`, `main.py`. **Validation à cette révision :** `py_compile` de tous les `.py` de `outputs`; pas de validation runtime/visuelle sur les quatre backends. Le test unitaire sans backend Windows mentionné dans l’historique n’a pas été relancé ici. Les consommateurs utilisant `cv2.COLOR_RGB*` restent cohérents avec le contrat RGB existant et n’ont pas été modifiés.

### L2 — Temps de frame, FrameContext et identité des événements

**Points rattachés :** I1. A9.1/A9.2 relèvent de L2.1 livré; A9.1a/P05.7.5 et `event_frame_id` sont livrés en L2.2.

**Sous-lots / commits :**

- **L2.0 — I1 (clos, testé par l’utilisateur).** Retrait des substitutions timestamp implicites vérifiées et omission/comptage des opérations dont le timestamp requis est absent; comportement LOST inchangé. L’utilisateur confirme que L2.0 a été testé sans bug ni régression. Aucun renommage dans ce sous-lot.
- **L2.1 — renommage mécanique (livré).** Renommer les attributs, copies FastMaskView, accesseurs/lecteurs/écrivains, noms de clés JSON bank et lifecycle pour les champs concernés, et `snap_wall_ts`; zéro changement de logique. L’identité `Mask.frame_id` devient `last_detected_frame_id`; le record LifecycleRecord/dumper utilise `event_frame_id` depuis L2.2; `Mask.last_detected_frame_id` reste une provenance distincte.
- **L2.1b — FrameContext (validé (run réel OK)).** Contrat et portée détaillés dans la fiche de sous-lot ci-dessous.
- **L2.2 — P05.7.5 / event_frame_id.** `event_frame_id: int` obligatoire final; adapter tous les appels lifecycle et le dumper dans le même commit; migration distincte du renommage L2.1.

**Décisions et résultat par lot :** I1 concerne l’usage cohérent des temps de frame et l’absence de substitutions timestamp implicites. L2.0 est clos : l’utilisateur l’a testé et confirme l’absence de bug/régression. Ses substitutions timestamp implicites confirmées ont été retirées; une entrée requise à `None` est ignorée et comptée, sans mutation du masque. L2.1 est une migration mécanique : les noms décrivent la source/sémantique, y compris les clés JSON sérialisées, sans modifier la logique. La table nomme chaque champ et son sens/source. `last_fast_frame_ts` garde le défaut `None`, sans écriture. La référence de continuité est la dernière mise à jour Slow, sinon la détection initiale; elle est portée par l’accessor `Mask.continuity_ref_frame_ts`. Les deux timestamps ne sont pas fusionnés car le Fast path diverge du Slow (temps/mise à jour et flux d’application distincts). L2.2 fixe l’identité lifecycle `event_frame_id`; L2.1b la conserve et introduit le transfert typé du contexte sans changer ce contrat.

**Transition et expiration :** ARB-16 reste provisoirement dérogé jusqu’à L5.1b : transition en `LOST` selon `last_matched_tick_frame_ts + lost_after_s`, évaluée par `is_elapsed`. Les matchs Slow/Fast rafraîchissent ce temps de tick; Fast ne rafraîchit pas `last_slow_frame_ts`. La purge d’un masque déjà `LOST` reste `lost_since_tick_frame_ts + expire_after_lost_s`, par `is_elapsed`. En L5.1b, lever cette dérogation et appliquer la formule ARB-16 (référence Slow/Fast) à la frame; la purge ne change pas. Règle de continuité : « référence de continuité = dernière mise à jour Slow, sinon détection initiale ». `Mask.continuity_ref_frame_ts` est l’unique accessor de cette référence : renvoie la dernière mise à jour Slow si elle existe, sinon la détection initiale; si aucune mise à jour Slow n’existe, `last_slow_frame_ts` vaut `None` (contrat TS-2). Ne pas confondre dernier match tick (Fast ou Slow), détection initiale et dernière mise à jour Slow.

**Critères de test :** en L2.0, `LOST` survient et est purgé comme avant; None aux entrées de timestamp saute l’opération, ne modifie pas les masques et augmente `missing_ts_total`; absence de temps ne parvient jamais à `is_elapsed`. En L5.1b, vérifier le seuil exact `frame_ts >= expire_at` à la première frame atteignant l’échéance, avec tests autour de la frontière et aucune horloge murale.
**Fichiers L2.1 :** `core/mask.py`, `tracker/registry.py`, `tracker/tracker.py`, `tracker/motion.py`, `tracker/associator.py`, `threads/fast_track_thread.py`, `core/bank.py`, `core/box.py`, `bench/bench.py`, `bench/lifecycle.py`, plus toute autre référence trouvée par recherche d’attributs. `main.py` inspecté : les noms locaux `fast_ts` et `last_detected_ts` restent inchangés, seul argument attribut concerné migre lorsqu’il existe. Pas de modification `main.py` nécessaire. Le record lifecycle et le dumper utilisent `event_frame_id` depuis L2.2; `last_detected_frame_id` désigne seulement la provenance de détection.
**Dépendances :** L1.3; L2.0 clos précède L2.1. L2.2 précède L2.1b (validé (run réel OK)); E2 puis le lot continuité et l’invariant LOST précèdent L3.1. L2.2 prépare L4 (tampon, dumper).

**Renommages L2.1 (sens et provenance) :**

- **`last_detected_ts` → `last_detected_frame_ts` :** Temps de la détection la plus récente portée par Mask/FastMaskView; frame d’origine de la détection. Lecteurs/écrivains à migrer : Mask, FastMaskView, motion, Fast margin/fast thread, tracker, associator (référence de continuité), bank JSON et autres consommateurs.
- **`created_ts` → `created_frame_ts` :** Timestamp frame fourni à la création; origine des latences confirm/LOST. Lecteurs/écrivains à migrer : registry création, Mask, FastMaskView, `mask.py` probes vers ~157/~175, bench lifecycle/JSONL et bank.
- **`last_seen_ts` → `last_matched_tick_frame_ts` :** Timestamp du passage Slow/Fast qui a matché; référence actuelle du délai de LOST jusqu’à L5.1b. Lecteurs/écrivains à migrer : transition Mask, registry expiration/éviction, bench/bank et tous lecteurs.
- **`last_seen_frame_ts` → `last_seen_detect_frame_ts` :** Timestamp de détection capturée pour dernière observation de détection; distinct du timestamp de tick du match. Lecteurs/écrivains à migrer : Mask, registry `force_lost`, transition et copie FastMaskView si applicable.
- **`lost_since_ts` → `lost_since_tick_frame_ts` :** Timestamp du passage Slow/Fast qui a déclaré LOST; base inchangée de la purge. Lecteurs/écrivains à migrer : transition, registry purge, bench lifecycle et bank.
- **`lost_since_frame_ts` → `lost_since_detect_frame_ts` :** Timestamp de détection associé au passage LOST; utilisé pour la latence de réactivation. Lecteurs/écrivains à migrer : transition/revival, Mask, FastMaskView, bench/bank si exporté. Ce défaut a été corrigé par E2 (CT-1); la latence de réactivation reste calculée depuis la copie locale prise avant la remise à None.
- **`last_slow_ts` → `last_slow_frame_ts` :** Timestamp de la dernière mise à jour Slow; timestamp de frame, pas de murale. Lecteurs/écrivains à migrer : motion, associator, tracker dérive Fast/Slow, registry, FastMaskView et bank. Référence de continuité portée par l’accessor unique `Mask.continuity_ref_frame_ts` (voir CT-2).
- **`last_fast_ts` → `last_fast_frame_ts` :** Timestamp de l’update Fast si définie; `None` par défaut et aucune écriture à ajouter. Lecteurs/écrivains à migrer : MaskKinematics/propriété FastMaskView, motion, fast thread et bank.
- **`template_capture_ts` → `template_capture_frame_ts` :** Timestamp de frame à laquelle le template a été capturé/rafraîchi. Lecteurs/écrivains à migrer : Box (champ/copy_with), Mask/FastMaskView, tracker, fast thread (âges/rafraîchissements).
- **`snap_ts` → `snap_wall_ts` :** Temps mural `time.time()` de création du snapshot bank (seul temps mural de cette table). Lecteurs/écrivains à migrer : Schéma/commentaire et JSON produit dans `core/bank.py`; aucun lecteur externe connu, clé sérialisée renommée.
- **`Mask.frame_id` → `Mask.last_detected_frame_id` :** ID de la frame de la dernière détection affectée au masque; provenance de détection, pas événement lifecycle. Lecteurs/écrivains à migrer : Mask/FastMaskView, `tracker.py`, `bench.py` lecture payload, `fast_track_thread.py` copie payload l.37–38 et usage `replace`, sérialisation bank.

**Checklist visuelle (écran / sortie observable) :** Dans les records lifecycle affichés/JSONL, event_frame_id est toujours un entier et désigne la frame de l’événement; last_detected_frame_id reste distinct. À l’arrêt ou purge hors cycle, les événements restent liés à la dernière frame réelle, jamais un sentinel/null.
**Risques / effets de bord :** Le changement mécanique des champs exige recherche des lecteurs/écrivains et outils JSONL. Tous les appels emit_lifecycle adaptés en même commit, sinon rupture d’exécution; préserve source frame/dernière détection indépendamment.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L2 identité temporelle

- `frame_id` est monotone strictement croissant, incrémenté uniquement à la publication d’une frame valide `GrabStatus.OK`; `NO_NEW_FRAME`, erreurs et fermetures ne créent pas d’ID. L’attente main consomme le `FrameContext` atomique uniquement si son `frame_id` est supérieur au dernier traité; timeout ne ticke pas.
- Propager explicitement `event_frame_id: int` de la Sonde/capture au Fast Path, Slow Path, événements lifecycle et Dumper. Il est non nullable dès L2.2, sans sentinelle et sans recalcul implicite à partir de `last_detected_frame_id`; adapter dans le même commit tous les `emit_lifecycle`, registry et `mask.transition`. Pour purge/reload/arrêt hors cycle, réutiliser l’ID de la dernière frame réellement traitée. `last_detected_frame_id` garde son sens distinct.

### Audit préparatoire L2.1

Inventaire vérifié sur les sources réelles (emplacement de code-indexées), pour préparer les renommages et assurer une migration complète. Les numéros ci-dessous sont ceux des fichiers présents dans `uploads`; après toute modification antérieure, les localisations peuvent se décaler. « Lecture/écriture » indique l’accès au champ, au schéma ou au payload.

- **`event_frame_id` — identifiant lifecycle (ajouté en L2.2) :** `bench/lifecycle.py` déclaration LifecycleRecord (lecture/écriture du schéma); `bench/bench.py` lecture de `mask.last_detected_frame_id` (provenance séparée) et écriture de `event_frame_id`; `bench/frame_dumper.py` lecture et sélection par `event_frame_id`; `threads/fast_track_thread.py:<fonction>`, en particulier `37-38`, copie/écriture dans `_FastLifecyclePayload`. Payload Fast émis aux `bench.emit_lifecycle` : `fast_track_thread.py:<fonction>,348,368,384`. À distinguer des autres ID frame des détections, masques, résultats et capture; en L2.2 seul l’ID d’événement lifecycle devient `event_frame_id`.
- **`last_detected_frame_id` — producteur et masque (renommage L2.1) :** `tracker/models.py:<fonction>` Detection (déclaration); `tracker/tracker.py:<fonction>` copie détection, `95` affectation au masque, `103` passage à `registry.create`; `core/mask.py` déclarations FastMaskView/Mask, champ `last_detected_frame_id`, `187-213` copie vers FastMaskView, `217+` sérialisation `to_dict`; `core/bank.py` lecture/sérialisation `last_detected_frame_id` dans snapshots. `main.py:<fonction>` consomme/passe l’ID dans capture, Fast, détection et Bank. L2.1 garde ces ID de provenance inchangés.
- **`snap_wall_ts` :** `core/bank.py:<fonction>` commentaire de schéma; `core/bank.py:<fonction>` écriture effective (`time.time()` à la emplacement de code). Aucun lecteur distinct de `snap_wall_ts` n’a été repéré dans les sources Python; la clé sérialisée est renommée mécaniquement en L2.1.
- **`last_slow_frame_ts` :** `core/mask.py:<fonction>,54,96` documentation/champs, `204` copie vers FastMaskView; lectures `tracker/tracker.py:<fonction>,140`, `tracker/associator.py:<fonction>`, `tracker/motion.py:<fonction>,40,66,71,74,78,140,146-147,152,165-167,186-199`; écritures `tracker/registry.py:<fonction>`, `tracker/motion.py:<fonction>,140`; sérialisation `core/bank.py:<fonction>,115-116`. Ce champ est déjà un timestamp de frame; ne pas le renommer avant L2.1.
- **`last_fast_frame_ts` :** déclaration par défaut `core/mask.py:<fonction>`, propriété de lecture `72-73`; écritures actuelles `tracker/motion.py:<fonction>` et lecture `threads/fast_track_thread.py:<fonction>`, `tracker/motion.py:<fonction>,152,154,199`; export `core/bank.py:<fonction>`. En L2.0 le défaut devient `None` et aucune écriture n’est conservée; les lecteurs sont protégés contre None.
- **Appels `emit_lifecycle` (état livré L2.2) :** `mask.py`, `tracker.py`, `registry.py` et `fast_track_thread.py` transmettent tous explicitement `event_frame_id`; les références de ligne ci-dessus sont celles de l’ancien audit et peuvent varier. L’appel Fast-appliqué-par-main consomme la map UID→ID constituée à partir de `FastMaskView.last_detected_frame_id`.

**Hors périmètre L2.1 / suivi CT :** pas de fusion des paires de timestamps : Fast a un chemin d’application distinct, met à jour le timestamp de match, mais n’actualise pas l’ancre Slow; fusionner les noms ou les champs changerait le contrat métier. Le défaut `lost_since_detect_frame_ts` non réinitialisé au match est corrigé par E2 (CT-1). Le lot continuité CT-2/CT-3 remplace le projet antérieur de rendre `last_slow_frame_ts` nullable et d’auditer ses consommateurs : ne pas introduire ces changements dans le renommage L2.1, car ils modifient les branches d’association et de mouvement.

**Découpage A9.1 :** L2.1 renomme `Mask.frame_id` → `last_detected_frame_id` et met à jour les consommateurs/JSON; L2.2 ajoute à part `event_frame_id` obligatoire, propage l’identité événement vers LifecycleRecord et dumper et traite P05.7.5. Le record lifecycle/dumper utilise `event_frame_id`; il ne faut pas le confondre avec `last_detected_frame_id`.

**Raison et tâche restante :** distinguer sans casser les ID source, les timestamps monotones de capture et l’horodatage mural de snapshot; migrer les lectures et écritures recensées, puis tester le fan-out JSONL/dumper en L2.1/L2.2. `event_frame_id` et P05.7.5 ne sont pas L2.0 : livraison L2.2.

### L3 — Propagation de frame source et des signatures Slow

**Points rattachés :** A2, P05.3.10, P05.3.12–3.13.

**Sous-lots / commits :**

- **L3.1** — `SlowResult` figé, `source_frame_id: int`, phash de la frame analysée et mise à jour de tous les consommateurs, atomiquement.

**Périmètre / résultat :** `SlowResult` est `@dataclass(frozen=True, slots=True)` avec exactement `ctx: FrameContext`, `boxes: tuple[Box, ...]`, `done_ts` et `seq`; `source_frame_id` est une propriété de `ctx.frame_id`. Le contexte et son ndarray sont conservés sans copie; `get_result()` renvoie uniquement le résultat ou `None` avant publication. `seq` remplace les versions Slow précédentes, avec comparaison `seq > last_detect_seq` et possibilité de sauter les résultats intermédiaires. Les `Box` publiées ne sont jamais modifiées, y compris leur `scores` partagé et leur `template` transmis sans copie à `Detection`. `Detection.source_frame_id` est obligatoire et `Detection` reste mutable; `DetectionRecord` utilise aussi `source_frame_id`. Le phash Slow est calculé sur `result.ctx.frame`. Tout événement causé par un résultat Slow (DETECTED, CREATED, CONFIRMED et REVIVE via `mark_matched`) utilise `event_frame_id=source_frame_id`; LOST, EXPIRED et les événements de tick gardent l’ID courant. Aucun `source_frame_id` n’est ajouté à `LifecycleRecord`. `done_ts` est une mesure de fin de détection, jamais un temps métier; aucun `Event` Slow n’est ajouté, `seq` suffit.
**Fichiers des cartes détaillées (7 modules) :** `threads/detect_thread.py`, `main.py`, `tracker/tracker.py`, `tracker/associator.py`, `tracker/models.py`, `bench/bench.py`, `bench/lifecycle.py`. `bench/frame_dumper.py`, `tracker/registry.py` et `core/mask.py` sont des points audités pour la propagation, sans ajout à `LifecycleRecord`; `threads/fast_track_thread.py` est aussi corrigé pour supprimer la condition dupliquée `last_fast_frame_ts`.
**Décisions :** `SlowResult` suit le contrat décrit ci-dessus; `source_frame_id` dérive de `ctx.frame_id` sans champ dupliqué; le résultat et les boîtes sont publiés en tuple, et aucune `Box` n’est mutée après publication. `box.scores` et `box.template` restent partagés avec `Detection`, sans copie. Tout événement causé par Slow utilise l’ID source. Aucun `Event` Slow n’est ajouté, car `seq` suffit.
`seq` remplace les versions, accepte les nouvelles valeurs et permet de sauter des résultats intermédiaires. `Detection` reste mutable; son immuabilité est un point ouvert. La provenance canonique est `source_frame_id` dans `Detection` et `DetectionRecord`. Les événements Slow utilisent l’ID source; tick/LOST/EXPIRED utilisent l’ID courant, sans champ source dans `LifecycleRecord`. Le dumper reçoit encore l’événement par `event_frame_id`; transmettre `result.ctx` au dumper est reporté à L7.2/CT-5.
**Dépendances :** E2/CT-1 et CT-2/CT-3/CT-4 validés par run réel; L2.2 (`event_frame_id` final); slot atomique A3. Préconditions satisfaites; précède application Slow L4.
**Checklist / validation :** concordance frame/ID source/timestamp/zones/phash et des événements vérifiée au run réel du 2026-12-12; lot validé par run réel.
**Risques / effets :** pas de copie de frame supplémentaire; les objets `Box` et objets imbriqués restent partagés mais ne sont pas mutés après publication. Les ring miss restent comptabilisés; nombre non mesuré lors du run de validation. À relever lors d’un prochain run pour arbitrer l’avancement de L7.2 (CT-5, passage de `result.ctx` au dumper).

### L4 — Application Slow, lifecycle et tampon atomique — observation A1

**Points rattachés :** A4, A6.1, A6.2, A1/P05.3.15 (observation), P05.3.14, P05.3.11; ARB-15 (avancement de génération en L4.1), ARB-16, ARB-14, P05.3.6/.9, P05.7.6/.8, P5-9, P5-1…P5-9, P05.7.6a, P05.7.8a. L4.1 livre l’application Slow, l’observation A1 et l’avancement de génération; L4.2, après L5.1c, livre les règles lifecycle ARB-14, la grâce par masque (A6.2), le drain atomique et les comportements de purge.

**Sous-lots / commits :**

- **L4.1** — Application Slow, contrôles de fraîcheur et monotonie, garde du `seq`, incrément de `slow_generation` sur tout Slow frais (même vide) et sondes A1 en observation; aucune nouvelle règle lifecycle ou expiration, le comportement actuel reste en place jusqu’à L5.1a et L4.2.
- **L4.2** — Après L5.1c: règles lifecycle actives et purge `LOST` ARB-14, A6.2, `REMOVED`, FIFO/drain atomique et compteurs associés; le passage ARB-16 en `LOST` est livré en L5.1b.

**Périmètre / résultat :** L4.1 implémente l’acceptation des résultats Slow (application des détections non vides selon le chemin existant), les contrôles d’âge et de monotonie, la consommation du `seq`, le suivi du timestamp de capture et l’instrumentation A1 avec `a1_enforce=false`; tout résultat Slow frais, y compris vide, avance `slow_generation` (ARB-15). Aucune nouvelle règle lifecycle ou expiration n’est introduite; le comportement actuel reste en place jusqu’à L5.1a et L4.2. Cette génération est consommée par L5.1a pour rejeter les Fast obsolètes. En L5.1b, le passage en `LOST` selon `expire_at` (ARB-16) est activé; après L5.1c, L4.2 livre les règles lifecycle ARB-14, la grâce A6.2, `REMOVED`, la FIFO bornée et son drain atomique unique vers JSONL/Dumper. Chaque record utilise `event_frame_id` de L2.2. Vérifier frame skipping et compteurs canoniques.
**Fichiers modifiés en L4.1 :** `main.py`, `tracker/models.py`. `bench/bench.py` conserve son API de compteur/gauge; vérifiée sur la version d’entrée identique en contenu, aucune modification n’est nécessaire. `tracker/registry.py` n’est pas modifié.
**Dépendances :** L1-L3. L4.1 (application Slow, A4/A6 et A1 en observation) précède L5; la génération Slow livrée en L4.1 est consommée par L5 pour rejeter les propositions Fast obsolètes. L4.2 suit L5.1c, car les transitions/rapports lifecycle sont appliqués par `main` seul. L2.2 est obligatoire avant les événements; L4 complet précède L6 strict.
**Checklist visuelle (écran / sortie observable) :** L4.1 est validé par run réel le 2026-12-12; les compteurs Slow/A1 observés comprennent `slow_result_stale_total`, `slow_result_nonmonotonic_total`, `slow_generation` et `a1_*`. En L4.2, vérifier expiration conforme, transitions/REMOVED et drain FIFO sans perte silencieuse; la frame lifecycle du dumper correspond à `event_frame_id`. Le gel/reprise reste observé sans activer le flou avant L6.
**Tâches correspondantes :** L4.1 consomme le seuil déclaré dès L1.2 pour le rejet Slow trop vieux; les compteurs de rejet Slow ont été observés au run réel du 2026-12-12, sans déplacer sa déclaration. L4.2 déclare `unconfirmed_max_slow_gap_s=1.0` (à calibrer) et active C5 avec ARB-14.
**Risques / effets de bord :** L4.1 évite délibérément l’activation du flou et des transitions; surveiller les faux positifs de gel. L4.2 comporte les changements actifs de cycle de vie après mise en place de l’écrivain unique Fast/main; un drain concurrent ou second lecteur répartit les événements. FIFO pleine: drop compté dans `events_dropped_total`; jamais de mutation du registry hors `main`.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L4 lifecycle et tampon d’événements

- **Nomenclature normative cible :** enum `LifecycleEvent` exactement six valeurs `CREATED`, `DETECTED`, `CONFIRMED`, `LOST`, `REVIVE`, `REMOVED` (et non les six noms supposés `UPDATED/SUSPECT/RECOVERED`; les noms source exacts prévalent). `REMOVED` est un événement, jamais un `MaskState`. Toute suppression émet un seul `REMOVED`, avec un motif correspondant à une et une seule des quatre causes sémantiques explicites : TTL d’un état non confirmé, garde-fou `unconfirmed_max_slow_gap_s`, purge d’un `LOST` expiré, éviction de capacité/priorité. La correspondance exacte de ces motifs est différée au lot L4.2 (motifs à définir); ne pas figer de chaînes littérales avant ce lot. `manual_reset` et `superseded_merge` ne sont pas des raisons prescrites par la source. Ne pas conserver `EXPIRED`/`EVICTED` comme événements séparés.
- **Ordre et tampon.** Conserver l’ordre déterministe d’émission des transitions pour un masque dans un tick (ex. `CREATED` puis `CONFIRMED` si confirmation immédiate). Remplacer l’indexation par `mask_id` par une FIFO bornée `max_events = 1024` (valeur par défaut à calibrer (RuntimeConfig)), protégée par `_probe_lock`; au-delà, drop explicite et incrément de `events_dropped_total`. `drain()` est l’unique vidage atomique; le même lot drainé est transmis au JSONL et au Dumper, sans second lecteur/drain. `snapshot_events() -> None` quand vide; alors `push_events()` n’écrit rien et ne crée aucun fichier vide.
- **Règles lifecycle conservées par ARB-14.** Slow accepté seul retire `fast_suspect`; Fast ne confirme/réactive jamais; états `PENDING`, `TENTATIVE`, `CONFIRMED`, `LOST` et `REMOVED` événement restent distincts. `PENDING` jamais flouté; seule détection Slow atteint `confirm_after`; `fast_lost_report` suspecte les états non confirmés sans les faire passer `LOST`, mais un confirmé passe `LOST`. Une montée d’état remet à zéro streak/miss Fast sans effacer les compteurs Slow/bench.

### L5 — Fast proposeur; main seul écrivain du registry

**Points rattachés :** A10, A7, P07, P05.3.3–3.4; retrait de l’accès direct au registry par Fast.

**Ordre des sous-lots :** L5.1a → L5.1T → L5.1b → L5.1c. Chaque sous-lot exige une validation par run réel.

#### L5.1a — Proposeur Fast, écrivain unique et génération

**Périmètre :** Fast publie `FastResult`, dataclass frozen/slots avec `ctx`, `snapshot_frame_id`,
`generation`, `seq`, `updates`, `lost_reports` et `view`. `generation` est le `slow_generation`
au snapshot; `snapshot_frame_id` identifie ce snapshot. Le worker ne mute plus le registry et
n’émet aucun événement lifecycle. `main` est l’unique écrivain: rejette les résultats de
génération inférieure à celle courante (`fast_result_stale_generation_total`), applique les
updates et rapports, et garde les rapports de perte prioritaires sur les updates du même uid.
Les rapports s’accumulent jusqu’à leur lecture par `main`; un même résultat rejette une perte
obsolète. La vidange de l’accumulateur se fait atomiquement sous `_results_lock`.

**Rapports et états :** seul `bypass_streak_exhausted` produit `lost_report`; `of_streak_expire`
et `stale_expire` ne sont que des compteurs. Tout rapport reçu compte dans
`fast_lost_report_total`; les rapports d’une génération ancienne comptent dans
`fast_lost_report_stale_generation_total`. `main` applique exactement `force_lost`: seuls
`PENDING` et `CONFIRMED` passent à `LOST`, et `main` émet l’événement `LOST`; tout autre état
reste inchangé et compte `fast_lost_report_ineligible_state_total`. Une perte prévaut sur
l’update du même uid (`fast_lost_report_override_total`); option d si ce compteur est élevé en
run réel. Les updates visant un masque déjà `LOST` sont ignorées et comptées dans
`fast_update_on_lost_total`. Fast ne confirme ni ne réactive et n’émet aucun événement lifecycle.
Compteurs d’updates suivis : `fast_tracked_ncc_total`, `fast_tracked_bypass_total`.

**Snapshot et TS-1 :** `FastMaskView` est frozen; le template est transmis en référence, sans
copie, avec `writeable=False`. `main` remplace le template au lieu de le modifier en place.
Le template rafraîchi par Fast reste local au worker (point ouvert). Si aucun Slow n’a encore
été accepté, `main` saute `apply_fast_detections` et incrémente `fast_apply_no_slow_total`.
Incrémenter `fast_snapshot_ctx_mismatch_total` si `snapshot_frame_id != ctx.frame_id`.
Les streaks restent inchangés, notamment `bypass_streak` remis à zéro par
`reset_from_snapshot`.

**Fichiers :** `threads/fast_track_thread.py`, `main.py`, `tracker/tracker.py`,
`tracker/registry.py`, `core/mask.py`, `Global_Bug.md`.
**Validation :** py_compile et contrôle statique; validation de chaque sous-lot par run réel.
Ne pas modifier l’expiration ARB-16 dans ce sous-lot.
**Points ouverts :** le template rafraîchi reste local au worker; conserver `FastMaskView.view`
pour les tests futurs de contenu. Si `fast_lost_report_override_total` est élevé au run réel,
reconsidérer l’option d (priorité accumulée jusqu’à lecture).

#### Mesure préalable (REVIVE event_frame_id, ring miss)

Mesure diagnostique uniquement; aucun changement de comportement métier. Compteurs et gauge
utilisent l’API existante `bench.count` / `bench.gauge`; ils sont exposés par `summary()`
et `print_summary()`.

| Nom                               | Type     | Définition                                                                  |
| --------------------------------- | -------- | --------------------------------------------------------------------------- |
| `dump_ring_miss_total`            | compteur | Échec de sélection faute de frame dans le ring.                             |
| `dump_ring_miss_slow_total`       | compteur | Ring miss causé par un événement Slow selon la règle ci-dessous.            |
| `dump_ring_miss_other_total`      | compteur | Ring miss ne satisfaisant pas la règle Slow.                                |
| `revive_slow_total`               | compteur | Événement `REVIVE` dont la source est `slow`.                               |
| `revive_fast_total`               | compteur | Événement `REVIVE` dont la source est `fast`.                               |
| `revive_slow_lag_zero_total`      | compteur | `REVIVE` Slow avec `event_frame_id` égal à la frame courante du cycle.      |
| `revive_slow_lag_unchecked_total` | compteur | `REVIVE` Slow lorsque `main_frame_id` vaut `None`.                          |
| `slow_result_lag_frames`          | gauge    | Pour tout résultat Slow accepté : `frame_id - slow_result.source_frame_id`. |

Règle de causalité Slow : type d’événement dans `{DETECTED, CREATED, CONFIRMED, REVIVE}`
et `source == "slow"`; tout autre cas est classé `other` pour les ring miss. Pour REVIVE,
la source repose sur l’ordre d’appel existant dans `tracker.py` : `mark_matched(source=...)`
ne met pas lui-même à jour `last_source`; il s’appuie sur l’appel préalable à `apply_detection`. Si
`read_gauge("main_frame_id")` retourne `None`, `revive_slow_lag_unchecked_total` est compté; en run réel,
il doit valoir 0, sinon l’alerte `revive_slow_lag_zero_total` n’est pas valide. Sinon, ce compteur compare
`event_frame_id` au `main_frame_id` courant.

Seuil d’exploitabilité : au moins 5 `revive_slow_total`; en dessous, la mesure n’est pas
concluante. Un candidat dont `seq` n’est pas supérieur à `last_detect_seq` n’est pas compté :
ce n’est pas un rejet nonmonotonic/stale L4.1, seulement un résultat ignoré.

#### L5.1T — État TENTATIVE et fiabilité Fast

`PENDING` devient `TENTATIVE` après `fast_tentative_min_matches` updates NCC Fast acceptées par `main`, si non suspect; chaque transition émet `TENTATIVE`. TENTATIVE est flouté, PENDING ne l’est pas. Seul Slow confirme; Fast ne compte pas vers `confirm_after`. Un Fast accepté sans update incrémente `fast_miss_streak` et remet `fast_match_streak` à zéro; toute update remet les misses à zéro. À `fast_tentative_max_misses`, TENTATIVE devient PENDING avec `DEMOTED`, raison `miss_streak`. Slow accepté absent remet `fast_match_streak` à zéro; Slow trouvé/rejeté ne le remet pas. Les misses Slow ne comptent pas.

Un rapport Fast sur TENTATIVE marque `fast_suspect` et son timestamp une fois, sans événement ni LOST; il reste flouté. NCC ne l’efface pas. Slow accepté qui le trouve efface le flag. Si l’âge dépasse `fast_suspect_timeout_s`, DEMOTED vers PENDING, raison `suspect_timeout`, flag effacé. PENDING suspect ne peut pas être promu. TTL s’applique aussi à TENTATIVE. Config provisoire min=3, misses=2, timeout=0.5 s (calibration L7.1); min/max >=1 et timeout < lost_after_s.

**Fichiers :** `main.py`, `mask.py`, `tracker.py`, `registry.py`, `lifecycle.py`, `models.py`, `config.py`, `config.yaml`.
**Validation :** py_compile, config valide/invalide, simulation de transitions; run réel avant clôture.

#### L5.1b — Échéance ARB-16

Lever la dérogation temporaire documentée pour ARB-16. Le passage en `LOST` utilise
`expire_at = max(last_slow_frame_ts + lost_after_s, last_fast_frame_ts + fast_lost_after_s)`,
en omettant le terme Fast si `last_fast_frame_ts is None`. La comparaison se fait sur les
timestamps de frame, sans horloge murale, au premier `frame_ts >= expire_at`. Cette échéance
ne gouverne pas la purge d’un masque déjà `LOST`; celle-ci reste fondée sur
`lost_since_tick_frame_ts + expire_after_lost_s` avec `is_elapsed`.
**Validation :** tests de frontière et validation par run réel.

#### L5.1c — Contrat A6.2 et TS-1/TS-2; streak Fast

Décider et traiter les sentinelles/fallback de timestamp Fast selon TS-1/TS-2; aucune valeur
numérique de repli ne remplace `None`, une opération nécessitant un timestamp absent est ignorée
et comptée par opération. La grâce par masque d’A6.2 est appliquée en L4.2 avec le drain et le
lifecycle ARB-14, et non anticipée dans ce sous-lot.

Ajouter et valider le correctif des streaks : `bypass_streak` et `of_fail_streak` sont remis à
zéro par snapshot aujourd’hui; avec `bypass_streak_max=2`, `bypass_streak_exhausted` est donc
presque impossible à exercer. Préserver les streaks entre snapshots pour permettre à BB5 d’être
réellement exercé. Ce lot dédié suit L5.1b. Validation par run réel.

### L4.2

**Points :** ARB-14, A6.2, P5-9, P5-1…P5-9, P05.3.6/.9, P05.7.6/.8, P05.7.6a, P05.7.8a.
**Fichiers :** main.py, tracker/registry.py, tracker/models.py, core/mask.py, bench/bench.py,
bench/lifecycle.py, bench/frame_dumper.py, bench/jsonl_writer.py.
**Dépendances :** L4.1, L5.1c, L2.2; event_frame_id final obligatoire; Fast proposeur et main écrivain unique.
**Checklist visuelle :** grâce par masque A6.2, transitions lifecycle ARB-14, FIFO gardant CREATED+CONFIRMED,
REMOVED unique avec raisons visibles (motifs définis ici), frame dumper exacte.
**Tâches :** déclarer/calibrer `unconfirmed_max_slow_gap_s=1.0`, activer C5 et vérifier la cohérence
du garde-fou des masques non confirmés avec la borne de dérive Fast.
**Validation :** run réel; vérifier transitions, REMOVED et drain FIFO sans perte silencieuse.
**Risques :** états de confidentialité et saturation événements; abandon compté, aucune perte silencieuse.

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

- `FrameDumperConfig` : `ring_duration_s = 3.0`, `ring_max_frames` (taille à arbitrer au lot L7.2), `queue_maxsize = 256`, `tail_frames >= 0`, `shutdown_drain_timeout_s = 2.0` (valeurs par défaut à calibrer (RuntimeConfig/configuration dumper)); valider les seuls champs propres au dumper ici. La contrainte croisée `queue_maxsize >= ring_max_frames` est validée après agrégation par le validateur de configuration dumper à définir dans son lot; elle ne relève pas du `RuntimeConfig` L1.2, limité aux configurations capture et tracker. Le ring évince selon timestamps de capture et `is_elapsed(cur_frame_ts, frame_ts, ring_duration_s)`, avec plafond mémoire dur. La politique de copies de frames est différée au lot L7.2.
- L’événement demande la frame exactement `event_frame_id`; si déjà évincée, émettre warning et incrémenter `dump_ring_miss_total`, jamais substituer la dernière frame. Pre-roll/post-roll sélectionnent les frames dans leur fenêtre et une requête future reste en attente jusqu’à l’arrivée de sa frame cible; elle expire après `ring_duration_s` si la cible n’arrive pas. Dédupliquer les tails chevauchants via `_seen`; purger les ID strictement inférieurs au plus ancien `frame_id` encore présent dans le ring.
- Arrêt : drain borné à `shutdown_drain_timeout_s`; traiter explicitement l’échec du `queue.put` de sentinelle quand la file est pleine (signaler, vider/fermer ou chemin de substitution implicite et libérer le worker) sans blocage ni deadlock; jamais supposer la place disponible.

### L7 — Géométrie P3/P4 et dumper temporel

**Points rattachés :** points source P3/P4 (géométrie et calibration), P05.3.7–3.8, P05.7.2, P05.7.3, P05.7.4, P05.7.7.

**Sous-lots / commits :**

- **L7.1** — Géométrie/ancres P3/P4 et recalibrage dépendant.
- **L7.2 — lot dumper (CT-5)** : `frame_ts`, format des records, ordre d’émission, ring temporel, association/tail, saturation et arrêt borné.

**Périmètre / résultat :** Construire ancres Slow/Fast et display_rect selon les décisions géométriques définies ci-dessous; recalibrer fast_tentative_min_matches après géométrie. **CT-5 / lot dumper L7.2 :** écrire `frame_ts` à partir du `FrameContext` et formaliser un record contenant l’état post-transition et, lorsque nécessaire, les valeurs antérieures sous des champs explicites (par exemple `revived_from_lost_since_tick_frame_ts` et `revived_from_lost_since_detect_frame_ts`). Auditer l’ordre d’émission établi en L2.2 : `DETECTED` d’une reprise précède `mark_matched` (`tracker.py:<fonction>`), il ne faut donc pas présenter ce record comme un snapshot post-transition déjà émis. Conserver en outre le partage de référence immuable, FrameDumperConfig/ring temporel, sélection `event_frame_id`, tail futur/dédoublonnage borné, `dump_ring_miss_total`, arrêt borné `shutdown_drain_timeout_s` et drops writer comptés. Confirmer LOST/REMOVED dans le dumper uniquement par `event_frame_id`.
**Fichiers touchés (références du document source) :** `core/mask.py`, `tracker/motion.py`, `tracker/associator.py`, `config/config.yaml`, `capture/selector.py`, `threads/capture_thread.py`, `bench/frame_dumper.py`, `bench/jsonl*writer.py`.
**Dépendances :** L1 timebase; L2 event_frame_id; L4 tampon lifecycle/REMOVED; L5 Fast snapshot; L3 signatures/frames.
**Checklist visuelle (écran / sortie observable) :** Overlay suit une géométrie d’affichage contenue et stable sans réduire l’ancre Slow; événement LOST/REMOVED sauvegarde la frame exacte, miss signalé plutôt que substitué par dernière image; tail futurs se résolvent à l’arrivée sans doublon; arrêt dumper se termine dans délai configuré.
**Risques / effets de bord :** Risque charge mémoire et dérive de géométrie; capacité ring/queue et tail bornées. La copie du dumper ne doit pas contourner l’immuabilité. Calibrage, valeurs de croissance et seuil restent à mesurer comme indiqué par la source.

#### Spécifications bas niveau & invariants (référence d’implémentation) — L8 ressources et recette

- **Ressources longues sessions.** Borne dure sur ring, FIFO lifecycle, files writer et tails; pas de frame dupliquée dans `_seen` au-delà de la fenêtre du ring. Les trois buffers de sortie `(height, width, 3) uint8` ont chacun un propriétaire exclusif (écriture/prêt/envoi); worker ne rend le buffer qu’après le retour `vcam.send()`. Vérifier la rétention PyVirtualCam/OBS avant recyclage. Éviter copies plein-frame hors pipeline explicite, copies lourdes ou I/O sous locks, fuite de handles/backend et références de frame conservées au-delà des queues bornées. Suivre les allocations CPU et GPU, libérer ressources de capture/détection à l’arrêt et borner templates/cache/queues pour éviter la croissance mémoire sur longues sessions. Surveiller les compteurs de drops, ring miss, stale, `negative_dt_total`, CPU/latence/allocation; aucun gain de performance n’est présumé.
- **Pièges connus à ne pas réintroduire :** pas de `event_frame_id=None` transitoire ni d’ID recalculé; pas de registry mutable dans Fast; pas de drain distinct JSONL/Dumper; pas de fichier vide sur snapshot vide; pas de frame courante substituée à un ring miss; pas de bypass NCC sur suspicion; pas d’optimisation verrou/polling avant profilage.
- **Matrice de tests unitaires/intégration obligatoire (P05.5, P05.7 et recettes lots) :** (1) capture `OK`/`NO_NEW_FRAME`/`ERROR`/`CLOSED`, monotonie des IDs et frame/timestamp seulement sur `OK`; attente 5 ms sur `NO_NEW_FRAME` en probe (le worker a son délai propre), arrêt terminal CLOSED, streak d’erreurs remis à zéro par OK validé et non par no-new; seuil `max_consecutive_errors` configuré; (2) événements même tick conservant leur ordre (dont CREATED→CONFIRMED), FIFO à 1024 (valeur par défaut à calibrer (RuntimeConfig)) saturée et `events_dropped_total`, drain vide sans fichier, lot byte-for-byte/identique en JSONL et Dumper; (3) événement dont frame est présente, déjà évincée, future (résolue à l’arrivée), jamais arrivée (expiration), tails chevauchantes sans doublon et purge `_seen`; (4) saturation queue + échec sentinelle shutdown, arrêt dans 2 s (valeur par défaut à calibrer (RuntimeConfig/configuration dumper)) sans thread bloqué; (5) contention Fast/Slow et reload concurrent : pas de deadlock, pas de mutation worker, snapshots cohérents, résultat Fast d’ancienne génération rejeté; (6) géométrie séquence exacte aux bords écran, rectangles à coordonnées négatives, dépassement et petite boîte, assertions d’ordre projection/croissance/cap/floor/clamp, jamais boîte dégénérée; (7) `queue_maxsize < ring_max_frames` rejeté par le validateur dumper et égalité acceptée; (8) send artificiellement lent : buffer en cours stable jusqu’au retour de send; (9) P01 : accès `Config.version` propriété entière, changements chauds/froids seuls/mixtes, YAML invalide sans remplacement de config active ni boucle d’alerte, et version incrémentée seulement si clé chaude change; (10) P02 : modifier chacun des quatre seuils `white_gray_threshold=210`, `sobel_threshold=40`, `saturation_variance_threshold=10000`, `total_variance_threshold=28500` (valeurs par défaut à calibrer (RuntimeConfig)) agit à son point d’application, sans bloc HSV/paramètres orphelins, à valider sur images; (11) P03 : whitelist canonique `("dxcam", "cv2", "mss", "wgc")`, `capture_fps > 0`, règles WGC conditionnelles `monitor_index >= 0` / nom window non vide, et choix maintenu `target=monitor`, `window_name=Player`; (12) P04 : création `confirm_after<=1` directement CONFIRMED avec ordre `CREATED→CONFIRMED`, sinon PENDING non flouté, confirmation Slow-only, first-frame/privacy, `is_blurrable`, et propagation cohérente Bank/bench/JSONL.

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

**Statut :** vérifié, sans réserve. L1.1 — Base de temps commune : vérifiée. Les quatre sources (cv2, dxcam, mss, wgc) horodatent avec `perf_counter()`, et `frame_ts` est transmis sans modification de la capture jusqu’à la sortie. Pourquoi : il faut une seule horloge pour que tous les calculs d’écart de temps (`dt`) aient un sens. Le point P05.2/L1.1 est clos. `core/mask.py` et `bench/bench.py` sont vérifiés; le contrat d’absence de timestamp (valeur `None`) relève de L1.2 et ne rouvre pas L1.1.

**Points :** P05.2, A5.1, A5.2, A5.3.
**Fichiers :** tracker/registry.py, tracker/tracker.py, tracker/motion.py, bench/bench.py (vérifié), core/timebase.py, main.py, core/mask.py (vérifié).
**Dépendances :** les points source P01 et P03 ainsi que W2 (frame publiée immuable) sont validés; inventaire total préalable.
**Contrat :** Tout le temps métier passe par `frame_ts` de la capture (contrat commun défini en L1.3); les écarts négatifs ne font pas expirer un masque. Si `frame_ts` manque dans Slow/tick/expiration registry, l’opération est ignorée sans mutation ni expiration, `missing_ts_total` est incrémenté et un warning rate-limité est émis. `event_ts` lifecycle reste un diagnostic monotone, hors temps métier (renvoi L2.2). Le détail complet des compteurs et de la politique reload est conservé dans le journal L1.2.
**Checklist visuelle :** Capture sans frame: sortie inchangée; expirations temporelles visibles suivent `frame_ts`, `is_elapsed` et le compteur d’écarts négatifs. Absence de `frame_ts` dans Slow/tick/registry: aucune exception, aucun changement ni expiration des masques; `missing_ts_total` augmente et un warning rate-limité est émis.
**Risques / effets :** Le risque d’horloge mixte est traité par L1.1; `event_timeout_s` et `event_ts` lifecycle sont des exceptions documentées. Le contrat diagnostique `event_ts` est décrit dans la fiche L2.2.

### L1.2

**Points :** TS-2, règles de dérive Fast et prédiction, W2-c, W2-d, D2, P05.7.1.
**Statut : TERMINÉ — livré en deux commits testés et validés par l’utilisateur (déclaration du 2026-12-04).**

**Commit 1 — snapshot config/reload, arbitrages A1–A10.** Fichiers : `config/config.py`, `tracker/models.py`, `capture/config.py`, `capture/selector.py`, `threads/capture_thread.py`, `main.py`, `threads/fast_track_thread.py`, `capture/tools/test_sources.py`. `main_freeze.py` a été vérifié non modifié. A1 : validation agrégée en une `ConfigError`, méthodes `validate` classmethod, règles croisées C2 et `dt_cap >= capture_gap_s`. A2 : `bool` refusé pour les entiers. A3 : `source_priority` convertie en tuple par le builder. A4 : table unique champ → chemin YAML → défaut. A5 : les clés sans défaut sont obligatoires (les six clés A8 et `screen.capture_fps`). A6 : `TrackerConfig` frozen. A7 : C1 stricte (`>`). A8 : appel de secours `maybe_reload()` Fast commenté. A9 : `FastTrackConfig` explicitement reportée à L8.2. A10 : `capture/tools/test_sources.py` construit la configuration avec `build_runtime_config(cfg.flat).capture`.

**Commit 2 — alignement temporel.** Fichiers : `tracker/tracker.py`, `tracker/motion.py`, `core/mask.py`, `bench/lifecycle.py`. Un Fast à dérive négative, donc antérieur au dernier Slow, est rejeté et compté; auparavant `max(0, drift)` l’acceptait. Le `dt` de prédiction est écrêté à `[0, dt_cap]`, sans extrapolation arrière; commentaire corrigé. `core/mask.py` compte les latences négatives tout en conservant la valeur brute. TS-2 : commentaire de `bench/lifecycle.py` précise l’horloge monotone `perf_counter` comme diagnostique. Le chemin du module motion est `tracker/motion.py` (et non `core/motion.py`). Les calculs temporels de L1.2 et des lots précédents sont considérés alignés. C1 et C6 ne sont pas couplés : C6 peut échouer à l’égalité de C1 selon les valeurs, comportement accepté.

**Surveillance en session réelle :** suivre le taux de Fast rejetés et les compteurs de latences négatives de mask.

`config/config.yaml` n’est pas modifié : `tracker.lifecycle.max_slow_age_s: 0.5` y est déjà présent. `capture/__init__.py` n’est pas modifié.
**Dépendances :** L1.1; la configuration aplatie `cfg.flat` est assemblée une fois au démarrage par `build_runtime_config`. Le chemin de reload depuis `main.py` a été désactivé en L1.1 et l’appel résiduel Fast a été commenté au commit 1 L1.2. `FastTrackConfig` et les méthodes `maybe_reload` ne sont pas intégrées au snapshot L1.2; elles sont reportées à L8.2.
**Contrat :** `RuntimeConfig` est une dataclass frozen simple `{capture: CaptureConfig, tracker: TrackerConfig}`; elle n’introduit pas de troisième objet runtime. `CaptureRuntime` est supprimé. `target_fps` n’est pas une source séparée : `CaptureThread` reçoit obligatoirement `runtime.capture.capture_fps`, issu uniquement de `screen.capture_fps`. `CaptureConfig.validate(values: dict)` et `TrackerConfig.validate(values: dict)` sont des classmethods sur dicts de valeurs brutes qui retournent `list[str]`; leurs `__post_init__` appellent validate et lèvent `ValueError`. `build_runtime_config(flat)` exécute les validations locales, puis C2 (`tracker.lifecycle.max_slow_age_s > capture.capture_gap_s`) et `dt_cap >= capture_gap_s`; il lève une seule `ConfigError` agrégée. Dans `config/config.py`, une table unique associe chaque champ à son chemin YAML et à son défaut éventuel, y compris les clés tracker sous `tracker.*`, `masks.*` et `masks.motion.*`; les messages d’erreur utilisent le chemin YAML complet. Toute clé sans défaut dans cette table est obligatoire. Les six clés A8 (`fast_max_drift_s`, `fast_lost_after_s`, `lost_after_s`, `dt_cap`, `capture_gap_s`, `max_slow_age_s`) et `screen.capture_fps` sont sans défaut; les autres clés capture conservent leurs défauts actuels, déplacés des `default_factory` vers la table. `source_priority` est convertie en tuple dans le builder, son type est `tuple[str, ...]` et sa validation est adaptée; refuser `bool` là où un entier est attendu (`screen_w/h`, `capture_fps`, index, etc.). `TrackerConfig` est frozen; les conversions de `weights_source_*` en tuples ont lieu dans le builder, jamais par `object.__setattr__`. Aucune mutation post-création n’a été constatée; `Tracker.reload_config` remplace la référence. Le YAML fourni respecte C1 strictement (`fast_lost_after_s=1.2 > fast_max_drift_s=0.5`) et contient déjà `max_slow_age_s=0.5`. C1/C2/C3/C6 sont activées en L1.2; C4 demeure reportée à L7.1 et C5 à L4.2.

**Import et cycle (note non-arbitrage) :** importer `CaptureConfig` localement dans `build_runtime_config` afin d’éviter le cycle avec `capture/__init__.py`; ne pas « corriger » ce choix. L’annotation de `RuntimeConfig` peut utiliser `from __future__ import annotations` et `if TYPE_CHECKING:`. `capture/__init__.py` ne fait pas partie des fichiers modifiés.

**Sélecteur et tests :** `SourceSelector.resolve(config: CaptureConfig)` exige son paramètre; `capture/tools/test_sources.py` utilise `build_runtime_config(cfg.flat).capture` au lieu de `CaptureConfig()`. `main_freeze.py` n’est pas modifié mais les tests de démarrage doivent vérifier ce chemin également.
**Checklist visuelle / vérifications :** exécutée, testée et validée par l’utilisateur pour les deux commits L1.2 (déclaration du 2026-12-04). La checklist portait sur démarrage et agrégation `ConfigError` avec chemins YAML, C1 stricte et règles de configuration, refus des bools pour les entiers, tuple `source_priority`, valeurs par défaut/obligatoires, circulation de `capture_fps`, dérive Fast négative rejetée et comptée; dt prédit clampé sans extrapolation arrière, compteurs de latences négatives avec valeur brute conservée dans `core/mask.py`, commentaire monotone diagnostique de `event_ts`, les fichiers des deux commits et `main_freeze.py` vérifié non modifié. `main_freeze.py` n’a pas été modifié.
**Risques / effets :** les imports globaux de capture peuvent charger les backends trop tôt ou créer un cycle; respecter l’import local et les annotations TYPE_CHECKING. La table unique évite des chemins d’erreur et valeurs par défaut dupliqués. Le chemin `main.py` de reload est déjà désactivé, mais le chemin de secours Fast subsiste jusqu’au commentaire en L1.2; ne pas qualifier le reload de complètement gelé avant cette étape. Aucun snapshot cohérent par cycle n’est livré avant L8.2.

### L2.1 — renommage mécanique (livré)

**Points :** I1 (suite), A9.1 renommage `last_detected_frame_id`, A9.2 schéma bank `snap_wall_ts`. A9.1 / P05.7.5 `event_frame_id` est livré en L2.2.
**Fichiers :** core/mask.py, tracker/registry.py, tracker/tracker.py, tracker/motion.py, tracker/associator.py, threads/fast_track_thread.py, core/bank.py, core/box.py, main.py (aucun accès au champ trouvé), bench/bench.py et bench/lifecycle.py.
**Dépendances :** L2.0 (testé par utilisateur, sans bug/régression); recherche exhaustif lecteurs/écrivains et table ci-dessus.
**Checklist de validation :** py_compile tous modules modifiés; recherche des anciens noms attributs; tests présents exécutés si disponibles. La modification JSON est volontaire, aucun lecteur externe n’est un contrat. Le LifecycleRecord utilise `event_frame_id` depuis L2.2; ne pas le décrire comme un champ `frame_id`.
**Risques / effets :** clés JSON sérialisées renommées (migration aval consentie); aucune fusion des timestamps ni correction de défauts comportementaux.

### L2.2 — identité lifecycle par frame (livré)

**Points :** P05.7.5; contrat `event_frame_id` requis.
**Fichiers livrés :** `bench/lifecycle.py`, `bench/bench.py`, `bench/frame_dumper.py`, `tracker/registry.py`, `tracker/tracker.py`, `core/mask.py`, `main.py`, `threads/fast_track_thread.py`.
**Dépendances :** L2.1 livré. Le contrat n’accepte ni `None`, ni bool, ni valeur négative, ni non-entier.
**API obligatoire :** `event_frame_id: int` est obligatoire sur `Bench.emit_lifecycle`, `Mask.transition`, `MaskRegistry.mark_matched`, `MaskRegistry.tick_and_expire`, `MaskRegistry._evict_one` et `MaskRegistry.force_lost`; `create` et son appelant portent aussi cet identifiant pour l’éviction. `Tracker.apply_fast_detections` requiert la map UID→ID événement. Les appels/callers sont adaptés ensemble. Le nom exact du tick registry est `tick_and_expire`; `Registry.tick()` n’existe pas.
**Provenance des identifiants :** Slow DETECTED/CREATED/CONFIRMED utilise `det.frame_id`; les événements du worker Fast utilisent son `frame_id` local; tick/EXPIRED/EVICTED et transitions causées par la boucle main utilisent le `frame_id` du cycle courant; les DETECTED Fast appliqués par main utilisent la frame de calcul Fast issue des vues Fast déjà détenues par main.
Fast transmet son ID de frame via `FastMaskView.last_detected_frame_id`; l’événement Fast DETECTED ne modifie pas `Mask.last_detected_frame_id`.
**Schéma et sélection dumper :** le schéma LifecycleRecord utilise `event_frame_id`, non `frame_id`; `Bench.emit_lifecycle` lève dès l’émission si la valeur est `None`, un bool, non-int ou négative. Le dumper sélectionne uniquement `event_frame_id`; un miss du ring incrémente et expose `ring_miss` et `missing_frame_count` via `stats()` et logue un warning, sans substitution de frame.
FrameContext (L2.1b) a été intégré après L2.2 et validé par run réel; sa fiche autonome en décrit le contrat. E2/CT-1, puis le lot CT-2/CT-3/CT-4 instrumenté, ont précédé la validation runtime avant L3.1. Les corrections documentaires correspondantes ont été intégrées avec L2.2.
**Événements hors cycle :** aucun chemin actuel n’émet d’événement lifecycle hors cycle. `main` conserve `last_processed_ctx`; si un tel chemin (reload/arrêt/purge) est ajouté ultérieurement, il devra utiliser ce contexte. Aucun émetteur hors cycle ni comportement associé n’est ajouté en L2.1b.
**Horodatage diagnostique :** `event_ts` continue d’être pris avec `time.perf_counter()` et n’est qu’un diagnostic; il ne représente ni temps de capture, ni temps métier.
`tracker/tracker.py` est inclus. Lors de L2.2, `Bench.last_events()` lisait `_events` sans `_probe_lock` (`bench.py`, autour des emplacement de code); cette lecture a été synchronisée dans le lot distinct R3, validé par run réel le 2026-12-12. Le modèle de buffer/drain n’a pas été modifié par L2.2.
**P05.7.5 (payload Fast):** le payload lifecycle Fast ne transporte plus `last_detected_frame_id` comme identifiant d’événement; il porte l’ID explicite fourni à l’émission. Les remplacements `FastMaskView` des résultats de tracking conservent leur usage de provenance `last_detected_frame_id`. Aucun changement de tuple.
**Validation de ce lot :** compilation de tous les fichiers livrés, audit statique des appels obligatoires et tests ciblés d’émission invalide, propagation Fast et ring miss. Cas EXPIRED : validation par run réel de l’utilisateur; aucun test dédié n’a été ajouté. Aucune autre validation runtime n’est revendiquée.
**Risques / effets :** API intentionnellement incompatible pour appeler sans ID explicite; aucun chemin hors cycle émetteur n’existe actuellement; `main` conserve le contexte traité pour un besoin futur. Les transitions métier ne sont pas autrement modifiées.

### L2.1b — FrameContext (validé (run réel OK))

**Contrat et portée :** `FrameContext` est une `@dataclass(frozen=True, slots=True)` contenant exactement `frame_id`, `frame_ts` et `frame`. Il est créé par `CaptureThread._publish` après la copie déjà existante et le gel du tableau; le champ `frame` référence ce même ndarray read-only, sans copie additionnelle du contexte. La validation échoue si le tableau est writable, si `frame_id < 0` ou si `frame_ts is None`. `wait_for_frame` retourne `(status, ctx)`; le ring conserve des objets `FrameContext` et le dumper lit `ctx.frame_id` et `ctx.frame`, sans changer les fichiers produits.

**Fichiers touchés :** `capture_thread.py`, `detect_thread.py`, `fast_track_thread.py`, `main.py`, `frame_dumper.py`, `Global_Bug.md`.

**Décisions finales :** Le contexte contient exactement les trois champs indiqués plus haut et référence le ndarray read-only existant, sans copie supplémentaire. Il est créé dans `_publish`, retourné par `wait_for_frame`, propagé dans `main`, aux entrées Slow (`give_frame`) et Fast (`give_frame_and_views`), ainsi qu’à `tick`; les sorties Slow (L3.1) et Fast (L5.1a) restent hors périmètre. Les contrats Tracker/registry et `event_frame_id: int` de L2.2 ne changent pas. Le ring conserve les `FrameContext` sans copie additionnelle; la dataclass est figée et applique les validations fail-fast indiquées. `main` conserve `last_processed_ctx` actualisé à chaque cycle traité. Aucun chemin réel hors cycle (reload, stop, purge) n’émet d’événement aujourd’hui, donc aucun comportement d’émission n’est ajouté. Le dumper lit ID et image depuis le contexte; format et fichiers de sortie inchangés.

**Hors périmètre :** le défaut Slow où `DetectThread.get_result` ne retournait pas le `frame_id` analysé, tandis que `main.py` lignes ~181–199 attribuait les détections à l’ID/l’image du cycle courant, a été traité en L3.1; les signatures et sorties Slow ont été migrées dans ce lot. Les sorties Fast restent en L5.1a. Aucun chemin lifecycle hors cycle n’est inventé ou ajouté.

**Notes de propagation :** propager proprement le type de contexte aux sorties lorsque ces lots seront stabilisés. L’écriture de `frame_ts` dans les fichiers dumper est possible mais relève d’un lot dumper dédié.

**Validation de ce lot :** compilation `py_compile`, audit des appels/lecteurs/écrivains de ring et des entrées `give_frame*`/`tick`, vérification ciblée des validations et de l’immuabilité, puis **run réel OK**; statut : validé (run réel OK). Aucun changement comportemental hors contrat décrit.

### E2 / CT-1 — réinitialiser la référence LOST de détection (code corrigé)

Dans la branche `matched` de `Mask.transition()`, après la copie locale de l’ancienne valeur pour la latence de réactivation, effacer `lost_since_tick_frame_ts` et `lost_since_detect_frame_ts`. La latence `mask_revive_latency_ms` reste calculée depuis la copie locale; le JSON bank doit montrer `null` pour `lost_since_detect_frame_ts` après la reprise. Le défaut est corrigé dans le code; la validation/clôture de ce lot exige un **run réel uniquement** et la vérification de la valeur `null` dans le JSON bank. Aucun test unitaire ne remplace cette preuve runtime.

Observation, non défaut : lors d’une reprise, `DETECTED` est émis avant `mark_matched` (`tracker.py:<fonction>`); l’état post-transition et les valeurs antérieures nécessaires au record sont traités dans CT-5 / lot dumper. E2 suit L2.1b et précède CT-2/CT-3.

### Lot continuité — CT-2/CT-3/CT-4 — timestamps explicites, accessor et invariant

**Règle métier CT-2 :** référence de continuité = dernière mise à jour Slow, sinon détection initiale. `Mask.continuity_ref_frame_ts` est l’unique accessor de cette référence. `last_slow_frame_ts is None` indique l’absence; `0.0` reste une valeur valide.

**Modifications livrées :**

- **CT-3 — `mask.py:<fonction>,96` :** `last_slow_frame_ts` vaut `None` par défaut dans `Mask` et `FastMaskView`; l’accessor `Mask.continuity_ref_frame_ts` applique exactement la règle CT-2.
- **CT-2 — `associator.py:<fonction>` :** utiliser `mask.continuity_ref_frame_ts`; âge calculé depuis la référence de continuité.
- **CT-3 — `motion.py:<fonction>,71,78,153–154,167,188–189,202–203` :** remplacer les tests sentinelles numériques par `is None` / `is not None`; ne faire les soustractions qu’après vérification de présence. Aux emplacement de code et 201, la sélection Fast est `last_slow_frame_ts is None or last_fast_frame_ts > last_slow_frame_ts`.
- **CT-3 — `fast_track_thread.py:<fonction>` :** contrôler `last_fast_frame_ts is not None`, sans exclure `0.0`.
- **CT-3 — `bank.py:<fonction>,116` :** arrondir `last_slow_frame_ts` seulement s’il n’est pas `None`; autrement sérialiser `null`.
- **CT-3 — `registry.py:<fonction>,58,67,75–77` et `tracker.py:<fonction>` :** `MaskRegistry.create()` n’accepte plus `ts`; `detected_frame_ts` est obligatoire et alimente le timestamp de détection et les timestamps lifecycle. Si absent, création ignorée et compteurs incrémentés, dont `registry_create_missing_detected_frame_ts_total`. L’appelant passe ce champ obligatoire; il ignore sûrement le masque retourné si `None`.
- **CT-3 — `tracker.py:<fonction>,140` :** la dérive Fast ne fait aucune soustraction si `last_slow_frame_ts is None`; dans ce cas elle reste infinie et la logique existante de rejet s’applique.
- **CT-4 — `mask.py:<fonction>` :** à la fin de chaque `Mask.transition()`, vérifier l’équivalence entre état `LOST` et présence des deux timestamps LOST. En cas de violation, incrémenter `mask_transition_ct4_invariant_violation_total` et journaliser un avertissement; aucune exception ni autre mutation.

**Validation / statut :** patch livré, à valider par run réel. La compilation et les contrôles statiques ne remplacent pas la validation runtime; vérifier en particulier `last_slow_frame_ts: null` dans le JSON bank avant une mise à jour Slow, puis une valeur numérique après, et l’absence de violations CT-4.

### Invariant LOST — CT-4 — instrumentation uniquement

À la fin de chaque `Mask.transition()`, `state == LOST` si et seulement si `lost_since_tick_frame_ts` et `lost_since_detect_frame_ts` sont tous deux définis. En cas de violation, le code livré incrémente un compteur nommé et journalise un avertissement sans lever d’exception. La progression vers un fail-fast n’est pas comprise dans ce lot; elle ne pourra être envisagée qu’après un run réel propre et une décision ultérieure explicite. La validation runtime CT-4 précède L3.1.

### R3 — lecture Bench synchronisée (validé par run réel, 2026-12-12)

**Fichier :** `bench/bench.py`.
**Contrat :** `last_events()` prend `_probe_lock` et retourne `list(self._events.values())` dans la section critique; la lecture est non destructive et `snapshot_events()` conserve son comportement avec vidage.
**Statut :** validé par run réel le 2026-12-12; livré séparément de L3.1. Aucun autre changement de logique ou de buffer n’est inclus.

### L3.1 — résultat Slow et provenance source (validé par run réel, 2026-12-12)

**Points :** A2-L3, P05.3.10, P05.3.12–3.13.
**Fichiers des cartes détaillées :** `threads/detect_thread.py`, `main.py`, `tracker/tracker.py`, `tracker/associator.py`, `tracker/models.py`, `bench/bench.py`, `bench/lifecycle.py`. `bench/frame_dumper.py`, `tracker/registry.py` et `core/mask.py` sont des points de propagation/audit; le lot ne change pas `LifecycleRecord`. La suppression de la condition `last_fast_frame_ts` dupliquée est aussi incluse dans `threads/fast_track_thread.py`.
Dans `bench/lifecycle.py`, `DetectionRecord.frame_id` devient `source_frame_id`; `LifecycleRecord.frame_id` reste inchangé.
**Dépendances :** L2.2; L2.1b, E2/CT-1 et CT-2/CT-3/CT-4 validés par run réel; A3 slot atomique existant. Préconditions runtime satisfaites.
**Contrat :** `SlowResult(frozen=True, slots=True)` contient `ctx`, `boxes: tuple[Box, ...]`, `done_ts`, `seq`; `source_frame_id` est une propriété de `ctx.frame_id`. `get_result()` renvoie l’objet seul (`None` avant résultat). `seq` remplace les versions antérieures avec la comparaison strictement supérieure dans `main` et les sauts intermédiaires possibles. `Detection.source_frame_id` est obligatoire et `Detection` demeure mutable; `DetectionRecord` utilise aussi `source_frame_id`. Le phash vient de `result.ctx.frame`. Tout événement causé par Slow (DETECTED/CREATED/CONFIRMED/REVIVE) utilise `event_frame_id=source_frame_id`; les événements tick, LOST et EXPIRED gardent la frame courante. Aucun champ source n’est ajouté à `LifecycleRecord`.
**Décisions consignées :** `source_frame_id` dérive de `ctx.frame_id`; `SlowResult` et ses boîtes sont publiés en tuple, sans mutation des boîtes après publication. `box.scores` et `box.template` restent partagés avec `Detection`. Les événements Slow utilisent l’ID source, tandis que tick/LOST/EXPIRED utilisent l’ID courant sans champ source dans `LifecycleRecord`. Aucun `Event` Slow n’est ajouté, car `seq` suffit. Points ouverts : `Detection` reste mutable; faire consommer `result.ctx` par le dumper en L7.2/CT-5.
**Validation :** compilation `py_compile` des modules modifiés et contrôles statiques, puis validation par run réel le 2026-12-12. Le lot est clôturé.
**Suivis après le run de validation :**

- Observation d’un REVIVE avec `event_frame_id == source_frame_id` : non rapporté lors du run de validation, à confirmer lors d'un prochain run.
- Nombre de ring miss : non mesuré lors du run de validation ; à relever pour arbitrer l'avancement de L7.2 (CT-5, passage de `result.ctx` au dumper).
  **Risques / effets :** les `Box`, `box.scores` et `box.template` sont partagés et ne doivent pas être mutés après publication. Le dumper garde pour l’instant sa sélection par `event_frame_id`; un ring miss reste compté, jamais compensé par une frame courante.

### L4.1

**Statut :** Validé par run réel le 2026-12-12; les compteurs Slow/A1 observés comprennent `slow_result_stale_total`, `slow_result_nonmonotonic_total`, `slow_generation` et `a1_*`. L’enforcement A1 et les changements lifecycle restent hors de ce lot.

**Points :** A4, A6.1, A6.2, A1/P05.3.15 (observation), ARB-15 (Slow vide frais/génération), P05.3.14 et P05.3.11.
**Fichiers modifiés :** `main.py`, `tracker/models.py`. `bench/bench.py` n’a pas changé : son API existante `count`/`gauge` expose déjà ces mesures; aucun changement de registry n’est requis.
**Dépendances / prochaine étape :** L1-L3 et résultat Slow de L3.1; L4.1 est livré avant L5.1a. Prochain lot : L5.1a, puis L5.1b, L5.1c et L4.2. Aucun comportement lifecycle ou expiration nouveau n’est ajouté par L4.1.
**Validation par run réel (2026-12-12) :** L4.1 est validé; les compteurs `slow_result_stale_total`, `slow_result_nonmonotonic_total`, `slow_generation` et `a1_*` ont été observés. L’observation A1 n’active pas l’enforcement ni le flou, qui restent différés à L6.1.
**Risques / effets :** Aucun recours à `perf_counter` pour l’âge métier; une anomalie d’ordre/fraîcheur peut affecter la durée d’application des masques.

**Décisions et invariants L4.1 :**

- Âge Slow = `ctx.frame_ts - result.ctx.frame_ts`; rejeter si strictement supérieur à `runtime.tracker.max_slow_age_s` (`max_slow_age_s`).
- Monotonie comparée à la dernière frame Slow acceptée : `result.ctx.frame_ts <= last_slow_frame_ts` est rejeté; `None` initial accepte.
- `main` possède `slow_generation` (entier, publié en gauge), incrémenté à chaque Slow accepté/frais, boîtes vides comprises.
- Aucune nouvelle règle lifecycle ou expiration ; le comportement actuel reste en place jusqu’à L5.1a et L4.2.
- Slow frais vide n’appelle pas `apply_slow_detections`, ne modifie pas le chemin d’application non vide et ne provoque pas de perte immédiate; il avance seulement la génération et réinitialise l’ancre fraîcheur. Le tick existant reste inchangé.
- `TrackerConfig.a1_enforce` vaut `False` par défaut et n’est pas utilisé pour modifier le flou. Les sondes A1 sont observation seulement; gel déclenché une seule fois quand l’âge de la dernière Slow acceptée dépasse strictement le seuil, reprise comptée à la première Slow acceptée après ce gel.
- TS-1 pour timestamp absent reste appliqué par `_skip_missing_frame_ts("apply_slow_detections")`; aucun nouveau compteur n’est introduit.
- Un résultat dont `seq` n’est pas supérieur à `last_detect_seq` est ignoré; seuil d’âge strict (`>`), égalité acceptée si le contrôle de monotonie passe.
- Ordre des contrôles d’un résultat candidat : séquence → monotonie → âge.
- Tout `seq` candidat supérieur est consommé avant monotonie/âge. Un résultat rejeté ne change ni `slow_generation`, ni l’ancre Slow acceptée, ni les mises à jour tracker.
- Seul un résultat accepté/frais fixe `slow_updated`; non vide suit le chemin existant d’application; vide ne fait que les mises à jour de génération/ancre. L’ordre Slow/Fast et le tick existants sont autrement inchangés.

**Compteurs et gauges exposés par l’API existante de `bench/bench.py` :**

| Nom                              | Type         | Sémantique                                                                    |
| -------------------------------- | ------------ | ----------------------------------------------------------------------------- |
| `slow_result_nonmonotonic_total` | compteur     | Résultat rejeté si `frame_ts` n’est pas postérieur au dernier Slow accepté.   |
| `slow_result_stale_total`        | compteur     | Résultat rejeté si son âge dépasse strictement `max_slow_age_s`.              |
| `slow_generation`                | gauge entier | Nombre cumulé de résultats Slow acceptés/frais, y compris résultats vides.    |
| `a1_frames_since_slow`           | gauge entier | Écart à la frame Slow acceptée; avant la première, valeur `frame_id` courant. |
| `a1_freeze_total`                | compteur     | Incrémente une fois au premier dépassement strict de `max_slow_age_s`.        |
| `a1_resume_total`                | compteur     | Une incrémentation au premier résultat Slow accepté après un gel A1 observé.  |

**Point ouvert L5.1c / TS-1 :** `main.py` conserve le fallback `last_detected_ts = 0.0` (hérité de L4.1). L5.1a évite désormais `apply_fast_detections` avant le premier Slow accepté; L5.1c remplace le fallback par le contrat TS-1/TS-2 (`None`, aucune valeur numérique de repli). La grâce par masque A6.2 est intégrée en L4.2 avec lifecycle/drain.

### L6.1

**Points :** A1/P05.3.15.
**Fichiers :** main.py, threads/send_thread.py, tracker/tracker.py.
**Dépendances :** L4 complet et L5.1c validé par run réel.
**Checklist visuelle :** Gel garde dernière frame floutée; reprise floutée plein écran jusqu’à Slow frais concordant.
**Risques / effets :** Faux négatif possible si âge/source frame erroné; impact écran entièrement flou.

### L7.1

**Points :** P3/P4, P3/P4 calibration, P05.3.7–3.8.
**Fichiers :** core/mask.py, tracker/motion.py, tracker/associator.py, config/config.yaml.
**Dépendances :** L4.2 cycle de vie et L5 Fast; A10 génération en place.
**Checklist visuelle :** Rectangle d’affichage stable, contenu écran; la taille d’ancre ne rétrécit pas; recalibrage après changement géométrie. **C4 / recalage :** décider et calibrer `dt_cap` (0.35 serait refusé par C4), activer `dt_cap >= max_slow_age_s` dans `TrackerConfig.__post_init__`, retirer alors la règle provisoire `build_runtime_config` `dt_cap >= capture_gap_s`, et tester en jeu le recalage d’un Slow ancien jusqu’à la frame courante sans troncature. Traiter aussi l’amortissement `abs(dt)` non plafonné (`motion.py:<fonction>,171`) dans le même lot.
**Risques / effets :** Croissance, clamp et arrondi à valider visuellement; le plafond `matchTemplate` reste à décider en L7.1.

### L7.2

**Points :** P05.7.2, P05.7.3, P05.7.4, P05.7.7.
**Fichiers :** capture/selector.py, threads/capture_thread.py, bench/frame_dumper.py, config/config.yaml, bench/jsonl_writer.py.
**Dépendances :** L1 timebase, L2.2 event_frame_id, L4.2 drain/REMOVED.
**Checklist visuelle :** Ring temporel retient durée; event frame exact ou miss explicite; tail futurs sans doublons; shutdown dans délai défini. La taille du ring et la politique de copies de frames restent à décider en L7.2.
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
  - **Références de code / preuve source :** threads/capture_thread.py:wait_for_frame/\_publish, L70–93; main.py:main, L126–153 — Conforme au segment A3 du contrat : ID distinct, slot atomique, notification et transfert de contexte; l’exposition Slow reste traitée à part en A2-L3.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Nouvelle frame par ID, transfert atomique et attente conditionnelle » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.1a — statut : Conforme** (avancement source : terminé; décision source : décidé).
  - **Références de code / preuve source :** capture/selector.py:SourceSelector.\_probe, L148–165; capture/tools/test_sources.py:\_run, L115–128 — Compteur de probe et compte d’essai ne s’incrémentent que pour OK; NO_NEW_FRAME dort 5 ms; CLOSED interrompt la sonde/test.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Test de source distingue statuts et ne compte que OK » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L1

Statut L1.1 : vérifié sans réserve; le contrat de base de temps est indiqué dans la fiche L1.1. Les reliquats de dérive Fast et le contrat TS-2 sont affectés à L1.2 sans réouverture. **L1.2 : TERMINÉ, deux commits testés et validés par l’utilisateur (détails dans la fiche et le journal ci-dessus).** Base de temps et contrat complet de configuration. P05.7.1 est clos sous hypothèse H-capture. Points: P05.2, A5.1/A5.2/A5.3, A8/A8.1, P05.7.1, W2-c/W2-d, point source D2 (target_fps), P09 (contrat/assemblage RuntimeConfig en L1; réalisation du reload et snapshot complet cohérent par cycle en L8.2 après P07; chemin main désactivé en L1.1 et appel Fast commenté en L1.2).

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
  - **Références de code / preuve source :** `tracker/models.py:TrackerConfig.__post_init__` (dont `models.py:<fonction>`, qui accepte actuellement l’égalité Fast) et `config/config.yaml`. Les valeurs YAML vérifiées sont `fast_lost_after_s=1.2`, `fast_max_drift_s=0.5` et `max_slow_age_s=0.5`; le couple C1 respecte bien l’inégalité stricte `1.2 > 0.5`.
  - **Définitions A8 — contraintes temporelles (formule, garantie, lot d’activation, emplacement de validation) :** - **C1** - **Formule normative** : `fast_lost_after_s > fast_max_drift_s` (strict) - **Garantie** : Un masque Fast vit plus longtemps que la dérive tolérée. `models.py:<fonction>` accepte actuellement l’égalité; la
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

Contrats de frame et enregistrement des événements. I1 est engagé dès L2.0; les noms temporels et le schéma bank (A9.1/A9.2) ont été livrés en L2.1; l’identité lifecycle `event_frame_id` (A9.1a) et P05.7.5 ont été livrés en L2.2. Statut I1 : **L2.0 clos; renommage L2.1 livré; L2.2 livré** — les substitutions implicites vérifiées et entrées None ont été traitées en L2.0; les lots L2.1 et L2.2 sont consignés ci-dessus. Ne pas inférer une validation runtime/visuelle au-delà des validations déclarées.

- **I1 — statut : L2.0 clos; L2.1 renommage livré; L2.2 identité lifecycle livrée.** Cette synthèse décrit les lots effectivement livrés; l’audit historique ne prévaut pas sur les contrats et résultats postérieurs consignés ci-dessus.
  - **Références de code / preuve source :** les noms courants incluent `last_slow_frame_ts`, `last_fast_frame_ts`, `last_matched_tick_frame_ts`, `lost_since_tick_frame_ts` et `last_seen_detect_frame_ts`; registry expose `tick_and_expire`; LifecycleRecord utilise `event_frame_id`. Les références ligne historiques décrivant substitution implicites/noms antérieurs sont conservées uniquement comme contexte d’audit pré-lot.
  - **Validation source / action de vérification :** Les contrats L2.2 et les tests ciblés sont consignés dans la fiche L2.2; la validation utilisateur déclarée des lots L2.0/L2.1 est distincte de l’exécution ciblée de cette révision.
- **A9.1 — statut : livré (L2.1, provenance `last_detected_frame_id`; L2.2, ID événement `event_frame_id`).**
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord; bench/bench.py:Bench.emit_lifecycle; bench/frame_dumper.py:on_events — Le schéma LifecycleRecord porte `event_frame_id`, Bench.emit_lifecycle valide l’ID à l’émission et le dumper lit cette clé; les lignes précises varient selon les changements L2.2.
  - **Validation source / action de vérification :** Pour L2.1 uniquement, l’audit historique n’atteste pas de vérification ciblée du contrat LifecycleRecord ni des renommages `event_frame_id`/`last_detected_frame_id`; ce constat ne décrit pas L2.2. Les vérifications ciblées L2.2 ont été exécutées : voir § « Points affectés à L2 », entrée P05.7.5.
- **A9.2 — statut : livré en L2.1 (clé `snap_wall_ts`).**
  - **Références de code / preuve source :** core/bank.py:Bank.add_observation — Le schéma/record emploie `snap_wall_ts` pour le temps mural du snapshot; les références ci-dessus sont historiques et provenaient de l’audit antérieur au renommage L2.1.
  - **Validation source / action de vérification :** Validation de cette révision centrée sur L2.2; statut de livraison L2.1 consigné, aucune nouvelle validation de bank réalisée ici.
- **P05.7.5 — statut : livré en L2.2; tests ciblés de ce suivi exécutés lors de cette révision.**
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord utilise `event_frame_id`; `Bench.emit_lifecycle` vérifie l’ID à l’émission; `FrameDumperWriter.on_events` lit `event_frame_id` et `_select` compte/expose un ring miss. Validation ciblée rapportée dans cette révision.
  - **Validation source / action de vérification :** Contrat vérifié ici: ID invalides refusés à l’émission, ID valide accepté; ring miss compté et exposé par le dumper; voir le rapport d’exécution de cette révision.
- **A9.1a — statut : livré en L2.2 (complément `event_frame_id` du schéma).**
  - **Références de code / preuve source :** `LifecycleRecord` et l’enregistrement `Bench.emit_lifecycle` incluent `event_frame_id`; les autres écarts de schéma cités ici sont hors périmètre L2.2.
  - **Validation source / action de vérification :** La demande de vérification du contenu LifecycleRecord dans l’audit est historique et antérieure aux vérifications ciblées L2.2; voir § « Points affectés à L2 », entrée P05.7.5.

### Points affectés à L3

Propagation des signatures et du résultat Slow : A2-L3 (repère documentaire pour distinguer le point A2 déjà utilisé en L1.2), P05.3.10, P05.3.12–3.13. L3.1 livre `SlowResult`, `source_frame_id` obligatoire, phash de la frame analysée et mise à jour des consommateurs.

- **A2-L3 — statut : livré en L3.1 (code), validé par run réel le 2026-12-12.** Le résultat est immuable, contient `ctx`, `boxes`, `done_ts`, `seq`; `source_frame_id` est une propriété de `ctx.frame_id`.
  - **Références de code / preuve source :** `threads/detect_thread.py`, `main.py`, `tracker/models.py`, `tracker/tracker.py` — publication d’un résultat Slow lié au contexte effectivement analysé, puis consommation par séquence; les intermédiaires restent susceptibles d’être sautés.
  - **Validation source / action de vérification :** `py_compile`, contrôles statiques et run réel de clôture le 2026-12-12; les observations restant à confirmer/mesurer sont consignées dans la fiche L3.1.
- **P05.3.10 — statut : livré en L3.1 (code), validé par run réel le 2026-12-12.**
  - **Références de code / preuve source :** `main.py` passe `slow_result.ctx.frame_ts` à `Tracker.apply_slow_detections`; l’association et les mises à jour Slow utilisent ce timestamp source comme temps métier. `done_ts` reste une mesure de fin de traitement, non un temps métier.
  - **Validation source / action de vérification :** lot L3.1 clôturé par run réel le 2026-12-12; ne pas assimiler `done_ts` à `frame_ts` (voir contrat ci-dessus).
- **P05.3.12–3.13 — statut : livré en L3.1 (code), validé par run réel le 2026-12-12.**
  - **Références de code / preuve source :** `threads/detect_thread.py`, `main.py`, `tracker/tracker.py`, `bench/bench.py` — `Detection.source_frame_id` et `DetectionRecord.source_frame_id` portent l’ID Slow; le phash est découpé depuis `slow_result.ctx.frame`; les événements lifecycle Slow prennent cet ID source.
  - **Validation source / action de vérification :** lot L3.1 clôturé par run réel le 2026-12-12; événements tick/LOST/EXPIRED sur l’ID courant et règle de ring miss du dumper conservés (mesure à suivre selon la fiche L3.1).

### Points affectés à L4

Application Slow, lifecycle et événements; observation A1. A4, A6.1/A6.2, A1/P05.3.15 (mode observation), P05.3.14/.6/.9/.11, ARB-15/ARB-16 et point combiné, ARB-14, P05.7.6/.8 et points d’audit associés. Les appels lifecycle utilisent event_frame_id final de L2.2.

- **A4 — statut : Implémenté (CT-3/L4.1), validé par run réel avec L4.1.** `last_slow_frame_ts` est nullable et L4.1 ne l’avance que sur un résultat Slow accepté.
- **A6.1 — statut : Implémenté en L4.1, validé par run réel.** `main.py` applique le seuil strict `max_slow_age_s` et `slow_result_stale_total` a été observé; la mesure runtime ne reste pas à faire.
- **A6.2 — statut : Partiel; contrôles de monotonie L4.1 validés par run réel.** Les résultats rejetés ne modifient pas le tracker. La grâce par masque est intégrée en L4.2 avec drain/lifecycle; les sentinelles TS-1/TS-2 sont traitées en L5.1c.
- **A1/P05.3.15 — statut : Partiel (observation L4.1 validée par run réel; enforcement différé à L6.1).** `main.py` publie `a1_frames_since_slow` et compte une seule transition d’observation gel/reprise (`a1_freeze_total`, `a1_resume_total`); `TrackerConfig.a1_enforce=False` est réservé au futur enforcement et n’altère pas le flou. Le voile plein écran et son comportement reprise restent à faire en L6.1.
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
- **ARB-15 — statut : Avance de génération implémentée en L4.1 et validée par run réel.** Chaque Slow accepté, y compris vide, incrémente `slow_generation`; le lien à l’enforcement A1 n’est pas activé ici et reste différé conformément au plan.
- **ARB-16 — statut : Non conforme (à livrer en L5.1b; dérogation temporaire documentée jusqu’à ce lot).**
  - **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire, L92–120; tracker/models.py:TrackerConfig, L14–20, 52–75 — Expiration historique basée sur une durée depuis last_matched_tick_frame_ts; aucune formule max(last_slow+lost_after, last_fast+fast_lost_after) ni garde PENDING/TENTATIVE.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Échéance absolue combinée et expiration non confirmés/garde-fou Slow-gap » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.6 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask.transition, L142–181; tracker/registry.py:MaskRegistry.mark_matched, L81–90 — mark_matched déclenche la transition générique sans refuser timestamp non monotone/seq répété; champs mêlant bases capture et traitement.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Monotonie temporelle par source dans les champs masque » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.9 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:Mask/to_dict, L87–131, 216–243; bench/bench.py:BenchRegistry — Aucun champ fast_suspect, sérialisation ou compteur fast_lost_report_total/rejets.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_suspect exposé et compteurs de perte associés » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.11 — statut : Implémenté en L4.1 et validé par run réel.** Le rejet Slow par âge est présent dans `main.py`; `slow_result_stale_total` a été observé.
- **P05.3.15 — statut : Partiel (observation L4.1 validée; enforcement L6.1 à faire).** La télémétrie de gel/reprise a été observée; le voile plein écran et les garanties opérationnelles de sûreté ne sont pas activés en L4.1.
- **P5-1…P5-9 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** core/mask.py:MaskState/Mask.transition, L14–17, 142–182; tracker/registry.py:MaskRegistry.tick_and_expire, L92–129 — Distinguer l’absence TENTATIVE/fast_suspect, transition générique Slow/Fast, confirmation/réactivation et TTL; les états et motifs REMOVED de la table normative ne sont pas codés.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Règles complètes de transitions et de confidentialité » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **ARB-15/ARB-16 — statut : ARB-15 livré en L4.1 et validé par run réel; ARB-16 reste à livrer en L5.1b; purge en L4.2.**
  - **Références de code / preuve source :** main.py:main, L162–198; tracker/registry.py:MaskRegistry.tick_and_expire, L92–120 — La génération globale `slow_generation` est livrée en L4.1; le rejet Fast obsolète et le calcul `expire_at` à partir des timestamps Slow/Fast restent à livrer.
  - **Validation source / action de vérification :** Run réel L4.1 du 2026-12-12 : résultat Slow vide et compteurs associés observés. Vérification de l’échéance combinée réservée à L5.1b; détails de purge en L4.2.
- **P05.7.6a — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L233–237; bench/bench.py:snapshot_events/last_events, L424–430, 461–467 — Dumper lit last_events séparément, puis push_events draine le snapshot JSONL; ce ne sont pas les mêmes copies atomiquement drainées et l’ordre d’appel peut séparer ou écraser.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fan-out atomique vers même lot events, JSONL et dumper » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.7.8a — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** bench/lifecycle.py:LifecycleEvent/**main**, L8–15, 70–73; tracker/registry.py:tick_and_expire/\_evict_one, L115–121, 145–162 — EXPIRED/EVICTED présents, pas de REMOVED ni des quatre motifs unifiés; assertion attend 6 alors que la source possède 7 événements.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « REMOVED avec motifs exacts, assertions et contrôles de consommateurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### Points affectés à L5

Fast proposeur, application exclusivement par main et snapshot isolé; fusion des tâches Fast proposeur, application par `main` et snapshot isolé, ainsi que P07 et P05.3.3–3.4. Pas de mutation registry par worker.

- **A10 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L160–198; threads/fast_track_thread.py:get_results/\_worker, L140–142, 175–225, 422–425; tracker/tracker.py:apply_fast_detections, L112–161 — Main bloque Fast lorsque Slow_updated (if fast_enabled and not slow_updated); un Slow vide n’est pas appliqué (slow_updated and new_plates). La génération globale `slow_generation` est livrée en L4.1; sa transmission avec les résultats Fast et le rejet des générations anciennes restent à livrer en L5.1a.
  - **Validation source / action de vérification :** Vérification ciblée L5.1a à effectuer : ordre Slow→Fast à chaque tour, propagation de `slow_generation` aux résultats Fast et rejet des générations anciennes; l’existence de la génération globale est validée avec L4.1.
- **A7 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/\_worker, L50–53, 350–359; tracker/registry.py:force_lost, L131–142; main.py:main, L181–195 — Fast reçoit registry et appelle directement force_lost; aucun payload fast_lost_report transmis au main ni gardes/reasons A7.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_lost_report transmis/appliqué par main, gardes de grâce/âge/génération » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P07 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/give_frame_and_views/reset_from_snapshot/\_worker, L50–53, 111–138, 350–359; core/mask.py:FastMaskView/to_fast_view, L31–62, 184–214; main.py, L93–97, 155–158 — Le worker reçoit le registry, mute par force_lost, et partage des views mutables (template/signature/fast_kin); payload est tuple, sans FastTrackResult/statut/génération. get() retourne aussi le Mask mutable.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fast à écrivain unique, vues détachées et résultats typés, plus de registry worker » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **P05.3.3–3.4 — statut : Non conforme** (avancement source : à faire; décision source : décidé).
  - **Références de code / preuve source :** main.py:main, L181–195; threads/fast_track_thread.py:\_worker, L347–368; tracker/registry.py:force_lost, L131–142 — Aucune hiérarchie de génération Slow; Fast émet CONFIRMED et peut forcer directement LOST dans registry au lieu de renvoyer un rapport non confirmant au main.
  - **Validation source / action de vérification :** Exécuter une vérification ciblée de « Priorité Slow et signal Fast de perte/suspicion sans confirmation » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **Décision de détacher les instantanés Fast et de supprimer son accès direct au registry — statut : Non conforme** (avancement source : à faire; décision source : décidé).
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
  - **Références de code / preuve source :** bench/frame_dumper.py:on_events/\_select — L2.2 a corrigé la sélection pour utiliser `event_frame_id`, et le ring miss est compté/exposé (`ring_miss`, `missing_frame_count`) avec warning; les tails futurs immédiatement traités comme misses et `_seen` non borné restent à traiter en L7.2. Les lignes d’audit historiques décrivant une recherche par ID du masque ne sont plus actuelles.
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

## Journal de mise à jour documentaire (étapes 1 à 8)

1. **L1.1/P05.2** — Ancien : P05.2 non conforme et audit temporel à faire; L1.1 avec réserves/reliquats. Nouveau : base `perf_counter()` commune vérifiée sans réserve sur cv2/dxcam/mss/wgc, `frame_ts` inchangé jusqu’à la sortie; P05.2 clos et tâche d’horloge WGC retirée.
2. **L1.3** — Ancien : lot absent. Nouveau : contrat frame RGB déclaratif (inchangé) et `frame_ts`; résolution source annoncée uniformément, référence `screen.*`; validation centralisée, rejet avant publication, ID stable, streak corrigé, arrêt invalide distinct (`stop_reason=invalid_frame`) des erreurs source (`max_errors`), journal au premier écart/changement de cause; ring laissé à L7.2.
3. **H-capture/P05.7.1** — Ancien : partiel et mesure DXCam préalable bloquante. Nouveau : texte H-capture complet défini une seule fois dans le journal des décisions; P05.7.1 clos sous hypothèse, sans mesure préalable.
4. **Callback WGC** — Ancien : aucun point différé explicite. Nouveau : remplacement du booléen par un compteur reporté hors lot et hors critère de clôture.
5. **Ordre** — Ancien : L2.1 et L2.2 suivant L1.2. Nouveau : L1.3 → L2.0 (I1 seulement, transitions LOST inchangées) → L2.1 (renommage) → L2.2; tables et fiches réordonnées.
6. **L5.1** — Ancien : la garantie de retard non négatif pouvait sembler générale. Nouveau : elle concerne uniquement un événement Fast perdu; risque des masques LOST non floutés explicitement OUVERT.
7. **Lisibilité** — Redondances temporelles remplacées par des renvois; terminologie source harmonisée; les raisons confidentialité/horloge commune sont conservées.
8. **Cohérence L1.3 (relecture intégrale).** (a) Conservé le contrat RGB existant inchangé et restauré les conversions/ordres de canaux originaux dans les quatre sources; les consommateurs `cv2.COLOR_RGB*` sont cohérents avec ce contrat; (b) harmonisé la résolution faisant foi sur `screen.width/height` → `CaptureConfig.screen_w/screen_h`, supprimé du texte normatif les anciens traitements divergents MSS fail-fast vs cv2/WGC warning, et décrit les mécanismes d’annonce réellement distincts (CV2/MSS synchrones, DXCam/WGC à première frame); (c) séparé `GrabStatus.ERROR`/`stop_reason=max_errors` de l’arrêt de validation `stop_reason=invalid_frame`, présenté par `main.py` comme ERROR; (d) précisé que seule une frame validée réinitialise le streak et qu’une frame rejetée ne publie/incrémente pas l’ID; (e) distingué l’attente probe 5 ms du délai worker capture 1 ms; (f) rattaché explicitement le ring et ses copies à L7.2, sans changement en L1.3; (g) aligné le statut haut niveau des lots sur L1.1/L1.2/L1.3 réalisés et L2+ à venir, sans transformer déclarations utilisateur antérieures en vérifications indépendantes.

## 5. Après refacto

- Une fois le code stabilisé, créer des tests unitaires dans `tests/` avec `pytest`; aucun test n’existe actuellement. Jusqu’à leur création, les validations des lots CT-1/CT-3 et dumper reposent sur le run réel décrit dans chaque fiche; ne pas présenter `py_compile` comme une validation métier.
- Mettre à jour et vérifier `docs/bench-jsonl-schema.md`, notamment §7, uniquement après l’achèvement de la refactorisation.
- Documenter précisément les deux champs : `event_frame_id` (int requis; frame de l’événement, utilisée par le dumper) et `source_frame_id` (int requis; frame réellement analysée par Slow; hors Slow, égal à `event_frame_id`).
- Mettre à jour les outils annexes/consommateurs JSONL cités par le source, notamment agrégation, Fast, writer et lecteurs de `snap_wall_ts`; vérifier qu’ils tolèrent les records lifecycle avec les deux identifiants distincts.
- La documentation est une passe post-refacto, et non une permission de reporter les contrats de champs ou les mises à jour obligatoires des appelants aux sous-lots ultérieurs.
