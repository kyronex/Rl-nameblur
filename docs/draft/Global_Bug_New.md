# Plan directeur — Floutage des plaques Rocket League

## En-tête global

Plan autonome de refactorisation du pipeline de capture, tracking, floutage, événements et configuration. Ordre d’exécution des sous-lots : L1.1 → L1.2 → L2.1 → L2.2 → L3.1 → L4.1 → L5.1 → L4.2 → L6.1 → L7.1 → L7.2 → L8.1 → L8.2 → L8.3. Chaque sous-lot doit laisser l’application démarrable et fonctionnelle; la validation visuelle des résultats de sécurité et de stabilité demeure nécessaire. Le chemin d’exécution est hybride : Fast maintient une sortie à faible latence, Slow confirme les identités; une frame mal associée peut exposer une zone sensible. Les buffers, événements, handles et allocations doivent rester bornés en longue session.

**Conventions.** Les références de code ci-dessous sont des chemins logiques déduits des en-têtes des fichiers fournis; des sources absentes sont signalées. `frame_ts` est le temps métier de capture. `FrameContext` est le contexte immuable d’une frame; `SlowResult` est attaché à la frame effectivement analysée. `event_frame_id` identifie la frame d’un événement; `source_frame_id` identifie la frame analysée par Slow et vaut `event_frame_id` hors Slow. `main` est l’unique écrivain du registry à partir de L5.1. Les identifiants `SRC-*`, `P*`, `PH*`, `W*`, `D*` et `I*` sont des constats source, non des décisions. Les décisions utilisent exclusivement les identifiants `Lx.y-Dn`.

**Constats de code datés du 2026-12-04**; fichiers lus : `capture/base.py`, `capture/config.py`, `capture/cv2_source.py`, `capture/dxcam_source.py`, `capture/mss_source.py`, `capture/selector.py`, `capture/sources.py`, `capture/tools/test_sources.py`, `capture/wgc_source.py`, `config/config.py`, `core/timebase.py`, `main.py`, `main_freeze.py`, `threads/capture_thread.py`, `threads/detect_thread.py`, `threads/fast_track_config.py`, `threads/fast_track_thread.py`, `threads/send_thread.py`, `tracker/associator.py`, `tracker/hasher.py`, `tracker/models.py`, `tracker/motion.py`, `tracker/registry.py`, `tracker/tracker.py`, `config/config.yaml`; tous lus à la recherche pertinente ou à partir de leurs en-têtes. Date de constat : 2026-12-04. **Prérequis et limites d’audit.** La vérification de L1.1 est partielle : `core/mask.py` et `bench/bench.py` ne sont pas fournis. Les sources homonymes sont reconnues via l’en-tête interne : `config(1).py` = `config/config.py`, `config.py` = `capture/config.py`; `__init__(1).py` = `config/__init__.py`, `(2)` = `tracker/__init__.py`, `(3)` = `threads/__init__.py`, `__init__.py` = `capture/__init__.py`. Les chemins du plan qui n’ont pas de source correspondante fournie sont des cibles ou références du plan, non des fichiers examinés.

## Contraintes transverses

- **C1** — `fast_lost_after_s > fast_max_drift_s` (strict). Activation L1.2; validation dans `TrackerConfig`. Un contrôle actuel comparant seulement `<` accepte l’égalité.
- **C2** — `max_slow_age_s > capture_gap_s` (strict). Activation L1.2; validation croisée après agrégation capture/tracker dans `build_runtime_config`. Le seuil sert au rejet Slow L4.1.
- **C3** — `max_slow_age_s < lost_after_s`. Activation L1.2; validation dans `TrackerConfig`.
- **C4** — `dt_cap >= max_slow_age_s`. Activation L7.1; validation dans `TrackerConfig`, après décision/calibrage de `dt_cap` et test en jeu. La valeur actuelle `dt_cap=0.35` ne satisfait pas C4. **C2+C4 impliquent `dt_cap > capture_gap_s`; cela ne découle pas de C2 seule.** Jusqu’à L7.1, L1.2 conserve provisoirement `dt_cap >= capture_gap_s`, puis retire cette règle en activant C4.
- **C5** — `fast_max_drift_s < unconfirmed_max_slow_gap_s`. Activation L4.2; cohérence lifecycle des non-confirmés, pas une sécurité du flou.
- **C6** — `lost_after_s <= fast_max_drift_s + fast_lost_after_s`. Activation L1.2; borne la durée de vie sans Slow.

## Résultat de l’audit demandé — `missing_ts_total`

Recherche `grep -R` dans tous les fichiers fournis (hors plan). **Trouvé :** `tracker:Tracker.tick` publie la jauge `missing_ts_total` et lit `MissingTimestampCounter.total`; `tracker:Tracker._skip_missing_frame_ts` fait de même; `tracker:MaskRegistry.tick_and_expire` publie également la jauge et lit le compteur; `core.timebase:MissingTimestampCounter` définit le compteur et `core.timebase:MissingTimestampCounter.total` en expose la valeur. **Absent des fichiers fournis :** aucun lecteur/consommateur de jauge `missing_ts_total` n’a été trouvé; aucun module `bench` n’est fourni pour identifier le backend ou un lecteur aval. **Indéterminable :** persistance, export et consommateur final des statistiques au-delà des appels `bench.gauge`. Le chemin technique des fichiers est précisé par leurs en-têtes.

## Lots et sous-lots

### L1 — Base de temps métier et assemblage de configuration complet

**Objectif :** Base de temps métier et assemblage de configuration complet.

**Prérequis (état vérifié) :** P01/P03/W2-c/W2-d et configuration de capture existants; audit P05.2 avant helper. L1.1 vérifié partiellement, car `core/mask.py` et `bench/bench.py` sont absents.

**Fichiers modifiés et fichiers lus :** L1.1 : tracker/registry.py, tracker/tracker.py, tracker/motion.py, bench/bench.py (absent), capture/base.py, core/timebase.py, core/mask.py (absent), main.py. L1.2 : config/config.py, tracker/models.py, capture/config.py, capture/selector.py, threads/capture_thread.py, main.py, config/config.yaml seulement si une clé doit être ajoutée/modifiée. Lire : capture/tools/test_sources.py, main_freeze.py et les appelants de `CaptureConfig()`, `SourceSelector.resolve`, `CaptureThread`. Ne pas modifier `capture/__init__.py`.

**Décisions :** L1.1-D1 : temps métier `frame_ts`; écart négatif = temps non écoulé; `is_elapsed` pure; compteurs instance-owned/thread-safe injectés, sans état global. Un timestamp absent fait ignorer l’opération sans mutation/expiration, incrémente `MissingTimestampCounter` et émet warning limité; compteur distinct du `NegativeDtCounter`. L1.1-D2 : `event_ts` reste diagnostic `time.perf_counter()`, à revoir L2.2. Gel reload appliqué dans main; aucun snapshot par cycle avant L8.2. L1.2-D13 : RuntimeConfig dataclass frozen simple `{capture, tracker}`, `build_runtime_config(flat)` pur, mapping et agrégation des contrôles croisés; `main.py` l’appelle une fois, journalise `ConfigError`, termine `SystemExit(1)`. L1.2-D14 : `target_fps` obligatoire et issu de `screen.capture_fps` / `capture_fps`, sans défaut; `max_slow_age_s=0.5` (à calibrer) ajouté en YAML et TrackerConfig. L1.2-D15 : `dt_cap=0.35` avec contrôle provisoire `dt_cap >= capture_gap_s`, retiré en L7.1. Pas de valeur implicite; import local de `CaptureConfig` par builder pour éviter cycle; `capture/__init__.py` inchangé.

**Contraintes :** C1,C2,C3,C6 activées L1.2; C2 après agrégation. Lecture stricte des six clés temporelles SRC-A8 (`fast_max_drift_s`, `fast_lost_after_s`, `lost_after_s`, `dt_cap`, `capture_gap_s`, `max_slow_age_s`) et `screen.capture_fps`. Les décisions ouvertes provisoires sont dans les identifiants L1.2-Dn ci-dessous.

**Reports vers d’autres lots :** L2.1 suit le timebase; max_slow_age_s consommé L4.1; C4 L7.1, C5 L4.2; reload et snapshot cohérent par cycle L8.2. Pas de `unconfirmed_max_slow_gap_s` avant L4.2.

**État constaté :** À faire/non conforme selon constats source; timebase déjà présent et utilisé selon audit actuel, contrairement à l’ancien constat historique. L’écart de reload actif et la config Fast hors snapshot sont détaillés plus bas. Tests P01.2, PH0.x et P04.3 : déclarés par l’utilisateur, non vérifiés ici.

### L2 — Identité et transmission explicite du temps et des événements frame

**Objectif :** Identité et transmission explicite du temps et des événements frame.

**Prérequis (état vérifié) :** L1; audit de tous les lecteurs/écrivains; en L2.2 tous les appels `emit_lifecycle` migrés dans le même changement.

**Fichiers modifiés et fichiers lus :** core/mask.py, tracker/tracker.py, tracker/registry.py, bench/lifecycle.py, bench/bench.py, bench/frame_dumper.py, core/bank.py, main.py, threads/fast_track_thread.py.

**Décisions :** L2.2-D1 : champs dédiés `*_frame_ts`, `last_seen_frame_ts` dérivé, `last_fast_frame_ts`, `lost_since_frame_ts`, TypedDict, `snap_wall_ts`. L2.2 : `event_frame_id: int` obligatoire/non nullable, pas de sentinelle; événements hors cycle réutilisent la dernière frame traitée. Fast transmet `frame_id` dès L2.2 pour `force_lost`, `CONFIRMED`, `LOST`; raccord temporaire supprimé en L5. `event_ts` reste provisoirement diagnostic. Harmoniser la frontière `>` Fast contre `>=` de `is_elapsed` en L2.2.

**Contraintes :** Pas de numéros de ligne dans les constats; temps frame distinct du temps mural/diagnostic; aucun tick sur timeout.

**Reports vers d’autres lots :** L1 préalable; L3.1 ajoute `source_frame_id`; L4 dépend de L2.2; raccord Fast retiré L5.

**État constaté :** Constats historiques regroupés sous État constaté.

### L3 — Propager la provenance de la frame analysée par Slow et ses signatures

**Objectif :** Propager la provenance de la frame analysée par Slow et ses signatures.

**Prérequis (état vérifié) :** L2.2 final; slot atomique existant à confirmer.

**Fichiers modifiés et fichiers lus :** threads/detect_thread.py, tracker/tracker.py, tracker/associator.py, main.py, bench/bench.py, bench/lifecycle.py, bench/frame_dumper.py.

**Décisions :** L3.1-D1 : `SlowResult` immuable `(seq, frame_id, frame_ts, frame, zones, done_ts)`; `source_frame_id` entier obligatoire, égal à `event_frame_id` hors Slow; recalculer phash sur la frame réellement analysée; tous les consommateurs propagent l’ID source, sans ID courant substitué. `done_ts` est bench, jamais temps métier. Proposition d’Event Slow 3.A reste non décidée.

**Contraintes :** Frame et provenance concordantes; politique de copies remise à L7.2.

**Reports vers d’autres lots :** L2.2 préalable; L4 applique les résultats Slow; copies L7.2.

**État constaté :** Constats historiques regroupés sous État constaté.

### L4 — Application Slow, lifecycle, sûreté en observation et drain des événements

**Objectif :** Application Slow, lifecycle, sûreté en observation et drain des événements.

**Prérequis (état vérifié) :** L1-L3; L4.1 précède L5; L4.2 après L5 et avec `main` seul écrivain.

**Fichiers modifiés et fichiers lus :** tracker/registry.py, core/mask.py, tracker/models.py, tracker/tracker.py, threads/capture_thread.py, threads/detect_thread.py, bench/bench.py, bench/lifecycle.py, bench/frame_dumper.py, threads/send_thread.py, main.py, bench/jsonl_writer.py.

**Décisions :** L4.1-D1 : création Slow, fraîcheur/monotonie/grâce, âge fondé sur `frame_ts`, instrumentation SRC-A1 en observation (`a1_enforce=false`); tout Slow frais, même vide, avance `slow_generation` et invalide les résultats Fast précédents; aucune expiration ni transition lifecycle active. L4.2-D1 : après L5, échéance L4.2-D2 : `expire_at=max(last_slow_frame_ts+lost_after_s, last_fast_frame_ts+fast_lost_after_s)` en omettant le terme Fast absent; comparaison `frame_ts >= expire_at`; lifecycle, états, `REMOVED`, motifs à décider en ce lot, FIFO bornée, drain atomique et fan-out identique JSONL/Dumper. `PENDING` jamais flouté; Fast ne confirme/réactive/retire pas suspicion; seul Slow confirmé peut confirmer/réactiver.

**Contraintes :** C5 active L4.2; `unconfirmed_max_slow_gap_s=1.0` à calibrer. `REMOVED` événement et non état. Priorité d’éviction `LOST < PENDING < TENTATIVE < CONFIRMED`; promotions réinitialisent streak/miss Fast, sans effacer compteurs Slow/bench. Points ouverts 2.3 (motifs REMOVED) et règles lifecycle affectés à L4.2.

**Reports vers d’autres lots :** L3.1 et L2.2 obligatoires; génération L4.1 consommée L5.1; L4.2 post-L5; L6 après observation et Fast.

**État constaté :** État des constats sources incluant cycle de vie, compteurs, Slow vide, événements et expiration ci-dessous.

### L5 — Fast devient proposeur; `main` est l’unique écrivain du registry

**Objectif :** Fast devient proposeur; `main` est l’unique écrivain du registry.

**Prérequis (état vérifié) :** L2.2, L3.1, L4.1; Fast peut au plus avoir une frame de retard.

**Fichiers modifiés et fichiers lus :** threads/fast_track_thread.py, tracker/tracker.py, tracker/registry.py, core/mask.py, main.py, tracker/models.py.

**Décisions :** L5.1-D1 : Fast retourne un résultat typé et `fast_lost_report`; snapshot immuable et détaché; aucun registry mutable dans worker, aucune mutation hors `main`. Main applique ordre Slow/Fast et génération; résultats antérieurs à `slow_generation` rejetés. L5.1-D2 : Fast ne confirme, ne réactive ni ne lève `fast_suspect`; bypass NCC désactivé pour suspect (matchTemplate par masque/tick). Supprimer ici raccord temporaire `frame_id` Fast de L2.2. Conserver priorité `FAST_LOST_REPORT` dans accumulateur.

**Contraintes :** Verrous Fast/Slow séparés; aucune I/O, attente, envoi, traitement OCR/NCC ou copie lourde sous verrou.

**Reports vers d’autres lots :** L4.1 préalable; L4.2 finalise lifecycle après ce lot; L8.2 reconstruit Fast/config après P07.

**État constaté :** Constats regroupés en État constaté.

### L6 — Activer le flou de sûreté après observation du gel/reprise Slow

**Objectif :** Activer le flou de sûreté après observation du gel/reprise Slow.

**Prérequis (état vérifié) :** L4 complet observé et L5.1; résultat Slow vide frais de L4.1 fait avancer génération sans perte immédiate.

**Fichiers modifiés et fichiers lus :** main.py, threads/send_thread.py, tracker/tracker.py.

**Décisions :** L6.1-D1 : passer `a1_enforce=true`. Timeout sans callback ne vieillit pas l’état; reprise : plein écran flouté dès première frame jusqu’au premier résultat Slow frais dont `frame_ts` est au moins le timestamp de cette frame. Une capture morte sans notification est un risque de disponibilité connu.

**Contraintes :** Dernière image floutée conservée; pas de frame figée tardive ni sortie nette intermédiaire.

**Reports vers d’autres lots :** L4 puis L5; géométrie L7.

**État constaté :** Constats sources SRC-A1/P05.3.15 en L4 et ce jalon d’activation.

### L7 — Géométrie de tracking, recalage, ring temporel et dumper

**Objectif :** Géométrie de tracking, recalage, ring temporel et dumper.

**Prérequis (état vérifié) :** L4.2 lifecycle; L5 génération et Fast; L2.2 event_frame_id.

**Fichiers modifiés et fichiers lus :** L7.1 : core/mask.py, tracker/motion.py, tracker/associator.py, config/config.yaml. L7.2 : capture/selector.py, threads/capture_thread.py, bench/frame_dumper.py, config/config.yaml, bench/jsonl_writer.py.

**Décisions :** L7.1-D1 : ancre Slow vérité, display_rect dérivé; taille d’ancre jamais réduite; chaîne `projection → croissance suspecte → cap → floor → clamp écran`, arrondi extérieur unique. `min_mask_size=10`, planchers détecteur 30×10, `suspect_max_scale=2.0`, `dt_cap=0.35` référence à calibrer/décider; gérer damping `abs(dt)` sans plafond. Décider/calibrer dt_cap, activer C4 et supprimer contrôle provisoire. Désactiver bypass NCC pour suspect. Point 3.C (plafond matchTemplate) ouvert L7.1. L7.2-D1 : `FrameDumperConfig`, ring temporel, `ring_duration_s=3.0`, `ring_max_frames` à décider, `queue_maxsize=256`, `tail_frames>=0`, `shutdown_drain_timeout_s=2.0`; validation `queue_maxsize >= ring_max_frames`; associer par `event_frame_id`; ring borné temps et mémoire; copies à décider. Points ouverts 3.D et 3.E sans arbitrage.

**Contraintes :** Aucune référence de ligne; frame demandée exactement par event_frame_id; seuils par défaut à calibrer comme mentionné.

**Reports vers d’autres lots :** L4.2, L5, L2.2 préalables; L8 intégration ultérieure.

**État constaté :** Spécifications géométrie/ring replacées ici depuis les passages mal rangés sous L6 dans l’ancienne version.

### L8 — Pool de sortie, reload cohérent, instrumentation, profiling et recettes

**Objectif :** Pool de sortie, reload cohérent, instrumentation, profiling et recettes.

**Prérequis (état vérifié) :** RuntimeConfig/validation de L1; L4-L7 intégrés; Fast proposeur de L5 avant reconstruction coordonnée.

**Fichiers modifiés et fichiers lus :** threads/send_thread.py, main.py, core/blur.py, config/config.py, tracker/models.py, tracker/tracker.py, threads/fast_track_thread.py, tracker/registry.py, detection/detect.py, detection/mask.py, capture/selector.py, bench/bench.py et threads de capture/détection.

**Décisions :** L8.1-D1 : pool triple, propriété exclusive jusqu’au retour send, gestion arrêt/drop. L8.2-D1 : seul ici réactiver reload et snapshot cohérent par cycle; même builder/validations qu’au démarrage; reconstruire coordonné les objets détenteurs, publier une seule version par cycle; clés froides/chaudes revalidées avant publication. Reload Fast actuellement actif est un écart à L1.2; FastConfig hors snapshot reste reporté L8.2. L8.3-D1 : compteurs canoniques P05.4, mesure P08/P08.1 après P05-P07, recettes P02.2/P03.4 et non-régression. Documentation JSONL post-refacto : `docs/bench-jsonl-schema.md`, champs `event_frame_id` et `source_frame_id`, consommateurs `snap_wall_ts`.

**Contraintes :** Aucune optimisation sans profil; rétention PyVirtualCam/OBS, scénario sous envoi lent, cohérence de cycle configuration, preuve runtime avant statut vérifiable.

**Reports vers d’autres lots :** L6/L7; P07 en L5 avant P09; docs après refacto.

**État constaté :** Constats P06, P08, P08.1, P09 et preuves utilisateur reportés ci-dessous.

### L1.2 — arbitrages en attente

Les éléments suivants ne sont pas tranchés; leurs identifiants provisoires sont réservés et ne préjugent d’aucune option.

- **L1.2-D1 — OUVERT : Agrégation des erreurs dans validate.** OUVERT — contradiction à résoudre entre exception levée par **post_init** et agrégation des erreurs par builder.
- **L1.2-D2 — OUVERT : Rejet des bool pour les int.** OUVERT — décider explicitement le traitement.
- **L1.2-D3 — OUVERT : source_priority converti en tuple.** OUVERT — ne pas choisir entre list/tuple à ce stade.
- **L1.2-D4 — OUVERT : Chemins YAML dans les erreurs.** OUVERT — choisir le format des chemins.
- **L1.2-D5 — OUVERT : Lecture stricte et défauts.** OUVERT — définir étendue de lecture stricte et suppression de défauts sans inventer.
- **L1.2-D6 — OUVERT : TrackerConfig frozen.** OUVERT — choix non tranché.
- **L1.2-D7 — OUVERT : C1 stricte.** OUVERT — l’activation L1.2 est prescrite; confirmer la stratégie d’implémentation malgré le contrôle actuel acceptant seulement `<`.
- **L1.2-D8 — OUVERT : Reload de FastTrack.** OUVERT — commenter dans L1.2 ou documenter jusqu’à L8.2; aucun choix.
- **L1.2-D9 — OUVERT : FastTrackConfig.** OUVERT — reporté à L8.2.
- **L1.2-D10 — OUVERT : test_sources et main_freeze.** OUVERT — ajouter `capture/tools/test_sources.py` aux fichiers de L1.2; tester `main_freeze` au démarrage.
- **L1.2-D11 — OUVERT : Import local du builder.** OUVERT — éviter l’import circulaire; `capture/__init__.py` inchangé, ne pas le « corriger ».
- **L1.2-D12 — OUVERT : config/config.yaml.** OUVERT — retirer des fichiers L1.2 si aucune modification n’y est nécessaire.

### Décisions normatives enregistrées

Les contrats retenus et leurs identifiants uniques figurent aux lots concernés. Les arbitrages décrits dans la section L1.2 demeurent OUVERTS; aucune option n’est choisie.

## État constaté détaillé par unité source

Les unités ci-dessous reprennent les statuts et éléments probants/action de l’ancien registre; références de code sans numéros de ligne. Les tags décisionnels anciens sont retirés; les anciennes unités sous forme A-source sont préfixées `SRC-`. La série P5-1…P5-9 est fusionnée dans l’ID unique P5-9. Les tests P01.2, PH0.x et P04.3 sont déclarés par l’utilisateur, non vérifiés.

### U01 — P01.1 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** config/config.py:Config.version; tracker/tracker.py:Tracker.**init**/maybe_reload; threads/fast_track_thread.py:maybe_reload — version est un @property entier, consulté sans parenthèses; les consommateurs comparant les versions sont compatibles.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Version de configuration comme propriété » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

### U02 — P01.2 — lot L1 — statut Validé en exécution (déclaré par l’utilisateur)

(avancement source : Terminé; décision source : décidé).

- **Références de code / preuve source :** `config/config.py:Config._watch_loop` mémorise séparément le YAML observé et l’état actif, avance `_file_mtime` après tout parsing valide, conserve les valeurs froides lors d’un reload mixte et n’incrémente `version` que si une clé chaude change.
- **Validation source / action de vérification :** Rechargements chaud/froid dans `config/config.py` déclarés exécutés et OK par l’utilisateur le 1er décembre 2026; preuve non examinée indépendamment ici.

#### U03 — P02.1 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** detection/detect.py:\_build_params et \_run_pipeline; detection/mask.py:saturation_variance_mask/compute_white_mask/compute_sobel_interior_unified; config/config.yaml — Les quatre seuils attendus sont configurés et lus directement au point d’application. Aucun bloc hsv: inactif n’apparaît dans le YAML. Le seuil gris et le Sobel ne sont pas codés en dur.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Seuils réellement consommés, suppression HSV et paramètres orphelins » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U04 — P03.1 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** capture/sources.py:ALLOWED_SOURCES; capture/config.py:CaptureConfig.**post_init**; capture/selector.py:\_SOURCE_REGISTRY/resolve— Whitelist unique ("dxcam", "cv2", "mss", "wgc"), importée par validation/sélecteur et associée au registre.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Whitelist capture canonique partagée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U05 — P03.2 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** capture/config.py:CaptureConfig.**post_init**; capture/config.py:CaptureConfig — La fréquence doit être un entier positif; cible monitor exige un index >=0, cible window un nom non vide.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contrat capture : capture_fps strictement positif et validation WGC conditionnelle » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U06 — P03.3 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** config/config.yaml; capture/wgc_source.py:WgcSource.start — Le YAML garde target: monitor, monitor_index: 1, window_name: Player; c’est précisément le choix volontaire consigné, et non un défaut.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Choix WGC monitor / Player maintenu, changement de cible reporté » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U07 — P04.1 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.create — État initial sélectionné selon confirm_after, frames_matched=1; le seuil est copié au nouveau masque.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Création directe CONFIRMED si confirm_after <= 1; sinon PENDING » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U08 — P04.2 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** tracker/tracker.py:Tracker.apply_slow_detections — Après create, le chemin émet CREATED, puis immédiatement CONFIRMED lorsque l’état initial est confirmé; pas de seconde transition ici.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Événements CREATED puis CONFIRMED à la création immédiate » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U09 — P04.3 — lot L1 — statut Validé en exécution (déclaré par l’utilisateur)

(avancement source : Terminé; décision source : décidé).

- **Références de code / preuve source :** main.py:main; core/blur.py:apply_blur; core/bank.py:Bank.add_observation; bench/bench.py:BenchRegistry.emit_lifecycle — Retour utilisateur : validation bout en bout avec `confirm_after=2` déclarée OK. Les autres scénarios précis (floutage de la première frame, `is_blurrable`, ordre/présence dans Bank, bench et JSONL) ne sont pas précisés et ne sont pas réputés couverts.
- **Validation source / action de vérification :** Validation `confirm_after=2` déclarée OK par l’utilisateur le 1er décembre 2026; autres scénarios bank/bench/JSONL et `is_blurrable` non précisés.

#### U10 — PH0.1 — lot L1 — statut Validé en exécution (déclaré par l’utilisateur)

(avancement source : Terminé; décision source : décidé).

- **Références de code / preuve source :** main.py:main; main_freeze.py:\_run — L’utilisateur déclare que la comparaison à la version de référence a été exécutée et est OK; détail/référence non fourni ici.
- **Validation source / action de vérification :** Comparaison de `main(hooks)` à la référence : exécutée et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.

#### U11 — PH0.2 — lot L1 — statut Validé en exécution (déclaré par l’utilisateur)

(avancement source : Terminé; décision source : ouvert).

- **Références de code / preuve source :** capture/tools/test_sources.py:\_parse_args/\_run; capture/dxcam_source.py:DXCamSource.grab — L’utilisateur déclare les scénarios DXCam `png_fixe`, `menu` et `partie` exécutés et OK.
- **Validation source / action de vérification :** Scénarios DXCam `png_fixe`, `menu`, `partie` : exécutés et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.

#### U12 — PH0.3 — lot L1 — statut Validé en exécution (déclaré par l’utilisateur)

(avancement source : Terminé; décision source : décidé).

- **Références de code / preuve source :** capture/tools/test_sources.py:\_run; main_freeze.py:\_inject_errors/\_run; threads/capture_thread.py:CaptureThread.\_worker — L’utilisateur déclare les essais main_freeze et la comparaison à la référence exécutés et OK; les détails de ces essais ne sont pas fournis ici.
- **Validation source / action de vérification :** `main_freeze` (freeze/error) et comparaison à la référence : exécutés et OK selon déclaration utilisateur (1er décembre 2026); preuve non examinée ici.

#### U13 — SRC-A9.3 — lot L2 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** main.py:main— Le compteur FPS avance seulement après retour FRAME (ID nouveau); loop_hz est calculé par tours de boucle, y compris les attentes.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « FPS sur frame_id distincts et loop_hz » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U14 — W1 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** threads/capture_thread.py:CaptureThread.\_publish — La frame est copiée, rendue writeable=False, puis publiée sous condition.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Frame source immuable avant publication » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U15 — W2 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** threads/send_thread.py:SendThread.publish/\_worker — Condition avec gap_timeout_s, ré-envoi du buffer envoyé après timeout et compteur send_overwritten quand ready est écrasé.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Condition d’envoi avec timeout, dernière frame au timeout, mesure overwrites » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U16 — SRC-A3 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** threads/capture_thread.py:wait_for_frame/\_publish/stop; main.py:main; threads/detect_thread.py:give_frame — Slot atomique (id, timestamp, frame), attente FRAME/TIMEOUT/STOPPED, arrêt notifié, aucune répétition à ID inchangé; main ne ticke pas au timeout.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Lecture atomique nouvelle frame, attente conditionnelle, arrêt prioritaire, frame immuable » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U17 — P05.3.1–3.2 — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** threads/capture_thread.py:wait_for_frame/\_publish; main.py:main — Conforme au segment SRC-A3 du contrat : ID distinct, slot atomique, notification et transfert triplet; l’exposition Slow reste traitée à part en SRC-A2.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Nouvelle frame par ID, transfert atomique et attente conditionnelle » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U18 — P05.7.1a — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** capture/selector.py:SourceSelector.\_probe; capture/tools/test_sources.py:\_run — Compteur de probe et compte d’essai ne s’incrémentent que pour OK; NO_NEW_FRAME dort 5 ms; CLOSED interrompt la sonde/test.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Test de source distingue statuts et ne compte que OK » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U19 — P05.2 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire; tracker/tracker.py:Tracker.apply_slow_detections/apply_fast_detections/tick; tracker/motion.py — Pas d’inventaire/consignation dans les livrables. Les sources gardent plusieurs champs mélangés et comparaisons brutes, dont TTL ts-mask.last_seen_ts et fallback temporels, incompatibles avec un audit achevé et les contrats SRC-A1/SRC-A5.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Audit exhaustif des horloges/champs temporels, lecteurs/écrivains et comparaison » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U20 — SRC-A5.1 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** Aucun module time_utils/temps commun parmi les sources; tracker/registry.py:MaskRegistry.tick_and_expire — Le plan demande explicitement un petit module de base de temps; aucun n’est présent et les comparaisons restent locales.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Créer le module temps commun et is_elapsed » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U21 — SRC-A5.2 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire; tracker/motion.py:compute_predicted_rect/predict_position; bench/bench.py:BenchRegistry — Soustractions/comparaisons directes, abs(dt) et absence de negative_dt_total; >= est utilisé pour le TTL mais sans helper ni contrat général.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Remplacer les contrôles temps, gérer écarts négatifs et compteur » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U22 — SRC-A8 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé le 2026-12-03; activation répartie par lots).

- **Références de code / preuve source :** `tracker/models.py:TrackerConfig.__post_init__` (dont ``, qui accepte actuellement l’égalité Fast) et `config/config.yaml`; paramètres absents ou contraintes manquantes.
- **Définitions SRC-A8 — contraintes temporelles (formule, garantie, lot d’activation, emplacement de validation) :**
- **C1**
- **Formule normative** : `fast_lost_after_s > fast_max_drift_s` (strict)
- **Garantie** : Un masque Fast vit plus longtemps que la dérive tolérée. `` accepte actuellement l’égalité; la
  corriger.
- **Activation** : **.2**
- **Emplacement** : `TrackerConfig.__post_init__`
- **C2**
- **Formule normative** : `max_slow_age_s > capture_gap_s`
- **Garantie** : Un Slow retardé d’un seul trou de capture normal n’est pas rejeté; seuil utilisé pour rejeter un Slow trop vieux
  en.1.
- **Activation** : **.2**
- **Emplacement** : `build_runtime_config(flat)` après agrégation capture/tracker (contrôle croisé)
- **C3**
- **Formule normative** : `max_slow_age_s < lost_after_s`
- **Garantie** : Ne pas accepter un Slow plus vieux que la durée de vie d’un masque, qui viserait alors un masque déjà `LOST`.
- **Activation** : **.2**
- **Emplacement** : `TrackerConfig.__post_init__`
- **C4**
- **Formule normative** : `dt_cap >= max_slow_age_s`
- **Garantie** : Au recalage sur un Slow ancien, l’extrapolation de la frame Slow à la frame courante n’est pas tronquée.
- **Activation** : **.1** (reportée)
- **Emplacement** : `TrackerConfig.__post_init__`; décider la valeur de `dt_cap` et valider par test en jeu. La valeur actuelle 0.35
  serait refusée.
- **C5**
- **Formule normative** : `fast_max_drift_s < unconfirmed_max_slow_gap_s`
- **Garantie** : Pour les masques non confirmés, la limite de dérive Fast reste utile avant que le garde-fou Slow-gap ne les
  supprime; cohérence de paramètres, pas une sécurité du flou.
- **Activation** : **.2** (reportée avec )
- **Emplacement** : `TrackerConfig.__post_init__`
- **C6** - **Formule normative** : `lost_after_s <= fast_max_drift_s + fast_lost_after_s` - **Garantie** : Borne la durée de vie maximale sans Slow, conformément à l’échéance combinée . Valeurs actuelles : `1.2 <=
1.7`, donc cohérentes. - **Activation** : **.2** - **Emplacement** : `TrackerConfig.__post_init__`

C4 et C5 sont reportées car elles ne doivent pas changer le comportement en.2 : chacune entre avec le code qu’elle protège (recalage en.1; garde-fou lifecycle des non-confirmés en.2). En.2, conserver provisoirement dans `build_runtime_config` la règle `dt_cap >= capture_gap_s`; retirer cette règle en.1 lorsque C4 est activée. C2+C4 impliquent `dt_cap > capture_gap_s`. Les validations locales de `TrackerConfig` restent exécutables lorsque ce seul objet est construit, notamment en tests et bench.

- **Validation source / action de vérification :** Vérifier chaque formule, opérateur strict/non strict, lot et emplacement avec tests positifs/négatifs incluant les frontières; distinguer le contrôle croisé C2 de ceux propres à TrackerConfig. Aucune exécution de ces tests n’est attestée par l’audit.

#### U23 — W2-c — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** capture/config.py:CaptureConfig, **post_init**; main.py:main— Snapshot de capture dédié; valeur YAML 0,25 s strictement >0 et transmis à SendThread/attente main.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « capture_gap_s dans CaptureConfig, défaut/contrainte et transmission main » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U24 — W2-d — lot L1 — statut Conforme

(avancement source : terminé; décision source : décidé).

- **Références de code / preuve source :** capture/config.py:CaptureConfig.**post_init**; main.py:main; threads/capture_thread.py:CaptureThread.**init** — Valeur validée et transmise dans le constructeur; CaptureThread n’en relit pas une copie de cfg. Main_freeze passe par main(hooks=...).
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « max_consecutive_errors injecté par config et transmis par main » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.
- **D2 — statut source maintenu : Conforme** (avancement source : terminé; statut d’implémentation de l’arbitrage.2 : à faire, décision prise le 2026-12-03).
- **Références de code / preuve source :** La valeur actuelle `capture_fps: 120` reste le point source; l’arbitrage.2 rend obligatoire `target_fps` et exige sa transmission explicite depuis `runtime.capture.capture_fps`, sans défaut caché dans `CaptureThread.__init__`.
- **Validation source / action de vérification :** Vérifier qu’une seule valeur configurée est transmise explicitement jusqu’à CaptureThread et qu’une configuration sans target_fps est refusée; aucune exécution n’est attestée par l’audit.

#### U25 — P05.7.1 — lot L1 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** capture/base.py:GrabStatus/GrabResult; capture/\*\_source.py:grab (DXCam, cv2, MSS, WGC); threads/capture_thread.py:\_worker; main_freeze.py — Contrats et compteurs NO_NEW_FRAME/ERROR/CLOSED sont codés; timestamps pris après retrieval/callback. Mais DXCam est encore à mesurer et les validations matérielles/essais de statuts rapportés ne sont pas reproductibles ici; la validation exhaustive prescrite n’est pas établie.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « GrabStatus, timestamps source, erreur/closed et arrêt max_errors » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U26 — SRC-A5.3 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire; absence de module temps commun — Le code a certains opérateurs >=, mais aucun helper partagé; purge/TTL comparés directement. La formule d’échéance absolue n’existe pas.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « TTL >=, helper commun sur les échéances et exception » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U27 — SRC-A8.1 — lot L1 — statut Non conforme

(avancement source : à faire; décision source : décidé le 2026-12-03).

- **Références de code / preuve source :** `tracker/models.py:TrackerConfig.__post_init__` — Le contrôle Fast actuel accepte l’égalité; les contrôles temporels SRC-A8 sont absents. Les validations sont réparties comme dans le tableau SRC-A8 : seul C2 est un contrôle croisé capture/tracker agrégé par `build_runtime_config`; C1/C3/C6 sont.2, C5.2 et C4.1 dans `TrackerConfig`.
- **Validation source / action de vérification :** Vérifier les six contraintes SRC-A8 par lot, avec test des opérateurs stricts/non stricts et contrôle `build_runtime_config` de C2 après agrégation; ne pas exiger `RuntimeConfig` pour valider seule `TrackerConfig` ou `CaptureConfig` en tests/bench. Aucune exécution n’est attestée par l’audit.

#### U28 — I1 — lot L2 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:Mask/MaskKinematics; tracker/tracker.py:apply_slow_detections/apply_fast_detections/tick; tracker/registry.py — Les champs stockés historiques last_slow_ts, last_fast_ts, last_seen_ts, lost_since_ts demeurent; last_seen_frame_ts est stocké, non dérivé. Des replis vers perf_counter/ts sont présents.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Champs dédiés \*\_frame_ts, temps métier capture et suppression des replis » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U29 — SRC-A9.1 — lot L2 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord; bench/bench.py:emit_lifecycle; bench/frame_dumper.py:on_events — Aucun event_frame_id/last_detected_frame_id; frame_id reste unique et sert au dumper. emit_lifecycle n’accepte pas frame ID explicite.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contrat LifecycleRecord et renommages event_frame_id/last_detected_frame_id » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U30 — SRC-A9.2 — lot L2 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/bank.py:Bank.add_observation; en-tête core/bank.py — Le schéma/record écrit toujours snap_ts: time.time(); snap_wall_ts absent.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Renommer snap_ts en snap_wall_ts et mettre à jour les lecteurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U31 — P05.7.5 — lot L2 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord; bench/bench.py:emit_lifecycle; bench/frame_dumper.py:on_events — Pas d’ID d’événement distinct, ID explicite aux transitions ou propagation aux records; le dumper utilise la dernière détection potentiellement ancienne.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Cycle de vie record et sélection par event_frame_id » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U32 — SRC-A9.1a — lot L2 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** bench/lifecycle.py:LifecycleRecord; bench/bench.py:emit_lifecycle — TypedDict et enregistrement de champs de base existent, mais les champs requis conservent l’ancien frame_id/lost_since_ts; géométrie provient de mask.rect, temps event_ts est monotone plutôt que l’instant bench prévu dans le contrat et manque event_frame_id.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Contenu LifecycleRecord, timestamp/geometry/provenance selon contrat » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U33 — SRC-A2 — lot L3 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/detect_thread.py:DetectThread.give_frame/get_result/\_worker; main.py:main; tracker/tracker.py:apply_slow_detections — Aucun SlowResult figé. L’ID est reçu mais le worker ne le capture pas avec le résultat; get_result() rend le tuple zones/temps/version/timestamp et main attribue frame_id courant à Detection. Phash découpe la frame courante de main.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « SlowResult figé, seq/frame_id/frame/frame_ts/zones/done_ts, phash depuis source » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U34 — P05.3.10 — lot L3 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/tracker.py:Tracker.apply_slow_detections; tracker/associator.py:Associator.associate — L’association prend le temps de traitement ts=perf_counter(); mutations Slow aussi. F_s n’est pas le temps métier du cycle.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Origine Slow F_s utilisée pour association et mutations métier » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U35 — P05.3.12–3.13 — lot L3 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker/get_result; main.py:main; tracker/tracker.py:apply_slow_detections — Le worker sauvegarde l’ID à l’entrée mais le résultat n’expose pas ID/frame; main crée Detection avec l’ID courant et le tracker croppe la frame courante, pas l’image analysée.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Phash et frame_id source liés à la frame Slow analysée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U36 — SRC-A4 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.create; core/mask.py:Mask — Aucun champ obligatoire last_slow_frame_ts; création Slow laisse last_slow_ts à 0. create permet également source fast et choisit un TTL fast.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Créer Slow uniquement et initialiser last_slow_frame_ts depuis SlowResult.frame_ts » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U37 — SRC-A6.1 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/models.py:TrackerConfig; main.py:main; tracker/tracker.py:apply_slow_detections — Pas de seuil d’âge ni de rejet/comptage à l’application.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « max_slow_age_s, rejet résultats Slow périmés et compteur » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U38 — SRC-A6.2 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.mark_matched; core/mask.py:Mask.transition — Pas de seq, source arbitrée ni gardes monotones. La transition générique « matched » promeut PENDING/LOST sans distinguer Slow/Fast; aucune grâce dédiée.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Monotonie Slow seq, monotonie Fast par source, grâce/réactivation contrôlée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U39 — SRC-A1/P05.3.15 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; tracker/tracker.py:tick — Timeout ne ticke ni n’émet (partie SRC-A3 ok), mais tick utilise now=perf_counter() et last_detected_frame_ts (dernier Slow) plutôt que frame_ts courant; pas de a1_enforce, suivi fraîcheur Slow ni flou plein écran/reprise selon première frame.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « État métier fondé sur frame_ts, gel/reprise floutage strict et aucun repli » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U40 — P05.3.14 — lot L4 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** threads/capture_thread.py:\_publish; threads/detect_thread.py:give_frame/\_worker; main.py:main — Le slot latest et la mailbox Slow implémentent le remplacement plutôt que l’accumulation; aucun main_frame_skipped_total ni slow_result_overwritten_total, ni tests de décompte exact.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Dernière frame plutôt qu’une file et compteurs explicites de frames sautées/écrasées » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U41 — P5-9 (fusion avec la série P5-1…P5-9; ID unique) — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:MaskState/Mask.transition/Mask.to_fast_view; tracker/registry.py:tick_and_expire; main.py:main— Enum seulement PENDING/CONFIRMED/LOST; transition générique accepte Fast, pas TENTATIVE, fast_suspect, is_blurrable, slow_detection_count ou REMOVED. Main floute seulement CONFIRMED, contrairement aux états floutables prescrits (CONFIRMED/TENTATIVE).
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Cycle de vie PENDING/TENTATIVE/CONFIRMED/LOST, fast_suspect, floutage et suppression » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U42 — P05.7.6 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/bench.py:BenchRegistry.**new**/emit_lifecycle/snapshot_events/last_events; main.py:main — Événements indexés par mask_id, donc événements successifs du même masque écrasés; aucune FIFO/capacité/drain. last_events est une lecture distincte du snapshot/drain JSONL; les deux consommateurs ne partagent pas un lot drainé atomiquement.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Tampon FIFO borné, drain atomique et fan-out identique JSONL/dumper » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U43 — P05.7.8 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/lifecycle.py:LifecycleEvent et bloc **main**; tracker/registry.py:tick_and_expire/\_evict_one; bench/frame_dumper.py — Enum contient encore EXPIRED/EVICTED (7 membres), alors que son bloc **main** affirme qu’il y en a 6 et échoue si exécuté. Pas de REMOVED; frame_dumper commente à tort que LifecycleRecord est une dataclass; suppression/raisons non conformes.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Événement REMOVED et motifs, six membres LifecycleEvent, assertions/consommateurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U44 — Contrat Slow vide / génération — lot L4 — statut Non conforme

- **— statut : Non conforme** (avancement source : à faire; décision source : décidé).
- **Références de code / preuve source :** main.py:main; tracker/tracker.py:apply_slow_detections — La branche if slow_updated and new_plates ignore les résultats vides; pas d’appel/avancement de génération ni lien au flou.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Slow vide frais fait avancer génération et participe à sortie flou » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U45 — Contrat échéance combinée — lot L4 — statut Non conforme

- **— statut : Non conforme** (avancement source : à faire; décision source : décidé).
- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.tick_and_expire; tracker/models.py:TrackerConfig— Expiration historique basée sur une durée depuis last_seen_ts; aucune formule max(last_slow+lost_after, last_fast+fast_lost_after) ni garde PENDING/TENTATIVE.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Échéance absolue combinée et expiration non confirmés/garde-fou Slow-gap » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U46 — P05.3.6 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:Mask.transition; tracker/registry.py:MaskRegistry.mark_matched — mark_matched déclenche la transition générique sans refuser timestamp non monotone/seq répété; champs mêlant bases capture et traitement.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Monotonie temporelle par source dans les champs masque » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U47 — P05.3.9 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:Mask/to_dict; bench/bench.py:BenchRegistry — Aucun champ fast_suspect, sérialisation ou compteur fast_lost_report_total/rejets.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_suspect exposé et compteurs de perte associés » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U48 — P05.3.11 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; tracker/tracker.py:Tracker.apply_slow_detections — Pas de mesure d’âge, seuil max_slow_age_s, rejet sélectif ou compteur slow_result_stale_total.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Résultats Slow âgés rejetés sans tuer les masques, avec compte bench » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U49 — P05.3.15 — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; threads/send_thread.py:SendThread.\_worker — Timeout laisse le dernier buffer en place, mais aucune règle de plein écran à la reprise, d’âge Slow, d’a1_enforce ni de rejet des résultats en retard.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Gel/reprise sans publication tardive et flou plein écran jusqu’à résultat Slow frais » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U50 — P5-9 (fusion de la série P5-1…P5-9; ID unique) — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:MaskState/Mask.transition; tracker/registry.py:MaskRegistry.tick_and_expire — Distinguer l’absence TENTATIVE/fast_suspect, transition générique Slow/Fast, confirmation/réactivation et TTL; les états et motifs REMOVED de la table normative ne sont pas codés.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Règles complètes de transitions et de confidentialité » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U51 — Contrats Slow vide et échéance combinée — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; tracker/registry.py:MaskRegistry.tick_and_expire — Liste vide ignorée; pas de génération globale, de rejet Fast obsolète ni de calcul expire_at à partir des timestamps Slow/Fast.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Résultat Slow vide frais, génération et échéance combinée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U52 — P05.7.6a — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; bench/bench.py:snapshot_events/last_events— Dumper lit last_events séparément, puis push_events draine le snapshot JSONL; ce ne sont pas les mêmes copies atomiquement drainées et l’ordre d’appel peut séparer ou écraser.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fan-out atomique vers même lot events, JSONL et dumper » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U53 — P05.7.8a — lot L4 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/lifecycle.py:LifecycleEvent/**main**; tracker/registry.py:tick_and_expire/\_evict_one— EXPIRED/EVICTED présents, pas de REMOVED ni des quatre motifs unifiés; assertion attend 6 alors que la source possède 7 événements.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « REMOVED avec motifs exacts, assertions et contrôles de consommateurs » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U54 — SRC-A10 — lot L5 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; threads/fast_track_thread.py:get_results/\_worker; tracker/tracker.py:apply_fast_detections — Main bloque Fast lorsque Slow_updated (if fast_enabled and not slow_updated); un Slow vide n’est pas appliqué (slow_updated and new_plates). Pas de génération dans résultats ni garde de génération.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Ordre Slow→Fast à chaque tour, slow_generation globale et rejet générations anciennes » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U55 — SRC-A7 — lot L5 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/\_worker; tracker/registry.py:force_lost; main.py:main — Fast reçoit registry et appelle directement force_lost; aucun payload fast_lost_report transmis au main ni gardes/reasons SRC-A7.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « fast_lost_report transmis/appliqué par main, gardes de grâce/âge/génération » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U56 — P07 — lot L5 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/fast_track_thread.py:FastTrackThread.**init**/give_frame_and_views/reset_from_snapshot/\_worker; core/mask.py:FastMaskView/to_fast_view; main.py — Le worker reçoit le registry, mute par force_lost, et partage des views mutables (template/signature/fast_kin); payload est tuple, sans FastTrackResult/statut/génération. get() retourne aussi le Mask mutable.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Fast à écrivain unique, vues détachées et résultats typés, plus de registry worker » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U57 — P05.3.3–3.4 — lot L5 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** main.py:main; threads/fast_track_thread.py:\_worker; tracker/registry.py:force_lost — Aucune hiérarchie de génération Slow; Fast émet CONFIRMED et peut forcer directement LOST dans registry au lieu de renvoyer un rapport non confirmant au main.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Priorité Slow et signal Fast de perte/suspicion sans confirmation » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U58 — SRC-A7/P07a — lot L5 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/registry.py:MaskRegistry.get/masks; threads/fast_track_thread.py:FastTrackThread.**init** — get renvoie le Mask mutable du dictionnaire; masks liste les mêmes objets. Le constructeur Fast reçoit registry.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « get()/masks renvoient snapshots détachés/figés et Fast ne possède pas registry » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U59 — P3/P4 — lot L7 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:Mask; tracker/motion.py:apply_detection/compute_predicted_rect/predict_position; tracker/associator.py:associate — Un mask.rect mutable/EMA sert simultanément vérité et affichage; pas de display_rect, generation, réinitialisation Fast après Slow ni ordre de projection/croissance/plafond/clamp prescrit. smooth_alpha reste actif et dt_cap YAML est 0,35.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Ancre Slow/Fast par génération, display_rect dérivé, projection et géométrie ordonnée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U60 — P3/P4 calibration — lot L7 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** core/mask.py:MaskState; config/config.yaml:detect.fast — Aucune fast_tentative_min_matches ni nouvelle géométrie P3/P4 n’est implémentée; le recalibrage dépendant ne peut donc pas être réalisé.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Recalibrer fast_tentative_min_matches après géométrie » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U61 — P05.7.2 — lot L7 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** capture/selector.py:SourceSelector.\_probe; threads/capture_thread.py:\_publish; bench/frame_dumper.py:FrameDumperWriter.\_select — La sonde compte uniquement OK, dort 5 ms sur NO_NEW_FRAME, sort sur CLOSED; frame immuable. Mais le dumper copie systématiquement la frame (frame.copy()), sans partage par référence; validation et tests immuabilité du dumper absents.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Sonde ne compte que OK, attente 5 ms, frame dumper immuable sans copie » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U62 — P05.7.3 — lot L7 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/capture_thread.py:CaptureThread.**init**/\_publish; config/config.yaml; bench/frame_dumper.py:**init** — Pas de FrameDumperConfig; ring à capacité fixe ring_size=240, sans timestamps ni éviction temporelle; pas de validations queue_maxsize >= ring_max_frames.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « FrameDumperConfig, ring temporel durée 3s, limites et validations » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U63 — P05.7.4 — lot L7 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/frame_dumper.py:on_events/\_select; threads/capture_thread.py:get_ring_frame — Le dumper cherche le frame_id masque, pas event_frame_id; miss local seulement, pas de compteur contractuel; demandes tail futures immédiatement traitées comme misses et \_seen est non borné.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Association event_frame_id, ring misses, tail futur et \_seen borné » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U64 — P05.7.7 — lot L7 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** bench/jsonl*writer.py:BenchJsonlWriter.stop/\_enqueue/\_writer_loop; bench/frame_dumper.py:stop — La queue writer est bornée et les drops sont comptés par mode (bench_writer*{mode}\_dropped), sans le nom canonique writer_events_dropped_total. Le dumper stop ignore silencieusement l’échec sentinelle et attend jusqu’à 5 s au lieu de gérer un drain borné configurable de 2 s.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Saturation JSONL comptabilisée par mode et arrêt dumper à drain borné » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U65 — P05.3.7–3.8 — lot L7 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** tracker/motion.py:compute_predicted_rect/predict_position; core/mask.py:MaskState — La prédiction fait varier la taille via vw/vh et abs(dt), pas de taille Slow immuable, croissance suspecte bornée, fast_max_drift_s comme décision, ni tentative/suspicion.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Taille Slow ancre, croissance suspecte plafonnée et sortie suspicion Slow-seulement » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U66 — P02.2 — lot L8 — statut Non vérifiable

(avancement source : bloqué; décision source : décidé).

- **Références de code / preuve source :** detection/mask.py; détection du rapport de test fourni — Les chemins de consommation sont visibles, mais aucune exécution runtime ni jeu d’images n’est fourni; les tests ne sont pas exécutés dans cet audit.
- **Validation source / action de vérification :** Fournir la preuve absente puis rejouer « Validation runtime des seuils et pipeline sur images » (scénario matériel, images, test ou référence selon le cas); l’audit ne permet pas de conclure.

#### U67 — P03.4 — lot L8 — statut Non vérifiable

(avancement source : bloqué; décision source : décidé).

- **Références de code / preuve source :** capture/selector.py:SourceSelector.resolve; capture/config.py:CaptureConfig.**post_init** — Le code satisfait visiblement le contrat, mais les imports stubbés/compilations rapportés n’ont pas été rejoués.
- **Validation source / action de vérification :** Fournir la preuve absente puis rejouer « Essais d’intégration/imports P03 » (scénario matériel, images, test ou référence selon le cas); l’audit ne permet pas de conclure.

#### U68 — P05.4 — lot L8 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** bench/bench.py:BenchRegistry; tracker/motion.py; main.py — Seuls des compteurs/probes historiques sont présents; la grande majorité de la liste canonique (lost_report, stale generation, negative_dt, events_dropped, ring_miss, motion_size, etc.) est absente.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Compteurs canoniques P05/P07/P08 et compteurs de taille/staleness » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U69 — P06 — lot L8 — statut Partiel

(avancement source : en cours; décision source : décidé).

- **Références de code / preuve source :** threads/send_thread.py:SendThread.**init**/borrow/publish/\_worker/stop; main.py:main — Pool triple explicite et worker garde \_send_buf jusqu’au retour de vcam.send(), ce qui répond à l’essentiel de la propriété exclusive. Restent à démontrer rétention PyVirtualCam/OBS, buffer stable sous send lent, gestion sortie/flush/drop et politique gel.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Propriété buffers sortie, buffer stable pendant envoi et arrêt/drop » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U70 — P08 — lot L8 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker; bench/bench.py:BenchRegistry; test_sources.py ne teste que capture — Le polling actif 1 ms est présent; aucun protocole de profilage/recette ou résultats/mesures du cycle tracking ne sont livrés. Le plan déclare ce lot à faire.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Profilage après P05–P07 et recette de non-régression » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U71 — P09 — lot L8 — statut Non conforme

(avancement source : à faire; décision source : décidé).

- **Références de code / preuve source :** detection/detect.py:\_build_params; config/config.py:Config.get/version; tracker/tracker.py:maybe_reload; threads/fast_track_thread.py:maybe_reload — \_build_params réalise de nombreuses lectures cfg.get séparées; les objets tracker/Fast sont reconstruits indépendamment et sans snapshot/version atomique de tout le cycle. Un reload concurrent peut produire un cycle hybride.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Snapshot de configuration cohérent par cycle et reconstruction coordonnée » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

#### U72 — P08.1 — lot L8 — statut Partiel

(avancement source : en cours; décision source : ouvert).

- **Références de code / preuve source :** threads/detect_thread.py:DetectThread.\_worker — Polling sleep(0.001) confirmé et reconnu au plan comme sujet P08; aucune mesure CPU/ordonnancement présente pour décider s’il faut remplacer par notification.
- **Validation source / action de vérification :** Exécuter une vérification ciblée de « Mesurer le polling actif Slow et choisir notification après profilage » et conserver commande, résultat et données de test; aucune exécution n’est attestée par l’audit.

## Invariants d’implémentation et points ouverts transverses

- Capture : `GrabStatus` = `OK`, `NO_NEW_FRAME`, `ERROR`, `CLOSED`; `GrabResult` ne garantit image/timestamp que pour OK; timestamp monotone pris juste après acquisition. Compter seulement OK; NO_NEW_FRAME attend 5 ms sans incrémenter erreurs; CLOSED arrête; ERROR fait streak max 30 consécutives (à calibrer), remise à zéro sur OK. WGC associe image/timestamp/séquence sous même verrou; DXCam à mesurer; distinguer EOF d’une caméra live; whitelist `("dxcam", "cv2", "mss", "wgc")`.
- Frames : frame_id strictement croissant à publication OK seulement; timeout ne ticke pas; slot atomique `(frame_id, frame_ts, frame)`, frame immuable.
- Lifecycle : six événements `CREATED`, `DETECTED`, `CONFIRMED`, `LOST`, `REVIVE`, `REMOVED`; `REMOVED` n’est pas un état. Motifs : TTL non confirmé, garde-fou slow-gap, purge LOST expiré, éviction capacité/priorité; mapping des libellés ouvert en L4.2 (2.3). FIFO `max_events=1024` à calibrer; drop compte `events_dropped_total`; drain unique, lot identique JSONL/Dumper; vide = None, aucun fichier vide.
- Géométrie : ancre Slow persistée; Fast admissible seulement à génération courante; zone morte référée à l’ancre Slow; display_rect projection seule. Ordre projection/croissance/cap/floor/clamp; croissance suspecte `suspect_growth_k × max(|v|, |v_f|) × dt`, vitesse Fast figée en entrée suspicion, centre basé Slow; taille au moins ancre; arrondi extérieur final; clamp à la fin. `motion_size_capped_total`, `motion_size_floor_total`.
- Ring/Dumper : ring temporel et mémoire dure; événement exige frame exacte; queue bornée, arrêt dans délai; politique copies / taille ring restent les points 3.D/3.E à décider L7.2. Point 3.C : plafond matchTemplate L7.1. Point 3.A : Event Slow non décidé L3.1. Point 2.3 : motifs REMOVED L4.2. L’écart L1.2 entre contrat et sources fournis: `tracker/models:TrackerConfig.__post_init__` utilise une comparaison C1 qui refuse seulement `<`; `max_slow_age_s` est dans YAML mais absent de TrackerConfig; `capture/config:CaptureConfig` garde default_factory et `source_priority` est List; `capture/selector:SourceSelector.resolve` accepte None; `capture/tools/test_sources:_run` appelle `CaptureConfig()`; `tracker/motion:compute_predicted_rect` applique damping sur `abs(dt)` sans plafond.
- Autres écarts L1.2 : reload actif dans `threads/fast_track_thread:FastTrackThread._worker` (`maybe_reload`); FastTrackConfig hors snapshot. Au vu du grep fourni, `core/timebase` existe déjà et est utilisé. Les constats sont datés du 2026-12-04 et portent uniquement sur les fichiers lus; le code de `bench` et `core/mask.py` n’a pas été fourni.

## Index des identifiants source → lot

- `I1` → L2
- `P01.1` → L1
- `P01.2` → L1
- `P02.1` → L1
- `P02.2` → L8
- `P03.1` → L1
- `P03.2` → L1
- `P03.3` → L1
- `P03.4` → L8
- `P04.1` → L1
- `P04.2` → L1
- `P04.3` → L1
- `P05.2` → L1
- `P05.3.1` → L1
- `P05.3.10` → L3
- `P05.3.11` → L4
- `P05.3.12` → L3
- `P05.3.13` → à confirmer
- `P05.3.14` → L4
- `P05.3.15` → L4
- `P05.3.2` → à confirmer
- `P05.3.3` → L5
- `P05.3.4` → à confirmer
- `P05.3.6` → L4
- `P05.3.7` → L7
- `P05.3.8` → à confirmer
- `P05.3.9` → L4
- `P05.4` → L8
- `P05.7.1` → L1
- `P05.7.1a` → L1
- `P05.7.2` → L7
- `P05.7.3` → L7
- `P05.7.4` → L7
- `P05.7.5` → L2
- `P05.7.6` → L4
- `P05.7.6a` → L4
- `P05.7.7` → L7
- `P05.7.8` → L4
- `P05.7.8a` → L4
- `P06` → L8
- `P07` → L5
- `P07a` → L5
- `P08` → L8
- `P08.1` → L8
- `P09` → L8
- `P3` → L7
- `P4` → L7
- `P5-9` → L4
- `PH0.1` → L1
- `PH0.2` → L1
- `PH0.3` → L1
- `SRC-A1` → L4
- `SRC-A10` → L5
- `SRC-A2` → L3
- `SRC-A3` → L1
- `SRC-A4` → L4
- `SRC-A5.1` → L1
- `SRC-A5.2` → L1
- `SRC-A5.3` → L1
- `SRC-A6.1` → L4
- `SRC-A6.2` → L4
- `SRC-A7` → L5
- `SRC-A8` → L1
- `SRC-A8.1` → L1
- `SRC-A9.1` → L2
- `SRC-A9.1a` → L2
- `SRC-A9.2` → L2
- `SRC-A9.3` → L2
- `W1` → L1
- `W2` → L1
- `W2-c` → L1
- `W2-d` → L1

**Compte réel des identifiants source indexés : 72.** Unités d’origine : 72. Les unités répétées ou composites restent dans le corps et sont rapprochées dans la table de correspondance; P5-9 et la série P5-1…P5-9 sont fusionnés en un seul ID.

## Historique (non normative, supprimable)

Aucune information distincte n’est ajoutée dans cette rubrique; les statuts et décisions conservés figurent déjà dans le corps du plan.
