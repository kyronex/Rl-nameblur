# capture/dxcam_source.py
"""
Implémentation CaptureSource pour DXCam (capture DirectX, Windows).

Spécificités DXCam :
    - Sortie native RGB si output_color="RGB" (pas de conversion ici).
    - get_latest_frame() peut retourner None : statut NO_NEW_FRAME. Le comportement réel (bloquant ou dernière frame répétée) n'est pas vérifié ; à mesurer avec le compteur de main_freeze.py avant de choisir une détection par identité.
    - Capture FSE (Fullscreen Exclusive) instable : c'est précisément pourquoi le SourceSelector existe (Phase 4).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple
from time import perf_counter

import dxcam

from capture.base import CaptureSource, GrabResult, GrabStatus, GrabResult, GrabStatus
from capture.config import CaptureConfig

log = logging.getLogger("capture.dxcam_source")


class DXCamSource(CaptureSource):
    """
    Source DXCam — capture DirectX bas niveau sous Windows.

    Idempotence :
        - start() : no-op si déjà démarrée.
        - stop()  : no-op si déjà arrêtée ou jamais démarrée.

    Le log dxcam.device_info() n'est émis qu'une seule fois sur toute la durée de vie du process (flag de classe), pour éviter le doublonprobe + run réel imposé par l'option β du SourceSelector.
    """

    _device_info_logged: bool = False  # flag de classe, partagé

    def __init__(self, config: CaptureConfig) -> None:
        self._config: CaptureConfig = config
        self._camera = None
        self._started: bool = False
        self._resolution: Optional[Tuple[int, int]] = None

    @property
    def name(self) -> str:
        return "dxcam"

    @property
    def resolution(self) -> Optional[Tuple[int, int]]:
        return self._resolution

    def start(self, target_fps: int) -> None:
        if self._started:
            return  # idempotence

        if not DXCamSource._device_info_logged:
            try:
                devices = dxcam.device_info()
                log.info(f"[DXCam] Devices disponibles : {devices}")
            except Exception as e:
                log.warning(f"[DXCam] device_info() a échoué : {e}")
            DXCamSource._device_info_logged = True

        self._resolution = None
        self._camera = dxcam.create(output_color="RGB")
        if self._camera is None:
            raise RuntimeError("dxcam.create() a retourné None")

        self._camera.start(target_fps=target_fps)
        self._started = True
        log.info(f"[DXCam] Démarré @ {target_fps} fps cible")

    def grab(self) -> GrabResult:
        if not self._started or self._camera is None:
            return GrabResult(GrabStatus.CLOSED, None, None)
        try:
            frame = self._camera.get_latest_frame()
            frame_ts = perf_counter()
            if frame is None:
                return GrabResult(GrabStatus.NO_NEW_FRAME, None, None)
            self._resolution = (frame.shape[1], frame.shape[0])
            # DXCam délivre déjà du RGB (output_color="RGB"), pas de conversion.
            return GrabResult(GrabStatus.OK, frame, frame_ts)
        except Exception as e:
            log.warning("[DXCam] get_latest_frame() a échoué : %s", e)
            return GrabResult(GrabStatus.ERROR, None, None)

    def stop(self) -> None:
        if not self._started:
            return  # idempotence

        try:
            if self._camera is not None:
                self._camera.stop()
        except Exception as e:
            log.warning(f"[DXCam] stop() a levé : {e}")
        finally:
            self._camera = None
            self._started = False
            log.info("[DXCam] Arrêté")
