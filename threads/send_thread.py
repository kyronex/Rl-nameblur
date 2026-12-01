# threads/send_thread.py
import logging
import threading
import numpy as np
from bench import bench

log = logging.getLogger("threads.send_thread")

class SendThread:
    """Envoie les frames à la vcam dans un thread séparé — triple buffer zéro copie.

    borrow() retourne toujours le slot write que main peut modifier sans toucher
    au slot utilisé par _vcam.send(). publish() échange write et ready sous
    verrou; si un ready précédent n'a pas été pris par le worker, il est remplacé.
    Le worker échange ready et send sous verrou, puis envoie hors verrou. Après
    gap_timeout_s sans nouvelle publication, il renvoie le dernier slot sendé,
    s'il en existe un.
    """

    def __init__(self, vcam, width, height, gap_timeout_s=0.25):
        self._vcam = vcam
        self._gap_timeout_s = gap_timeout_s
        self._running = False
        self._thread = None

        # ── Triple buffer (swap, pas copie) ──
        shape = (height, width, 3)
        self._buf_a = np.zeros(shape, dtype=np.uint8)
        self._buf_b = np.zeros(shape, dtype=np.uint8)
        self._buf_c = np.zeros(shape, dtype=np.uint8)
        self._write_buf = self._buf_a   # main écrit ici
        self._ready_buf = self._buf_b   # frame publiée, en attente du worker
        self._send_buf  = self._buf_c   # worker envoie ici
        self._ready_new = False
        self._has_sent = False
        self._condition = threading.Condition()

    # ──────────── Contrôle ────────────

    def start(self):
        with self._condition:
            self._running = True
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()
        log.info("[SendThread] Démarré")

    def stop(self):
        with self._condition:
            self._running = False
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout=2.0)
        log.info("[SendThread] Arrêté")

    # ──────────── Interface ────────────

    def borrow(self):
        # Retourne le buffer d'écriture pour que main écrive directement dedans.
        with self._condition:
            return self._write_buf

    def publish(self):
        """Publie write en échangeant write et ready, puis réveille le worker."""
        with self._condition:
            self._write_buf, self._ready_buf = self._ready_buf, self._write_buf
            if self._ready_new:
                bench.count("send_overwritten")
            self._ready_new = True
            self._condition.notify()

    # ──────────── Worker ────────────

    def _worker(self):
        while True:
            with self._condition:
                while not self._ready_new and self._running:
                    notified = self._condition.wait(timeout=self._gap_timeout_s)
                    if not notified:
                        break

                if not self._running:
                    return

                if self._ready_new:
                    self._ready_buf, self._send_buf = self._send_buf, self._ready_buf
                    self._ready_new = False
                    frame_to_send = self._send_buf
                elif self._has_sent:
                    frame_to_send = self._send_buf
                else:
                    continue

            # Le slot send reste réservé au worker pendant l'appel externe.
            self._vcam.send(frame_to_send)
            with self._condition:
                self._has_sent = True
