import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import json
import os
import math
from collections import deque

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
CALIB_PATH = os.path.join(BASE_DIR, "calibration.json")

SCREEN_W, SCREEN_H = pyautogui.size()

CAMERA_ID = 0
CAMERA_W = 1280
CAMERA_H = 720
CAMERA_FPS = 30

PREVIEW_W = 800
PREVIEW_H = 600

# ---- Tracking ----
# Mediana corta sobre las caracteristicas (menos retardo que 5 frames)
FEATURE_HISTORY = 3

# One Euro Filter (sustituye al EMA + zona muerta):
#  - MIN_CUTOFF: menor = cursor mas estable cuando miras fijo (mas retardo)
#  - BETA:       mayor = el cursor sigue mas rapido en movimientos grandes
ONE_EURO_MIN_CUTOFF = 0.5
ONE_EURO_BETA = 0.003
ONE_EURO_D_CUTOFF = 1.0

GAIN_X = 1.0
GAIN_Y = 1.0

# ---- Calibration ----
CALIB_COLS = 5
CALIB_ROWS = 4            # 20 puntos (antes 15)
CALIB_MARGIN = 0.04
CALIB_SETTLE = 0.7        # tiempo para que el ojo llegue al punto
CALIB_COLLECT = 1.2       # tiempo recogiendo muestras
CALIB_MIN_SAMPLES = 10
CALIB_RETRIES = 2         # reintentos por punto si salen pocas muestras

# Candidatos de regularizacion: se elige el mejor por validacion cruzada
RIDGE_SCALES = [0.3, 1.0, 3.0, 10.0]

# ---- Blink ----
MIN_BLINK_TIME = 0.08
MAX_NORMAL_BLINK = 0.45
LONG_BLINK_TIME = 0.70
PAUSE_BLINK_TIME = 2.0

DOUBLE_BLINK_WINDOW = 0.60
BLINK_COOLDOWN = 0.65

# "Apertura" del ojo entre 0 (cerrado) y 1 (abierto).
# Por defecto sale de los blendshapes eyeBlinkLeft/Right de MediaPipe, que son
# mas robustos que el EAR (no se confunden al mirar abajo ni con la forma del
# ojo de cada persona). Pon False para volver al EAR.
USE_BLINK_BLENDSHAPE = True
OPENNESS_CLOSED = 0.45    # por debajo = ojo cerrado
OPENNESS_OPEN = 0.65      # por encima = ojo abierto (histeresis)

# Conversion EAR -> apertura (solo si USE_BLINK_BLENDSHAPE = False)
EAR_MIN = 0.04
EAR_RANGE = 0.24

# Dwell click
# Desactivado por defecto: al mirar un video con la mirada quieta
# haria clic (y pausaria el video). Se activa con la tecla D.
DWELL_ENABLED = False
DWELL_TIME = 1.2
DWELL_RADIUS = 40

# Facial gestures
JAW_THRESHOLD = 0.55
BROW_THRESHOLD = 0.55
GESTURE_HOLD = 0.35

# Head tilt volume control
VOLUME_START_ANGLE = 12.0
VOLUME_NEUTRAL_ANGLE = 8.0
VOLUME_MAX_ANGLE = 35.0

# Interval between volume key presses:
# Small tilt = slow volume change
# Large tilt = fast volume change
VOLUME_SLOW_INTERVAL = 0.45
VOLUME_FAST_INTERVAL = 0.08

# ---- Congelar el cursor (parpadeo / gestos / inclinacion) ----
# El ojo "empieza a cerrarse" cuando su apertura cae este % en ONSET_WINDOW s
ONSET_WINDOW = 0.25
ONSET_RATIO = 0.85
# Solo para el modo EAR: al mirar abajo los parpados bajan sin que sea un
# parpadeo (0 = desactivado). Con blendshapes no hace falta.
EAR_LOOKDOWN_COMP = 0.5

# Segundos que el cursor sigue quieto tras cada causa
HOLD_AFTER_BLINK = 0.30
HOLD_AFTER_GESTURE = 0.40
HOLD_AFTER_TILT = 0.25

# Al empezar a congelar, el cursor vuelve a donde estaba hace X segundos
REWIND_TIME = 0.25

# Umbrales "tempranos" de gesto, solo para congelar (mas bajos que los de accion)
JAW_FREEZE = 0.25
BROW_FREEZE = 0.30

# ---- Mapeo mirada -> pantalla ----
# Caracteristicas (8):
#   0 gaze_x   1 gaze_y      -> posicion del iris dentro del ojo
#   2 bs_x     3 bs_y        -> direccion de la mirada segun los blendshapes
#   4 nariz_x  5 nariz_y     -> posicion de la cara en la imagen
#   6 cabeza_x 7 cabeza_y    -> hacia donde apunta la cara
N_FEATURES = 8
MIN_SCALE = np.full(N_FEATURES, 0.01)
GAZE_RIDGE = 0.01   # casi sin penalizar: no encoger los bordes
HEAD_RIDGE = 0.05   # penalizar mas las de cabeza: meten ruido
QUAD_RIDGE = 0.02

CALIB_VERSION = 8

ACTIONS_ENABLED = True

GESTURE_KEYS = {
    "MOUTH OPEN": "space",
    "BROW RAISE": "esc"
}

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

options = Vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=Vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    # Direccion de la cabeza (mas estable que el recuadro de la cara)
    output_facial_transformation_matrixes=True
)

landmarker = Vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# LANDMARK UTILITIES
# ============================================================

def get_point(lm, index, width, height):

    p = lm[index]

    return np.array(
        [p.x * width, p.y * height],
        dtype=np.float32
    )


def iris_center(lm, indices, width, height):

    points = np.array([
        get_point(lm, i, width, height)
        for i in indices
    ])

    return np.mean(points, axis=0)


def eye_features(
    lm,
    width,
    height,
    corner_a,
    corner_b,
    iris_indices
):

    a = get_point(lm, corner_a, width, height)
    b = get_point(lm, corner_b, width, height)

    iris = iris_center(lm, iris_indices, width, height)

    axis = b - a
    length = np.linalg.norm(axis)

    if length < 1:
        return 0.5, 0.0

    unit = axis / length

    perpendicular = np.array([-unit[1], unit[0]])

    relative = iris - a

    horizontal = np.dot(relative, unit) / length
    vertical = np.dot(relative, perpendicular) / length

    return float(horizontal), float(vertical)


def eye_aspect_ratio(lm, width, height, indices):

    p = [get_point(lm, i, width, height) for i in indices]

    vertical_1 = np.linalg.norm(p[1] - p[5])
    vertical_2 = np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])

    if horizontal < 1:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def get_blendshapes(result):

    values = {}

    if not result.face_blendshapes:
        return values

    for category in result.face_blendshapes[0]:
        values[category.category_name] = category.score

    return values


# ============================================================
# FACE TRACKER
# ============================================================

class FaceTracker:

    def __init__(self):
        self.last_timestamp = 0

    def process(self, frame):

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(time.monotonic() * 1000)

        if timestamp <= self.last_timestamp:
            timestamp = self.last_timestamp + 1

        self.last_timestamp = timestamp

        result = landmarker.detect_for_video(image, timestamp)

        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]

        blendshapes = get_blendshapes(result)

        def bs(name):
            return blendshapes.get(name, 0.0)

        # Right eye
        right_x, right_y = eye_features(
            lm, width, height, 33, 133, range(468, 473)
        )

        # Left eye
        left_x, left_y = eye_features(
            lm, width, height, 362, 263, range(473, 478)
        )

        gaze_x = (right_x + left_x) / 2
        gaze_y = (right_y + left_y) / 2

        # Direccion de la mirada segun los blendshapes (con signo, continua).
        # El signo da igual: la regresion lo aprende en la calibracion.
        bs_x = (
            (bs("eyeLookInLeft") + bs("eyeLookOutRight"))
            - (bs("eyeLookOutLeft") + bs("eyeLookInRight"))
        ) / 2

        bs_y = (
            (bs("eyeLookUpLeft") + bs("eyeLookUpRight"))
            - (bs("eyeLookDownLeft") + bs("eyeLookDownRight"))
        ) / 2

        lookdown = (
            bs("eyeLookDownLeft") + bs("eyeLookDownRight")
        ) / 2

        # Eye opening
        ear_right = eye_aspect_ratio(
            lm, width, height, [33, 160, 158, 133, 153, 144]
        )

        ear_left = eye_aspect_ratio(
            lm, width, height, [362, 385, 387, 263, 373, 380]
        )

        ear = (ear_right + ear_left) / 2

        if USE_BLINK_BLENDSHAPE and blendshapes:

            blink = (
                bs("eyeBlinkLeft") + bs("eyeBlinkRight")
            ) / 2

            openness = 1.0 - blink

        else:

            openness = float(
                np.clip((ear - EAR_MIN) / EAR_RANGE, 0.0, 1.0)
            )

        # Posicion de la nariz en la imagen. Ya NO se usa el recuadro de la
        # cara: abrir la boca o levantar las cejas lo cambia y movia el cursor.
        nose = lm[1]

        # Direccion hacia la que apunta la cara (matriz de transformacion)
        head_x = 0.0
        head_y = 0.0

        matrices = getattr(
            result, "facial_transformation_matrixes", None
        )

        if matrices is not None and len(matrices) > 0:

            try:
                z_axis = np.asarray(matrices[0])[:3, 2]
                z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-9)

                head_x = float(z_axis[0])
                head_y = float(z_axis[1])

            except Exception:
                pass

        # Head roll / tilt (solo para el volumen; NO entra en el mapeo)
        p1 = get_point(lm, 33, width, height)
        p2 = get_point(lm, 263, width, height)

        roll = math.degrees(
            math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        )

        features = np.array([
            gaze_x,
            gaze_y,
            bs_x,
            bs_y,
            nose.x,
            nose.y,
            head_x,
            head_y
        ], dtype=np.float32)

        right_iris = iris_center(lm, range(468, 473), width, height)
        left_iris = iris_center(lm, range(473, 478), width, height)

        return {
            "features": features,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "ear": ear,
            "ear_right": ear_right,
            "ear_left": ear_left,
            "openness": openness,
            "roll": roll,
            "lookdown": lookdown,
            "blendshapes": blendshapes,
            "right_iris": right_iris,
            "left_iris": left_iris
        }


# ============================================================
# FEATURE SMOOTHER
# ============================================================

class FeatureSmoother:

    def __init__(self, size=3):
        self.history = deque(maxlen=size)

    def update(self, features):

        self.history.append(
            np.array(features, dtype=np.float32)
        )

        return np.median(np.array(self.history), axis=0)

    def ready(self):
        # Tras un parpadeo / gesto el cursor espera a tener el buffer limpio
        return len(self.history) >= self.history.maxlen

    def get_last(self):

        if not self.history:
            return None

        return np.median(np.array(self.history), axis=0)

    def reset(self):
        self.history.clear()


# ============================================================
# GAZE MAPPER
# ============================================================

class GazeMapper:
    """Regresion ridge (lineal + terminos cuadraticos de la mirada).

    Mejoras respecto a la version anterior:
    - Se ajusta con TODAS las muestras limpias de cada punto (no solo la mediana).
    - La regularizacion se elige por validacion cruzada "dejando un punto fuera".
    - Corrección de deriva (bias) con una sola mirada al centro (tecla R).
    """

    def __init__(self):

        self.W = None
        self.mu = None
        self.sd = None
        self.zlo = None
        self.zhi = None

        self.bias = np.zeros(2)
        self.ridge_scale = 1.0
        self.report = ""

    def design(self, X):

        # Se recorta al rango visto en la calibracion: fuera de el los terminos
        # cuadraticos extrapolan y el cursor "se vuelve loco".
        Z = np.clip((X - self.mu) / self.sd, self.zlo, self.zhi)

        z0 = Z[:, 0]
        z1 = Z[:, 1]

        return np.column_stack([
            np.ones(len(Z)),
            Z,
            z0 * z1,
            z0 ** 2,
            z1 ** 2
        ])

    def _penalty(self, rows, scale):

        # Penalizacion por termino: casi nada en la mirada, mas en cabeza
        # y en los cuadraticos. La constante nunca se penaliza.
        base = np.array(
            [0.0]
            + [GAZE_RIDGE] * 4
            + [HEAD_RIDGE] * 4
            + [QUAD_RIDGE] * 3
        )

        return base * rows * scale

    def _solve(self, A, Y, scale):

        return np.linalg.solve(
            A.T @ A + np.diag(self._penalty(len(A), scale)),
            A.T @ Y
        )

    def _loo_errors(self, A, Y, groups, scale):
        """Error en pixeles al predecir cada punto sin haberlo usado."""

        errors = []

        for g in np.unique(groups):

            test = groups == g
            train = ~test

            W = self._solve(A[train], Y[train], scale)

            prediction = np.median(A[test] @ W, axis=0)

            errors.append(
                np.linalg.norm(prediction - Y[test][0])
            )

        return np.array(errors)

    def fit(self, features, targets, groups=None):

        X = np.array(features, dtype=np.float64)
        Y = np.array(targets, dtype=np.float64)

        self.mu = X.mean(axis=0)

        # Suelo en la escala: si durante la calibracion la cabeza casi no se
        # mueve, su desviacion es ruido y NO debe amplificarse.
        self.sd = np.maximum(X.std(axis=0), MIN_SCALE)

        Z = (X - self.mu) / self.sd

        zmin = Z.min(axis=0)
        zmax = Z.max(axis=0)
        span = zmax - zmin

        self.zlo = np.minimum(zmin - 0.10 * span, -1.5)
        self.zhi = np.maximum(zmax + 0.10 * span, 1.5)

        A = self.design(X)

        self.ridge_scale = 1.0
        lines = []

        if groups is not None:

            groups = np.asarray(groups)

            if len(np.unique(groups)) >= 8:

                best = None

                for scale in RIDGE_SCALES:

                    errors = self._loo_errors(A, Y, groups, scale)
                    score = float(np.mean(errors))

                    if best is None or score < best[0]:
                        best = (score, scale, errors)

                self.ridge_scale = best[1]

                lines.append(
                    f"Validacion cruzada (punto no visto): "
                    f"error medio {best[0]:.0f}px, "
                    f"maximo {float(best[2].max()):.0f}px "
                    f"(regularizacion x{self.ridge_scale})"
                )

        self.W = self._solve(A, Y, self.ridge_scale)
        self.bias = np.zeros(2)

        train_error = np.linalg.norm(A @ self.W - Y, axis=1)

        lines.append(
            f"Error sobre los puntos de calibracion: "
            f"mediana {float(np.median(train_error)):.0f}px"
        )

        self.report = "\n".join(lines)

    def _raw(self, features):

        A = self.design(
            np.asarray(features, dtype=np.float64)[None, :]
        )

        return (A @ self.W)[0]

    def predict(self, features):

        if self.W is None:
            return None

        return self._raw(features) + self.bias

    def recenter(self, features, target):
        """Correccion de deriva: fija el desplazamiento para que mirar al
        punto 'target' devuelva exactamente ese punto."""

        if self.W is None:
            return

        self.bias = np.asarray(target, dtype=np.float64) - self._raw(features)

    def save(self):

        if self.W is None:
            return

        data = {
            "version": CALIB_VERSION,
            "screen": [SCREEN_W, SCREEN_H],
            "W": self.W.tolist(),
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "zlo": self.zlo.tolist(),
            "zhi": self.zhi.tolist(),
            "bias": self.bias.tolist(),
            "ridge_scale": self.ridge_scale
        }

        with open(CALIB_PATH, "w") as f:
            json.dump(data, f)

    def load(self):

        if not os.path.exists(CALIB_PATH):
            return False

        try:

            with open(CALIB_PATH, "r") as f:
                data = json.load(f)

            if data.get("version") != CALIB_VERSION:
                return False

            if data.get("screen") != [SCREEN_W, SCREEN_H]:
                return False

            if len(data["mu"]) != N_FEATURES:
                return False

            self.W = np.array(data["W"])
            self.mu = np.array(data["mu"])
            self.sd = np.array(data["sd"])
            self.zlo = np.array(data["zlo"])
            self.zhi = np.array(data["zhi"])
            self.bias = np.array(data.get("bias", [0.0, 0.0]))
            self.ridge_scale = float(data.get("ridge_scale", 1.0))

            return True

        except Exception:
            return False


# ============================================================
# CALIBRATION
# ============================================================

def calibration_points():

    margin_x = int(SCREEN_W * CALIB_MARGIN)
    margin_y = int(SCREEN_H * CALIB_MARGIN)

    xs = np.linspace(margin_x, SCREEN_W - margin_x, CALIB_COLS)
    ys = np.linspace(margin_y, SCREEN_H - margin_y, CALIB_ROWS)

    points = []

    for row, y in enumerate(ys):

        row_points = list(xs)

        if row % 2:
            row_points.reverse()

        for x in row_points:
            points.append((int(x), int(y)))

    return points


def restore_camera_window(window):

    cv2.setWindowProperty(
        window,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_NORMAL
    )

    cv2.waitKey(150)

    cv2.resizeWindow(window, PREVIEW_W, PREVIEW_H)

    cv2.moveWindow(window, 100, 80)

    cv2.waitKey(100)


def trim_outliers(samples):
    """Descarta muestras raras (parpadeos, saltos del tracker) con MAD."""

    S = np.asarray(samples, dtype=np.float64)

    median = np.median(S, axis=0)
    mad = np.median(np.abs(S - median), axis=0)

    scale = np.maximum(1.4826 * mad, MIN_SCALE * 0.5)

    deviation = np.max(np.abs(S - median) / scale, axis=1)

    kept = S[deviation < 4.0]

    if len(kept) >= CALIB_MIN_SAMPLES:
        return kept

    return S


def collect_point(cap, tracker, window, target, title, subtitle):
    """Muestra un punto, espera a que el ojo llegue y recoge muestras.
    Devuelve la lista de muestras, o None si se pulsa ESC."""

    start = time.time()
    samples = []
    total = CALIB_SETTLE + CALIB_COLLECT

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        data = tracker.process(frame)

        elapsed = time.time() - start

        display = np.zeros(
            (SCREEN_H, SCREEN_W, 3),
            dtype=np.uint8
        )

        # El punto se encoge: ayuda a mantener la mirada fija en el centro
        progress = min(1.0, elapsed / total)
        radius = int(20 - 12 * progress)

        cv2.circle(display, target, 28, (0, 110, 0), 2)
        cv2.circle(display, target, radius, (0, 255, 0), -1)

        cv2.putText(
            display,
            title,
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            subtitle,
            (40, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            return None

        if (
            elapsed >= CALIB_SETTLE
            and data is not None
            and data["openness"] >= OPENNESS_OPEN
        ):
            samples.append(data["features"])

        if elapsed >= total:
            break

    return samples


def calibrate(cap, tracker, mapper, window):

    print("\nStarting calibration...")
    print("Follow the green dot with your eyes.")
    print("Keep your head as still as possible, but relaxed.")
    print("Press ESC to cancel.\n")

    points = calibration_points()

    all_features = []
    all_targets = []
    all_groups = []

    try:

        cv2.setWindowProperty(
            window,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )

        cv2.waitKey(100)

        for index, target in enumerate(points):

            samples = None

            for attempt in range(CALIB_RETRIES + 1):

                samples = collect_point(
                    cap,
                    tracker,
                    window,
                    target,
                    f"CALIBRATION {index + 1}/{len(points)}",
                    "Follow the green dot | ESC to cancel"
                )

                if samples is None:
                    print("Calibration cancelled.")
                    return False

                if len(samples) >= CALIB_MIN_SAMPLES:
                    break

                print(
                    f"Not enough samples at point {index + 1}, "
                    f"retrying ({attempt + 1}/{CALIB_RETRIES})..."
                )

            if samples is None or len(samples) < CALIB_MIN_SAMPLES:

                print(
                    f"Calibration failed at point {index + 1}."
                )

                return False

            kept = trim_outliers(samples)

            for row in kept:
                all_features.append(row)
                all_targets.append(target)
                all_groups.append(index)

            print(
                f"Point {index + 1}/{len(points)} collected "
                f"({len(kept)}/{len(samples)} samples)"
            )

        mapper.fit(all_features, all_targets, all_groups)

        mapper.save()

        print("\nCalibration completed and saved.")
        print(mapper.report)

        return True

    finally:
        restore_camera_window(window)


def recenter(cap, tracker, mapper, window):
    """Correccion rapida de deriva: mira al punto central durante ~2 s."""

    print("\nRecentering: look at the green dot in the middle.")

    target = (SCREEN_W // 2, SCREEN_H // 2)

    try:

        cv2.setWindowProperty(
            window,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )

        cv2.waitKey(100)

        samples = collect_point(
            cap,
            tracker,
            window,
            target,
            "RECENTER",
            "Look at the green dot | ESC to cancel"
        )

        if samples is None or len(samples) < CALIB_MIN_SAMPLES:
            print("Recenter cancelled / not enough samples.")
            return False

        feature = np.median(trim_outliers(samples), axis=0)

        mapper.recenter(feature, target)
        mapper.save()

        print(
            f"Recentered. Offset: "
            f"{mapper.bias[0]:.0f}px, {mapper.bias[1]:.0f}px"
        )

        return True

    finally:
        restore_camera_window(window)


# ============================================================
# BLINK DETECTOR
# ============================================================

class BlinkDetector:

    def __init__(self):

        self.closed = False
        self.start_time = None
        self.first_blink = None
        self.cooldown_until = 0

        self.opening_threshold = OPENNESS_OPEN
        self.closing_threshold = OPENNESS_CLOSED

    def update(self, openness):

        now = time.time()

        # Eye closing
        if (
            not self.closed
            and openness < self.closing_threshold
        ):

            self.closed = True
            self.start_time = now

        # Eye opening
        elif (
            self.closed
            and openness > self.opening_threshold
        ):

            duration = now - self.start_time

            self.closed = False
            self.start_time = None

            if now < self.cooldown_until:
                return None

            # Pause / resume
            if duration >= PAUSE_BLINK_TIME:

                self.first_blink = None
                self.cooldown_until = now + 1.0

                return "PAUSE"

            # Right click
            elif duration >= LONG_BLINK_TIME:

                self.first_blink = None
                self.cooldown_until = now + BLINK_COOLDOWN

                return "RIGHT CLICK"

            # Normal blink
            elif MIN_BLINK_TIME <= duration <= MAX_NORMAL_BLINK:

                if (
                    self.first_blink is not None
                    and now - self.first_blink <= DOUBLE_BLINK_WINDOW
                ):

                    self.first_blink = None
                    self.cooldown_until = now + BLINK_COOLDOWN

                    return "LEFT CLICK"

                self.first_blink = now

        # Expire first blink
        if (
            self.first_blink is not None
            and now - self.first_blink > DOUBLE_BLINK_WINDOW
        ):
            self.first_blink = None

        return None

    def should_freeze(self):
        return self.closed


# ============================================================
# BLINK ONSET (el ojo empieza a cerrarse)
# ============================================================

class BlinkOnset:
    """Detecta el INICIO del parpadeo: la apertura del ojo cae rapido.
    Asi el cursor se congela antes de que la mirada se corrompa, y no hace
    falta esperar a que el ojo este del todo cerrado."""

    def __init__(self):
        self.history = deque()

    def update(self, openness, lookdown, now):

        # Solo en modo EAR: mirar abajo baja la apertura sin ser un parpadeo
        comp = 0.0 if USE_BLINK_BLENDSHAPE else EAR_LOOKDOWN_COMP

        compensated = openness * (1.0 + comp * lookdown)

        self.history.append((now, compensated))

        while (
            self.history
            and now - self.history[0][0] > ONSET_WINDOW
        ):
            self.history.popleft()

        recent_max = max(v for _, v in self.history)

        return compensated < recent_max * ONSET_RATIO

    def reset(self):
        self.history.clear()


# ============================================================
# CURSOR FREEZER
# ============================================================

class CursorFreezer:
    """Decide cuando el cursor debe quedarse quieto (parpadeo, gesto,
    inclinacion de cabeza) y gestiona el retroceso a la posicion anterior."""

    def __init__(self):
        self.until = 0.0
        self.frozen = False
        self.history = deque()   # (t, x, y) de las posiciones del cursor

    def remember(self, now, x, y):

        self.history.append((now, float(x), float(y)))

        while self.history and now - self.history[0][0] > 1.0:
            self.history.popleft()

    def extend(self, now, hold):
        self.until = max(self.until, now + hold)

    def step(self, now, triggers):
        """triggers: lista de (activo, segundos_de_espera).
        Devuelve (congelado, empieza_ahora)."""

        for active, hold in triggers:
            if active:
                self.extend(now, hold)

        frozen = (
            any(active for active, _ in triggers)
            or now < self.until
        )

        started = frozen and not self.frozen
        self.frozen = frozen

        return frozen, started

    def rewind(self, now):
        """Posicion que tenia el cursor hace REWIND_TIME segundos."""

        if not self.history:
            return None

        target = self.history[0][1:]

        for t, x, y in reversed(self.history):
            if t <= now - REWIND_TIME:
                target = (x, y)
                break

        self.history.clear()

        return target


# ============================================================
# GESTURE DETECTOR
# ============================================================

class GestureDetector:

    def __init__(self):

        self.current = None
        self.start = 0
        self.last_trigger = 0

    def update(self, data):

        bs = data["blendshapes"]

        gesture = None

        if bs.get("jawOpen", 0) > JAW_THRESHOLD:
            gesture = "MOUTH OPEN"

        elif bs.get("browInnerUp", 0) > BROW_THRESHOLD:
            gesture = "BROW RAISE"

        now = time.time()

        if gesture != self.current:
            self.current = gesture
            self.start = now

        if gesture is None:
            return None

        if (
            now - self.start >= GESTURE_HOLD
            and now - self.last_trigger > 0.8
        ):
            self.last_trigger = now
            return gesture

        return None


# ============================================================
# HEAD TILT VOLUME CONTROLLER
# ============================================================

class VolumeTiltController:

    def __init__(self):

        self.last_action = 0
        self.last_direction = None

    def update(self, roll):

        now = time.time()

        angle = float(roll)

        # Neutral position: do nothing
        if abs(angle) < VOLUME_NEUTRAL_ANGLE:

            self.last_direction = None
            return None, 0.0

        # Activation threshold
        if abs(angle) < VOLUME_START_ANGLE:
            return None, 0.0

        # Positive roll = volume up
        # Negative roll = volume down
        if angle > 0:
            direction = "volumeup"
        else:
            direction = "volumedown"

        # Map tilt intensity to repetition interval
        intensity = (
            abs(angle) - VOLUME_START_ANGLE
        ) / (
            VOLUME_MAX_ANGLE - VOLUME_START_ANGLE
        )

        intensity = float(np.clip(intensity, 0.0, 1.0))

        interval = (
            VOLUME_SLOW_INTERVAL
            - intensity * (
                VOLUME_SLOW_INTERVAL - VOLUME_FAST_INTERVAL
            )
        )

        # Reset timer if direction changes
        if direction != self.last_direction:

            self.last_direction = direction
            self.last_action = 0

        # Repeat volume command according to angle
        if now - self.last_action >= interval:

            pyautogui.press(direction)

            self.last_action = now

            return direction, intensity

        return direction, intensity

    def reset(self):

        self.last_action = 0
        self.last_direction = None


# ============================================================
# DWELL CLICK
# ============================================================

class DwellClick:
    """Clic por permanencia. Tras un clic NO vuelve a hacer clic hasta que
    la mirada salga del radio (antes disparaba en bucle con la mirada quieta)."""

    def __init__(self):

        self.position = None
        self.start = time.time()
        self.armed = True

    def update(self, x, y):

        now = time.time()

        current = np.array([x, y], dtype=float)

        if self.position is None:

            self.position = current
            self.start = now
            self.armed = True

            return False

        distance = np.linalg.norm(current - self.position)

        # Se movio: nuevo punto de reposo y vuelve a armarse
        if distance > DWELL_RADIUS:

            self.position = current
            self.start = now
            self.armed = True

            return False

        if self.armed and now - self.start >= DWELL_TIME:

            self.armed = False

            return True

        return False

    def reset(self):

        self.position = None
        self.start = time.time()
        self.armed = True


# ============================================================
# CURSOR FILTER (One Euro Filter)
# ============================================================

class OneEuroFilter:
    """Filtro adaptativo: muy suave cuando la mirada esta quieta (quita el
    temblor) y casi sin retardo cuando te mueves rapido. Un EMA fijo tiene
    que elegir entre uno u otro."""

    def __init__(self, min_cutoff, beta, d_cutoff):

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):

        tau = 1.0 / (2.0 * math.pi * cutoff)

        return 1.0 / (1.0 + tau / dt)

    def update(self, value, t):

        value = np.asarray(value, dtype=float)

        if self.x is None:

            self.set(value, t)

            return self.x

        dt = max(t - self.t, 1e-3)
        self.t = t

        # Velocidad filtrada
        raw_dx = (value - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)

        self.dx = a_d * raw_dx + (1.0 - a_d) * self.dx

        speed = float(np.linalg.norm(self.dx))

        # Mas velocidad = mas frecuencia de corte = menos suavizado
        cutoff = self.min_cutoff + self.beta * speed

        a = self._alpha(cutoff, dt)

        self.x = a * value + (1.0 - a) * self.x

        return self.x

    def set(self, value, t):

        self.x = np.asarray(value, dtype=float).copy()
        self.dx = np.zeros_like(self.x)
        self.t = t

    def reset(self):

        self.x = None
        self.dx = None
        self.t = None


class CursorFilter:

    def __init__(self):

        self.filter = OneEuroFilter(
            ONE_EURO_MIN_CUTOFF,
            ONE_EURO_BETA,
            ONE_EURO_D_CUTOFF
        )

    def update(self, x, y, t):
        return self.filter.update([x, y], t)

    def set(self, x, y, t):
        self.filter.set([x, y], t)

    def reset(self):
        self.filter.reset()


# ============================================================
# MAIN
# ============================================================

tracker = FaceTracker()
mapper = GazeMapper()

feature_smoother = FeatureSmoother(FEATURE_HISTORY)

cursor_filter = CursorFilter()
blink_detector = BlinkDetector()
blink_onset = BlinkOnset()
freezer = CursorFreezer()
gesture_detector = GestureDetector()
volume_controller = VolumeTiltController()
dwell = DwellClick()

calibrated = mapper.load()
paused = False

cap = cv2.VideoCapture(CAMERA_ID)

# MJPG permite 30 fps reales a 720p en la mayoria de webcams (con el formato
# por defecto muchas bajan a 10-15 fps, y eso empeora precision y retardo).
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
# Buffer de 1 frame: evita procesar imagenes antiguas (menos retardo)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print(
    f"Camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
    f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
    f"{cap.get(cv2.CAP_PROP_FPS):.0f} fps"
)

window = "Face Controller"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, PREVIEW_W, PREVIEW_H)
cv2.moveWindow(window, 100, 80)

print("""
========================================
             FACE CONTROLLER
========================================

C       Calibrate (full, ~45 s)
R       Recenter (quick drift fix, ~2 s)
P       Pause / Resume
A       Enable / Disable actions
D       Enable / Disable dwell click
+ / -   Change cursor gain
Q       Exit

Double blink = Left click
Long blink   = Right click
Eyes closed 2 seconds = Pause / Resume

Head tilt right = Volume up
Head tilt left  = Volume down
Larger tilt     = Faster volume change

The cursor stays still while you blink,
make a gesture or tilt your head.

TIP: if the cursor drifts after a while,
look at the screen centre and press R.

NOTE: after updating, press C to recalibrate
(the old calibration is not compatible).

========================================
""")

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        now = time.time()

        data = tracker.process(frame)

        gesture_text = "NONE"
        blink_text = "OPEN"
        volume_text = "NEUTRAL"
        volume_intensity = 0.0
        lock_text = "-"

        if data is not None:

            openness = data["openness"]
            bs = data["blendshapes"]

            # =============================================
            # 1. BLINK DETECTION
            # =============================================

            blink_event = blink_detector.update(openness)

            eyes_closed = blink_detector.should_freeze()

            # =============================================
            # 2. BLINK ACTIONS
            # =============================================

            if blink_event == "PAUSE":

                paused = not paused

                cursor_filter.reset()
                feature_smoother.reset()
                dwell.reset()

            elif blink_event == "LEFT CLICK":

                if ACTIONS_ENABLED:
                    pyautogui.click(button="left")

            elif blink_event == "RIGHT CLICK":

                if ACTIONS_ENABLED:
                    pyautogui.click(button="right")

            # =============================================
            # 3. FREEZE: parpadeo, gesto o inclinacion
            # =============================================

            onset = blink_onset.update(
                openness,
                data["lookdown"],
                now
            )

            blink_lock = eyes_closed or onset

            gesture_lock = (
                bs.get("jawOpen", 0) > JAW_FREEZE
                or bs.get("browInnerUp", 0) > BROW_FREEZE
            )

            tilt_lock = (
                abs(data["roll"]) >= VOLUME_NEUTRAL_ANGLE
            )

            frozen, started = freezer.step(
                now,
                [
                    (blink_lock, HOLD_AFTER_BLINK),
                    (gesture_lock, HOLD_AFTER_GESTURE),
                    (tilt_lock, HOLD_AFTER_TILT)
                ]
            )

            if started:

                # Los frames justo antes de congelar ya estan contaminados:
                # el cursor vuelve a donde estaba un instante antes.
                if calibrated and not paused:

                    target = freezer.rewind(now)

                    if target is not None:

                        pyautogui.moveTo(
                            int(target[0]),
                            int(target[1])
                        )

                        cursor_filter.set(target[0], target[1], now)

                else:
                    freezer.history.clear()

                feature_smoother.reset()
                dwell.reset()

            reasons = []

            if blink_lock:
                reasons.append("BLINK")

            if gesture_lock:
                reasons.append("GESTURE")

            if tilt_lock:
                reasons.append("TILT")

            if frozen:
                lock_text = "+".join(reasons) or "HOLD"

            # =============================================
            # 4. FEATURES (solo con el cursor libre)
            # =============================================

            if not frozen:

                smoothed_features = feature_smoother.update(
                    data["features"]
                )

            else:

                smoothed_features = None

            # =============================================
            # 5. FACIAL GESTURES
            # =============================================

            gesture = gesture_detector.update(data)

            if gesture is not None:

                gesture_text = gesture

                if ACTIONS_ENABLED:

                    key = GESTURE_KEYS.get(gesture)

                    if key:
                        pyautogui.press(key)

            # =============================================
            # 6. HEAD TILT VOLUME CONTROL
            # =============================================

            if (
                ACTIONS_ENABLED
                and not paused
                and not eyes_closed
            ):

                direction, volume_intensity = (
                    volume_controller.update(data["roll"])
                )

                if direction == "volumeup":

                    volume_text = (
                        f"VOLUME UP "
                        f"{volume_intensity * 100:.0f}%"
                    )

                elif direction == "volumedown":

                    volume_text = (
                        f"VOLUME DOWN "
                        f"{volume_intensity * 100:.0f}%"
                    )

            else:

                volume_controller.reset()

            # =============================================
            # 7. GAZE TO SCREEN
            # =============================================

            if frozen:

                dwell.reset()

                if eyes_closed:
                    blink_text = "CLOSED - CURSOR LOCKED"

            elif (
                calibrated
                and not paused
                and smoothed_features is not None
                and feature_smoother.ready()
            ):

                prediction = mapper.predict(smoothed_features)

                if prediction is not None:

                    x = prediction[0]
                    y = prediction[1]

                    x = SCREEN_W / 2 + (x - SCREEN_W / 2) * GAIN_X
                    y = SCREEN_H / 2 + (y - SCREEN_H / 2) * GAIN_Y

                    x = np.clip(x, 3, SCREEN_W - 3)
                    y = np.clip(y, 3, SCREEN_H - 3)

                    filtered = cursor_filter.update(x, y, now)

                    pyautogui.moveTo(
                        int(filtered[0]),
                        int(filtered[1])
                    )

                    freezer.remember(now, filtered[0], filtered[1])

                    if DWELL_ENABLED and ACTIONS_ENABLED:

                        if dwell.update(filtered[0], filtered[1]):
                            pyautogui.click()

            # =============================================
            # 8. DRAW IRIS
            # =============================================

            cv2.circle(
                frame,
                tuple(data["right_iris"].astype(int)),
                4,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                frame,
                tuple(data["left_iris"].astype(int)),
                4,
                (0, 255, 0),
                -1
            )

        else:

            blink_text = "NO FACE"

            # Sin cara (p. ej. ojos cerrados): el cursor NO se reinicia,
            # se queda donde esta y espera al volver la cara.
            freezer.extend(now, HOLD_AFTER_BLINK)
            blink_onset.reset()
            feature_smoother.reset()
            dwell.reset()
            volume_controller.reset()

        # =============================================
        # HUD
        # =============================================

        if data is not None:

            cv2.putText(
                frame,
                f"Gaze X: {data['gaze_x']:.3f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Gaze Y: {data['gaze_y']:.3f}",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Openness: {data['openness']:.2f}  EAR: {data['ear']:.3f}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Head angle: {data['roll']:.1f} deg",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        status = "PAUSED" if paused else "ACTIVE"

        if not calibrated:
            status = "NOT CALIBRATED"

        cv2.putText(
            frame,
            f"STATUS: {status}",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"BLINK: {blink_text}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"ACTIONS: {'ON' if ACTIONS_ENABLED else 'OFF'}",
            (20, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"DWELL: {'ON' if DWELL_ENABLED else 'OFF'}",
            (20, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"GAIN: {GAIN_X:.2f}",
            (20, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"VOLUME: {volume_text}",
            (20, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 255),
            2
        )

        cv2.putText(
            frame,
            f"CURSOR LOCK: {lock_text}",
            (20, 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if lock_text != "-" else (255, 255, 255),
            2
        )

        if gesture_text != "NONE":

            cv2.putText(
                frame,
                gesture_text,
                (20, 415),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        cv2.imshow(window, frame)

        # =============================================
        # KEYBOARD CONTROLS
        # =============================================

        key = cv2.waitKey(1) & 0xFF

        if key in [ord("q"), 27]:
            break

        elif key == ord("c"):

            paused = True

            success = calibrate(cap, tracker, mapper, window)

            calibrated = success
            paused = False

            cursor_filter.reset()
            feature_smoother.reset()
            blink_onset.reset()
            freezer.history.clear()
            dwell.reset()
            volume_controller.reset()

            if success:
                print("New calibration activated.")

        elif key == ord("r"):

            if calibrated:

                paused = True

                recenter(cap, tracker, mapper, window)

                paused = False

                cursor_filter.reset()
                feature_smoother.reset()
                blink_onset.reset()
                freezer.history.clear()
                dwell.reset()
                volume_controller.reset()

            else:
                print("Calibrate first (C).")

        elif key == ord("p"):

            paused = not paused

            cursor_filter.reset()
            feature_smoother.reset()
            dwell.reset()
            volume_controller.reset()

        elif key == ord("a"):

            ACTIONS_ENABLED = not ACTIONS_ENABLED

            volume_controller.reset()

        elif key == ord("d"):

            DWELL_ENABLED = not DWELL_ENABLED

            dwell.reset()

        elif key in [ord("+"), ord("=")]:

            GAIN_X += 0.05
            GAIN_Y += 0.05

        elif key == ord("-"):

            GAIN_X = max(0.2, GAIN_X - 0.05)
            GAIN_Y = max(0.2, GAIN_Y - 0.05)

finally:

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()