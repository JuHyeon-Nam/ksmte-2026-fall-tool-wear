"""마모 칠하기 — 계산 부분(화면 없음). 화면(paint_app.py)은 이 파일의 마스크를 그대로 그리고, 면적도 여기서만 센다.

규칙(모두 이 파일 한 곳):
- 밝기 = 흑백 값 0~255. 컬러 사진은 OpenCV BGR→GRAY = 0.299 R + 0.587 G + 0.114 B(ITU-R BT.601).
  [근거] OpenCV cvtColor 공식 문서(Color conversions, RGB↔GRAY).
- 자동 칠 = 박스 안에서 밝기 ≥ 문턱인 픽셀(현미경 측정 프로그램의 '밝기로 뽑기'와 같은 생각). 날·모양 규칙 없음.
  고르면 덧붙임: 작은 조각 빼기(8방향으로 이어진 조각 넓이 < N px), 구멍 채우기(칠에 둘러싸여 박스 테두리에 닿지 않는 빈 곳).
  [근거] OpenCV connectedComponentsWithStats·floodFill 공식 문서.
  문턱은 비율(%)로 정함: 문턱 = 중앙값 + 비율 × (상위 0.1% − 중앙값), 박스마다 다시 계산.
  = '박스 안 보통 밝기를 0%, 가장 밝은 곳을 100%로 놓고 몇 % 밝기부터 칠할지'. 문턱 숫자를 직접 줄 수도 있음(set_auto(threshold=…)).
  처음 값(분석_20261118/RESULTS.md, 공구 A·B × 11-14·11-17 4묶음 67자세 vs 현미경 칠):
    · 여러 자세 = 32% + 치즐 둘레만 + 자세 투표 40% → 대표 칠이 현미경의 0.91~1.04배(평균 1.00), 모양 일치 F 0.90~0.98
    · 사진 한 장(맞춤·배경 빼기·투표 없음) = 40%
- 치즐 둘레만(여러 자세, 일자 정렬로 치즐 선을 알 때): 현미경 칠의 99%가 치즐 선에서 A 16 px, B 8 px 안(2.74 µm/px).
  자동 칠 중 치즐 선에서 ±44 µm(16 px) 밖은 버리고, 선 ±11 µm(4 px) 안에 닿는 조각만 남김 → 공구 면 연마 줄무늬·반사·배경을 뺌.
- 대표 칠(자세 투표): 자세마다 자동 칠 → 맞춘 화면에서 칸마다 '칠한 자세 비율' ≥ 40%인 칸 = 대표 칠(한 공구에 칠 하나, 손으로 고침).
  다른 규칙(평균 + k·표준편차)은 자세끼리 덜 흔들리지만 마모가 늘어도 문턱이 같이 올라가 늘어난 만큼을 못 잼
  (260211 현미경 15→120구멍: 실제 2.35배, 이 규칙 1.35배, 위 비율 규칙 2.24배) → 쓰지 않음.
- 배경 빼기(여러 자세를 맞춘 때만): 드릴 사이 틈으로 보이는 뒤쪽 배경은 드릴과 같이 돌지 않아, 맞춘 화면에서 자세마다 다른 곳에
  흐린 밝은 덩어리로 들어옴. 자동 칠 조각(8방향) 중 절반 넘는 칸이 '모든 자세 중앙값 영상'의 2배 + 10보다 밝은 조각 = 그 자세에만
  있는 밝음 → 배경으로 보고 뺌. 진짜 마모 띠는 모든 자세 같은 자리라 남음. (자세 간 흔들림 A 31→24%, B 40→17%)
- 사진 밖 칸(맞춰 돌린 화면의 빈 귀퉁이)은 밝기 통계에도, 자동 칠에도 넣지 않음.
- 띠 밝기 규칙(사진 한 장씩, 일자 정렬로 치즐 선을 알 때 — 2026-11-18 2차, 분석_20261118/RESULTS.md 14절):
  사진을 σ 0.5 px로 살짝 흐린 뒤, 치즐 선을 따라 자리(1 px)마다 '띠 밝기' = 선 ±6 px 안 가장 밝은 값(선 따라 중앙값 5칸 + σ 3 다듬기).
  칠 = 선 ±12 px(33 µm) 안 & 밝기 ≥ 바탕 + 55% × (그 자리 띠 밝기 − 바탕) & 밝기 ≥ 바탕 + 20% × (박스 상위 0.1% − 바탕) & 선 ±4 px에 닿는 조각.
  = '가장 밝은 곳 = 100%'를 박스 전체가 아니라 그 자리 띠 자신으로 → 배경 반사·번쩍임에 덜 흔들림.
  사진 한 장씩 4묶음 63장: ±15% 안 51% → 67%, 90%가 31% → 25% 안(현미경 대비).
- 손으로 고친 것 = 픽셀마다 +1(칠함) / −1(지움) / 0(자동 따름). 같은 픽셀은 나중에 한 것이 이김.
  문턱·덧붙임을 바꿔도 손으로 고친 곳은 그대로 남음.
- 최종 칠 = (자동 칠이고 지우지 않음) 또는 칠함. 박스 안만(박스 밖은 칠할 수 없고 세지 않음).
- 면적 = 최종 칠 픽셀 수 × (µm/px)². 화면의 칠도 이 마스크 그대로 그리므로 보이는 칠 = 세는 칠.
  저장한 뒤 마스크.png를 다시 읽어 픽셀 수가 같은지 확인한다.
- 붓 = 지름 d px 원(가운데 픽셀 기준, x²+y² ≤ r²+r, r=(d−1)/2). 끌면 r/2 px(최소 1 px) 간격으로 원을 찍어 빈틈 없음.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

APP_VERSION = "2026.11.18 (v2)"
PAINT, ERASE, AUTO = 1, -1, 0
BRUSH_DIAMETERS = (1, 3, 5, 9, 15, 25, 41)  # 붓 지름(px). 화면 단추와 같은 차례
UNDO_LIMIT = 300
GRAY_RULE = "OpenCV BGR2GRAY = 0.299 R + 0.587 G + 0.114 B"

# 사진 크기별 µm/px 처음 값(사진마다 바꿀 수 있음)
SCALE_PRESETS = [
    ("카메라 2.74 (센서 2.74 µm ÷ 렌즈 1.0배, 제원값·기본)", 2.74),
    ("카메라 2.725 (현미경에 맞춰 잰 값, v1 기본)", 2.725),
    ("현미경 실험용 드릴 1.70 (키엔스 CSV로 확인)", 1.70),
    ("현미경 <REFERENCE_SAMPLE> 2월(260208·260211) 3.035 (눈금자)", 3.035),
]
# 카메라 2.74 = FLIR Forge 5GigE(IMX537) 화소 2.74 µm ÷ Edmund 텔레센트릭 1.0배(2026-11-18 제원 확인).
# 현미경 맞춤으로 잰 값(믿을 만한 공구 B) 2.727~2.734와 0.2~0.5% 차 — 눈금자 사진으로 확정 전. v1은 2.725.
SIZE_DEFAULT_SCALE = {(2448, 2048): 2.74, (2048, 1536): 1.70}  # (가로, 세로) → µm/px

# 현미경(Keyence) µm/px는 사진 크기가 아니라 배율(줌)마다 다름 — 사진 오른쪽 아래 파란 눈금자(글자 늘 "1000.00µm")로 잼.
# 눈금자 양끝 세로 눈금의 '가운데' 사이 = 1000 µm(선 전체 길이는 눈금 두께만큼 약 6 px 더 김).
# 확인(2026-11-19): 실험용 드릴 589.0~589.5 px → 1.697(CSV 1 px = 2.89 µm² → 1.70과 0.2%),
#                   <REFERENCE_SAMPLE> 260208·260211 329.5 px → 3.035, 260211 BUE·75는 배율이 또 다름.
SCALE_BAR_UM = 1000.0
KNOWN_MIC_SCALES = {  # 눈금자 값이 0.5% 안이면 이 값을 씀(JPEG라 눈금 위치가 ±0.5 px 흔들림)
    1.70: "실험용 드릴 배율, 키엔스 CSV로 확인된 값",
    3.035: "<REFERENCE_SAMPLE> 2월 배율, 260208·260211 사진 51장 눈금자 중앙값",
}


def keyence_scale_bar(img: np.ndarray) -> tuple[float, float] | None:
    """현미경 사진의 파란 1000 µm 눈금자 → (µm/px, 눈금 사이 px). 눈금자가 없으면 None(카메라 사진 등)."""
    if img.ndim != 3 or img.shape[2] < 3:
        return None
    h = img.shape[0]
    sub = img[int(h * 0.8) :, :, :3].astype(np.int16)
    b, g, r = sub[..., 0], sub[..., 1], sub[..., 2]
    blue = (b > 120) & (b - r > 60) & (b - g > 60)
    best = (0, 0, 0, 0)
    for y in np.flatnonzero(blue.sum(1) >= 60):
        xs = np.flatnonzero(blue[y])
        run = max(np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1), key=len)
        if len(run) > best[0]:
            best = (len(run), int(y), int(run[0]), int(run[-1]))
    n, yb, xa, xb = best
    if n < 60:
        return None
    col = blue[max(0, yb - 20) : yb + 21, xa : xb + 1].sum(0)
    idx = np.flatnonzero(col >= np.median(col) + 3)  # 세로 눈금(선보다 위아래로 김)
    if len(idx) == 0:
        return None
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    left, right = groups[0], groups[-1]
    if len(groups) < 2 or left[0] > 6 or right[-1] < len(col) - 7:
        return None
    span = float(right.mean() - left.mean())
    if span < 50:
        return None
    return SCALE_BAR_UM / span, span


def scale_for(img: np.ndarray, current: float) -> tuple[float, str]:
    """사진 → (처음 µm/px, 어떻게 정했는지). 현미경 눈금자 > 사진 크기 표 > 지금 값."""
    sb = keyence_scale_bar(img)
    if sb is not None:
        um, span = sb
        for k, why in KNOWN_MIC_SCALES.items():
            if abs(um / k - 1) < 0.005:
                return (
                    k,
                    f"현미경 눈금자 1000 µm = {span:.1f} px → {um:.3f} ≈ {k:g} µm/px({why})",
                )
        return round(um, 3), f"현미경 눈금자 1000 µm = {span:.1f} px → {um:.3f} µm/px"
    h, w = img.shape[:2]
    v = SIZE_DEFAULT_SCALE.get((int(w), int(h)))
    if v is not None:
        return v, f"사진 크기 {w}×{h} → {v:g} µm/px"
    return current, ""


# ====================================================================== 파일
def read_image(path) -> np.ndarray:
    """한글 경로도 읽힘(np.fromfile + imdecode; cv2.imread는 Windows 한글 경로를 못 읽음).
    컬러 = BGR 3채널, 흑백 = 2차원. 32비트 BMP의 4번째 칸(알파)은 버림. 16비트는 8비트로(위 8비트)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"사진을 읽지 못했습니다: {path}")
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError(f"지원하지 않는 사진 형식입니다({img.dtype})")
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    return np.ascontiguousarray(img)


def write_png(path, arr: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise OSError(f"PNG를 만들지 못했습니다: {path}")
    buf.tofile(str(path))


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def default_scale(width: int, height: int, current: float) -> float:
    return SIZE_DEFAULT_SCALE.get((int(width), int(height)), current)


# ====================================================================== 모양
def radius_of(diameter: int) -> int:
    return max(0, (int(diameter) - 1) // 2)


_DISKS: dict[int, np.ndarray] = {}


def disk(r: int) -> np.ndarray:
    """붓 원: 가운데 픽셀에서 x²+y² ≤ r²+r (r=0 → 1 px, r=1 → 3×3)."""
    if r not in _DISKS:
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        _DISKS[r] = (xx * xx + yy * yy) <= r * r + r
    return _DISKS[r]


def remove_small(m: np.ndarray, min_px: int) -> np.ndarray:
    """8방향으로 이어진 조각 중 넓이 < min_px 인 것 빼기."""
    if min_px <= 1 or not m.any():
        return m
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[lab]


def fill_holes(m: np.ndarray) -> np.ndarray:
    """칠에 둘러싸인 빈 곳 채우기: 박스 테두리에서 4방향으로 닿는 빈 곳만 '바깥', 나머지 빈 곳 = 구멍."""
    if not m.any():
        return m
    h, w = m.shape
    pad = np.ones((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = (~m).astype(np.uint8)
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(pad, ff, (0, 0), 2, flags=4)
    return m | (pad[1:-1, 1:-1] == 1)


SUGGEST_PCT = 40.0  # 사진 한 장일 때 처음 문턱 비율(%) [제안] — 분석_20261118(11-17 33장, 맞춤 없이 상자만 = 39~42%)
SESSION_PCT = 32.0  # 여러 자세(맞춤 + 배경 빼기 + 치즐 둘레 + 투표)일 때 [제안] — 4묶음 현미경 대비 0.91~1.04
CORRIDOR_UM = 44.0  # 치즐 선 둘레 폭(±µm) — 2.74 µm/px에서 16 px
TOUCH_UM = 11.0  # 조각이 이만큼(±µm) 치즐 선 가까이에 닿아야 남김 — 4 px
VOTE_FRAC = 0.40  # 대표 칠 = 자세의 40% 이상이 칠한 칸
RIDGE_PCT = 50.0  # 띠 밝기 규칙: 그 자리 띠 밝기의 몇 %부터 칠할지 [제안] — 날 아래쪽 5 px와 함께(분석_20261118 14절)
RIDGE_GATE = 0.20  # 띠 밝기 규칙: 박스 밝기 범위의 이만큼은 넘어야(어두운 곳 잡티 막기)
RIDGE_CORRIDOR_UM = 33.0  # 띠 밝기 규칙: 치즐 선 위쪽 33 µm(2.74 µm/px에서 12 px)
RIDGE_FACE_UM = 13.7  # 날 아래쪽(공구 면 쪽, 180° 대칭으로 접은 +쪽)은 13.7 µm(2.74 µm/px에서 5 px)까지만 — 더 칠하던 곳의 80~90%가 여기
RIDGE_NEAR_PX = 6  # 띠 밝기를 찾는 폭(선 ±px)
RIDGE_BLUR = 0.5  # 살짝 흐림(σ px)
BG_K, BG_ADD, BG_FRAC = (
    2.0,
    10.0,
    0.5,
)  # 배경 빼기: 조각의 절반 넘는 칸이 중앙값 영상 × 2 + 10보다 밝으면 뺌(1.5~3배로 바꿔도 결과 거의 같음)


def _valid_values(gray_box: np.ndarray, valid_box: np.ndarray | None) -> np.ndarray:
    g = np.ascontiguousarray(gray_box)
    if valid_box is not None:
        g = g[valid_box]
    return g if g.size else np.zeros(1, np.uint8)


def box_levels(
    gray_box: np.ndarray, valid_box: np.ndarray | None = None
) -> tuple[float, float]:
    """(보통 밝기 = 박스 안 흑백 중앙값, 가장 밝은 곳 = 상위 0.1% 밝기). 픽셀 하나가 튀어도 흔들리지 않게 상위 0.1%를 씀.
    valid_box = 사진 안 칸(맞춰 돌린 화면의 빈 귀퉁이 빼기)."""
    g = _valid_values(gray_box, valid_box)
    return float(np.median(g)), float(np.percentile(g, 99.9))


def threshold_from_percent(
    gray_box: np.ndarray, pct: float, valid_box: np.ndarray | None = None
) -> tuple[int, float, float]:
    """문턱 = 중앙값 + pct% × (가장 밝은 곳 − 중앙값), 0~255 밝기로 반올림, 1~255로 자름. → (문턱, 중앙값, 가장 밝은 곳)"""
    f, p = box_levels(gray_box, valid_box)
    return int(max(1, min(255, round(f + pct / 100.0 * (p - f))))), f, p


def suggest_threshold(gray_box: np.ndarray, pct: float = SUGGEST_PCT) -> tuple[int, str]:
    """처음 문턱과 그 설명(보고용 스크립트에서도 씀)."""
    t, f, p = threshold_from_percent(gray_box, pct)
    return t, f"문턱 = 중앙값 {f:.0f} + {pct:g}% × (가장 밝은 곳 {p:.0f} − {f:.0f}) = {t}"


def is_saturated(gray_box: np.ndarray, valid_box: np.ndarray | None = None) -> bool:
    """박스 안 상위 0.1% 밝기가 255 = 빛나는 곳이 잘림(포화) → 노출 낮춘 사진을 권함."""
    return float(np.percentile(_valid_values(gray_box, valid_box), 99.9)) >= 255.0


def corridor_keep(m: np.ndarray, dist: np.ndarray, corridor: float, touch: float) -> np.ndarray:
    """치즐 선까지 거리 dist(같은 크기)로: 선 ±corridor 밖을 지우고, 남은 8방향 조각 중 선 ±touch 안에 닿는 것만."""
    m = m & (dist <= corridor)
    if not m.any():
        return m
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[m & (dist <= touch)])] = True
    keep[0] = False
    return keep[lab]


def ridge_line(
    g: np.ndarray,
    dist: np.ndarray,
    along: np.ndarray,
    valid: np.ndarray | None = None,
    near: float = RIDGE_NEAR_PX,
    smooth: float = 3.0,
) -> np.ndarray:
    """칸마다 '그 자리 띠 밝기': 치즐 선 위치(along, 1 px 칸)마다 선 ±near 안 가장 밝은 값 → 선 따라 중앙값 5칸 + σ smooth 다듬기."""
    sb = np.round(along).astype(np.int32)
    lo, hi = int(sb.min()), int(sb.max())
    sel = dist <= near
    if valid is not None:
        sel &= valid
    tmp = np.full(hi - lo + 1, -np.inf, np.float32)
    if sel.any():
        np.maximum.at(tmp, sb[sel] - lo, g[sel])
    ok = np.isfinite(tmp)
    if not ok.any():
        return np.zeros_like(g)
    tmp[~ok] = np.median(tmp[ok])
    k = 5
    pad = np.pad(tmp, k // 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1).astype(np.float32)
    r = cv2.GaussianBlur(
        med.reshape(1, -1), (0, 0), sigmaX=smooth, sigmaY=0.01, borderType=cv2.BORDER_REPLICATE
    ).ravel()
    return r[np.clip(sb - lo, 0, len(r) - 1)]


def folded_side(dist: np.ndarray, along: np.ndarray, signed: np.ndarray) -> np.ndarray:
    """치즐 선까지 부호 있는 거리를 180° 대칭으로 접음: 선 위 위치가 +인 반쪽은 그대로, −인 반쪽은 부호를 바꿈.
    드릴을 돌리거나 화면을 180° 뒤집어도 같은 값 → +쪽 = 늘 같은 면(날 아래 공구 면)."""
    return np.where(along >= 0, signed, -signed).astype(np.float32)


def ridge_rule_mask(
    g: np.ndarray,
    dist: np.ndarray,
    along: np.ndarray,
    pct: float,
    gate: float,
    corridor: float,
    touch: float,
    valid: np.ndarray | None = None,
    blur: float = RIDGE_BLUR,
    near: float = RIDGE_NEAR_PX,
    side: np.ndarray | None = None,
    face: float | None = None,
):
    """띠 밝기 규칙(박스 크기 배열) → (칠, 바탕, 박스 상위 0.1%, 그 자리 띠 밝기).
    side = 접은 거리(folded_side), face = +쪽(날 아래 공구 면)은 이만큼(px)까지만. 없으면 양쪽 ±corridor."""
    g = g.astype(np.float32)
    if blur > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur)
    vals = g if valid is None else g[valid]
    vals = vals if vals.size else np.zeros(1, np.float32)
    f, pk = float(np.median(vals)), float(np.percentile(vals, 99.9))
    rl = ridge_line(g, dist, along, valid, near)
    band = (
        (dist <= corridor)
        if side is None or face is None
        else ((side <= face + 1e-6) & (side >= -corridor))
    )
    m = band & (g >= f + gate * (pk - f)) & (g >= f + pct / 100.0 * (rl - f))
    if valid is not None:
        m &= valid
    return (
        corridor_keep(
            m, dist, corridor if side is None or face is None else max(corridor, face), touch
        ),
        f,
        pk,
        rl,
    )


def remove_background_blobs(
    g: np.ndarray,
    consensus: np.ndarray,
    m: np.ndarray,
    k: float = BG_K,
    add: float = BG_ADD,
    frac: float = BG_FRAC,
) -> np.ndarray:
    """자동 칠 m의 8방향 조각 중, 칸의 frac 넘게 '중앙값 영상 × k + add'보다 밝은 조각을 뺌 → 남은 칠(bool).
    g = 이 자세 박스 밝기, consensus = 맞춘 모든 자세의 칸별 중앙값(같은 크기)."""
    if not m.any():
        return m
    odd = g.astype(np.float32) > (k * consensus.astype(np.float32) + add)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m
    oddcnt = np.bincount(lab.ravel(), weights=odd.ravel().astype(np.float64), minlength=n)
    keep = oddcnt / np.maximum(st[:, cv2.CC_STAT_AREA], 1) <= frac
    keep[0] = False
    return keep[lab]


# ====================================================================== 문서(사진 한 장)
class PaintDoc:
    def __init__(self, image: np.ndarray, path: str = "", um_per_px: float = 2.74):
        self.image = image
        self.gray = to_gray(image)
        self.h, self.w = self.gray.shape
        self.path = str(path)
        self.um_per_px = float(um_per_px)
        self.box: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1), 끝 미포함
        self.percent: float | None = (
            SUGGEST_PCT  # 문턱 비율(%) — 박스마다 문턱을 다시 계산. None = 아래 문턱 숫자를 그대로
        )
        self.threshold = 200  # 지금 쓰는 문턱(밝기 ≥). percent가 있으면 박스에서 계산한 값
        self.levels: tuple[float, float] | None = None  # 지금 박스의 (중앙값, 가장 밝은 곳)
        self.min_piece = 0
        self.fill_holes = False
        self.valid: np.ndarray | None = None  # 사진 안 칸(사진 크기 bool). None = 모두
        self.consensus: np.ndarray | None = (
            None  # 배경 빼기용 '모든 자세 중앙값' 박스 영상(박스 크기)
        )
        self.bg_remove = False
        self.chisel_dist: np.ndarray | None = (
            None  # 박스 칸마다 치즐 선까지 거리(px, 박스 크기)
        )
        self.corridor_px: float | None = None  # 치즐 둘레 폭(±px). None = 끔
        self.touch_px = 4.0
        self.fixed_auto: np.ndarray | None = (
            None  # 대표 칠: 자세 투표로 정한 자동 칠(박스 크기). 있으면 문턱 대신 이것
        )
        self.chisel_along: np.ndarray | None = (
            None  # 박스 칸마다 치즐 선 위 위치(px, 박스 크기) — 띠 밝기 규칙
        )
        self.chisel_side: np.ndarray | None = (
            None  # 박스 칸마다 접은 거리(folded_side, + = 날 아래 공구 면 쪽)
        )
        self.face_px: float | None = None  # 날 아래쪽 폭(px). None = 위아래 같은 폭
        self.ridge_pct: float | None = (
            None  # 띠 밝기 규칙(%) — 있으면(그리고 치즐 선을 알면) 이 규칙
        )
        self.ridge_gate = RIDGE_GATE
        self.ridge_range: tuple[float, float] | None = (
            None  # 지금 박스의 띠 밝기 범위(글로 보여 줌)
        )
        self.override = np.zeros((self.h, self.w), np.int8)
        self._auto: np.ndarray | None = None
        self._removed: np.ndarray | None = None
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._stroke: dict | None = None

    # ------------------------------------------------------------------ 박스
    def lost_edits(self, box) -> int:
        """이 박스로 바꾸면 사라질(박스 밖) 손 고침 픽셀 수."""
        x0, y0, x1, y1 = self._clip_box(box)
        n = int(np.count_nonzero(self.override))
        return n - int(np.count_nonzero(self.override[y0:y1, x0:x1]))

    def _clip_box(self, box):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        return max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)

    def set_box(self, box) -> bool:
        """박스(사진 픽셀, 끝 미포함)를 정함. 너무 작으면(2 px 미만) 안 바꿈. 박스 밖 손 고침은 지움(되돌리기 가능)."""
        new = self._clip_box(box)
        if new[2] - new[0] < 2 or new[3] - new[1] < 2 or new == self.box:
            return False
        old_box, old_ov = self.box, self.override.copy()
        x0, y0, x1, y1 = new
        inside = self.override[y0:y1, x0:x1].copy()
        self.override[:] = AUTO
        self.override[y0:y1, x0:x1] = inside
        self.box = new
        self._auto = None
        self._push(
            {"kind": "box", "old": (old_box, old_ov), "new": (new, self.override.copy())}
        )
        return True

    def box_slices(self):
        x0, y0, x1, y1 = self.box
        return slice(y0, y1), slice(x0, x1)

    # ------------------------------------------------------------------ 자동 칠
    def set_auto(
        self, threshold=None, min_piece=None, fill_holes=None, percent=None, bg_remove=None
    ) -> None:
        """threshold = 문턱 숫자를 그대로 씀(percent 끔), percent = 비율(%)로 박스마다 문턱 계산."""
        if bg_remove is not None:
            self.bg_remove = bool(bg_remove)
        if threshold is not None:
            self.threshold = int(max(0, min(256, threshold)))  # 256 = 아무것도 안 칠함
            self.percent = None
        if percent is not None:
            self.percent = float(max(0.0, min(100.0, percent)))
        if min_piece is not None:
            self.min_piece = int(max(0, min_piece))
        if fill_holes is not None:
            self.fill_holes = bool(fill_holes)
        self._auto = None

    def auto_mask(self) -> np.ndarray | None:
        """박스 크기 bool: 밝기 ≥ 문턱 (+ 작은 조각 빼기, 구멍 채우기). 비율(%)이면 지금 박스로 문턱을 다시 계산."""
        if self.box is None:
            self.levels = None
            return None
        if self._auto is None:
            ys, xs = self.box_slices()
            g = self.gray[ys, xs]
            vb = None if self.valid is None else self.valid[ys, xs]
            if self.percent is not None:
                self.threshold, f, p = threshold_from_percent(g, self.percent, vb)
                self.levels = (f, p)
            else:
                self.levels = box_levels(g, vb)
            if (
                self.fixed_auto is not None and self.fixed_auto.shape == g.shape
            ):  # 대표 칠(자세 투표)
                m = self.fixed_auto.copy()
                self._removed = None
            elif (
                self.ridge_pct is not None
                and self.chisel_dist is not None
                and self.chisel_along is not None
                and self.chisel_dist.shape == g.shape
            ):
                cor = self.corridor_px if self.corridor_px is not None else 1e9
                side = (
                    self.chisel_side
                    if (
                        self.chisel_side is not None
                        and self.chisel_side.shape == g.shape
                        and self.corridor_px is not None
                    )
                    else None
                )
                m, f, pk, rl = ridge_rule_mask(
                    g,
                    self.chisel_dist,
                    self.chisel_along,
                    self.ridge_pct,
                    self.ridge_gate,
                    cor,
                    self.touch_px,
                    vb,
                    side=side,
                    face=self.face_px if side is not None else None,
                )
                self.levels = (f, pk)
                self.threshold = int(round(f + self.ridge_gate * (pk - f)))
                sel = self.chisel_dist <= RIDGE_NEAR_PX
                self.ridge_range = (
                    (float(rl[sel].min()), float(rl[sel].max())) if sel.any() else None
                )
                self._removed = None
            else:
                m0 = g >= self.threshold
                if vb is not None:
                    m0 &= vb
                m = m0
                if (
                    self.bg_remove
                    and self.consensus is not None
                    and self.consensus.shape == g.shape
                ):
                    m = remove_background_blobs(g, self.consensus, m)
                self._removed = m0 & ~m
                if (
                    self.corridor_px is not None
                    and self.chisel_dist is not None
                    and self.chisel_dist.shape == g.shape
                ):
                    m = corridor_keep(m, self.chisel_dist, self.corridor_px, self.touch_px)
            m = remove_small(m, self.min_piece)
            if self.fill_holes:
                m = fill_holes(m)
            self._auto = m
        return self._auto

    def removed_mask(self) -> np.ndarray | None:
        """박스 크기 bool: 배경으로 보고 뺀 칸 중 지금 최종 칠이 아닌 곳(화면에 따로 보여 줌, 세지 않음)."""
        if self.box is None:
            return None
        self.auto_mask()
        if self._removed is None:
            return None
        return self._removed & ~self.mask()

    def removed_count(self) -> int:
        r = self.removed_mask()
        return 0 if r is None else int(np.count_nonzero(r))

    def saturated(self) -> bool:
        if self.box is None:
            return False
        self.auto_mask()
        return self.levels is not None and self.levels[1] >= 255.0

    # ------------------------------------------------------------------ 최종 칠·면적
    def mask(self) -> np.ndarray | None:
        """박스 크기 bool: 최종 칠 = (자동 & 지우지 않음) | 칠함."""
        a = self.auto_mask()
        if a is None:
            return None
        ys, xs = self.box_slices()
        ov = self.override[ys, xs]
        return (a & (ov != ERASE)) | (ov == PAINT)

    def mask_rect(self, rect) -> np.ndarray:
        """사진 좌표 사각형(박스 안) 부분의 최종 칠(화면을 조금만 다시 그릴 때)."""
        x0, y0, x1, y1 = rect
        bx0, by0 = self.box[0], self.box[1]
        a = self.auto_mask()[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0]
        ov = self.override[y0:y1, x0:x1]
        return (a & (ov != ERASE)) | (ov == PAINT)

    def full_mask(self) -> np.ndarray:
        out = np.zeros((self.h, self.w), bool)
        m = self.mask()
        if m is not None:
            ys, xs = self.box_slices()
            out[ys, xs] = m
        return out

    def pixel_count(self) -> int:
        m = self.mask()
        return 0 if m is None else int(np.count_nonzero(m))

    def area_um2(self, px: int | None = None) -> float:
        px = self.pixel_count() if px is None else px
        return float(px) * self.um_per_px * self.um_per_px

    def edit_counts(self) -> tuple[int, int]:
        """(손으로 더 칠한 px, 손으로 지운 px) — 자동 칠과 다른 곳만."""
        a = self.auto_mask()
        if a is None:
            return 0, 0
        ys, xs = self.box_slices()
        ov = self.override[ys, xs]
        return int(np.count_nonzero((ov == PAINT) & ~a)), int(
            np.count_nonzero((ov == ERASE) & a)
        )

    # ------------------------------------------------------------------ 붓
    def begin_stroke(self) -> bool:
        if self.box is None:
            return False
        ys, xs = self.box_slices()
        self._stroke = {"before": self.override[ys, xs].copy(), "rect": None}
        return True

    def stroke_to(self, p0, p1, diameter: int, value: int):
        """p0 → p1(사진 픽셀 정수 좌표) 선을 따라 붓 원을 찍음. 박스 밖은 잘림. 바뀐 사각형(x0,y0,x1,y1) 또는 None."""
        if self.box is None or value not in (PAINT, ERASE):
            return None
        if self._stroke is None:
            self.begin_stroke()
        r = radius_of(diameter)
        d = disk(r)
        bx0, by0, bx1, by1 = self.box
        (ax, ay), (bx, by) = (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1]))
        n = max(abs(bx - ax), abs(by - ay))
        step = max(1, r // 2)
        k = int(math.ceil(n / step)) if n > 0 else 0
        rect = None
        for i in range(k + 1):
            t = i / k if k else 0.0
            cx, cy = int(round(ax + (bx - ax) * t)), int(round(ay + (by - ay) * t))
            sx0, sy0 = cx - r, cy - r
            x0, y0 = max(sx0, bx0), max(sy0, by0)
            x1, y1 = min(cx + r + 1, bx1), min(cy + r + 1, by1)
            if x0 >= x1 or y0 >= y1:
                continue
            sub = d[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
            region = self.override[y0:y1, x0:x1]
            region[sub] = value
            rect = (
                (x0, y0, x1, y1)
                if rect is None
                else (min(rect[0], x0), min(rect[1], y0), max(rect[2], x1), max(rect[3], y1))
            )
        if rect is not None:
            s = self._stroke["rect"]
            self._stroke["rect"] = (
                rect
                if s is None
                else (
                    min(s[0], rect[0]),
                    min(s[1], rect[1]),
                    max(s[2], rect[2]),
                    max(s[3], rect[3]),
                )
            )
        return rect

    def end_stroke(self) -> bool:
        """한 번 끌기 = 되돌리기 한 칸."""
        s, self._stroke = self._stroke, None
        if s is None or s["rect"] is None:
            return False
        x0, y0, x1, y1 = s["rect"]
        bx0, by0 = self.box[0], self.box[1]
        old = s["before"][y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0].copy()
        new = self.override[y0:y1, x0:x1].copy()
        if np.array_equal(old, new):
            return False
        self._push({"kind": "patch", "rect": (x0, y0, x1, y1), "old": old, "new": new})
        return True

    def clear_edits(self) -> bool:
        """손 고침 모두 지우기(자동 칠만 남음). 되돌리기 가능."""
        if self.box is None:
            return False
        ys, xs = self.box_slices()
        old = self.override[ys, xs].copy()
        if not old.any():
            return False
        self.override[ys, xs] = AUTO
        x0, y0, x1, y1 = self.box
        self._push(
            {
                "kind": "patch",
                "rect": (x0, y0, x1, y1),
                "old": old,
                "new": self.override[ys, xs].copy(),
            }
        )
        return True

    def erase_all(self) -> bool:
        """박스 안 칠을 모두 지움(자동 칠까지) → 처음부터 손으로 칠하기. 되돌리기 가능. %·폭을 바꿔도 지운 채로 남음."""
        if self.box is None:
            return False
        ys, xs = self.box_slices()
        old = self.override[ys, xs].copy()
        if np.all(old == ERASE):
            return False
        self.override[ys, xs] = ERASE
        x0, y0, x1, y1 = self.box
        self._push(
            {
                "kind": "patch",
                "rect": (x0, y0, x1, y1),
                "old": old,
                "new": self.override[ys, xs].copy(),
            }
        )
        return True

    # ------------------------------------------------------------------ 되돌리기
    def _push(self, e: dict) -> None:
        self._undo.append(e)
        self._redo.clear()
        if len(self._undo) > UNDO_LIMIT:
            del self._undo[0]

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def _apply(self, e: dict, which: str):
        if e["kind"] == "patch":
            x0, y0, x1, y1 = e["rect"]
            self.override[y0:y1, x0:x1] = e[which]
            return e["rect"]
        box, ov = e[which]
        self.box = box
        self.override[:] = ov
        self._auto = None
        return "all"

    def undo(self):
        """되돌린 사각형, 'all'(박스 바뀜), 또는 None."""
        if not self._undo:
            return None
        e = self._undo.pop()
        self._redo.append(e)
        return self._apply(e, "old")

    def redo(self):
        if not self._redo:
            return None
        e = self._redo.pop()
        self._undo.append(e)
        return self._apply(e, "new")

    # ------------------------------------------------------------------ 저장·불러오기
    def overlay_crop(self, margin: int = 40) -> np.ndarray:
        """보고용 그림: 박스 둘레 margin px까지 자른 원본 + 칠(빨강 55%) + 박스 선(하늘색) + 면적 글(영문)."""
        x0, y0, x1, y1 = self.box
        X0, Y0, X1, Y1 = (
            max(0, x0 - margin),
            max(0, y0 - margin),
            min(self.w, x1 + margin),
            min(self.h, y1 + margin),
        )
        img = (
            self.image if self.image.ndim == 3 else cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)
        )
        crop = img[Y0:Y1, X0:X1].astype(np.float32)
        m = self.full_mask()[Y0:Y1, X0:X1]
        crop[m] = crop[m] * 0.45 + np.array([40, 40, 255], np.float32) * 0.55
        out = np.clip(crop, 0, 255).astype(np.uint8)
        cv2.rectangle(out, (x0 - X0 - 1, y0 - Y0 - 1), (x1 - X0, y1 - Y0), (255, 210, 60), 1)
        px = self.pixel_count()
        txt = f"{self.area_um2(px):,.0f} um^2  ({px:,} px x {self.um_per_px:g}^2 um^2)"
        cv2.putText(out, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(
            out, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
        )
        return out

    def info(self) -> dict:
        px = self.pixel_count()
        added, erased = self.edit_counts()
        return {
            "앱 버전": APP_VERSION,
            "저장 시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "사진": self.path,
            "사진 크기(가로, 세로)": [self.w, self.h],
            "박스(x0, y0, x1, y1; 끝 미포함)": list(self.box) if self.box else None,
            "밝기": GRAY_RULE,
            "문턱 비율(%)": self.percent,
            "보통 밝기(박스 중앙값)": None if self.levels is None else self.levels[0],
            "가장 밝은 곳(박스 상위 0.1%)": None if self.levels is None else self.levels[1],
            "문턱(밝기 ≥)": self.threshold,
            "작은 조각 빼기(px 미만)": self.min_piece,
            "구멍 채우기": self.fill_holes,
            "배경 빼기(자세 비교)": bool(self.bg_remove and self.consensus is not None),
            "배경으로 뺀 px": self.removed_count(),
            "치즐 둘레만(±px)": None if self.chisel_dist is None else self.corridor_px,
            "띠 밝기 규칙(%)": self.ridge_pct if self.chisel_along is not None else None,
            "날 아래쪽(공구 면) 폭(px)": self.face_px
            if (self.chisel_side is not None and self.corridor_px is not None)
            else None,
            "띠 밝기 규칙 박스 하한(%)": None
            if self.ridge_pct is None
            else self.ridge_gate * 100,
            "대표 칠(자세 투표)": self.fixed_auto is not None,
            "µm/px": self.um_per_px,
            "픽셀 수": px,
            "면적(µm²)": round(self.area_um2(px), 3),
            "면적(mm²)": round(self.area_um2(px) / 1e6, 6),
            "손으로 더 칠한 px": added,
            "손으로 지운 px": erased,
            "계산": "면적 = 픽셀 수 × (µm/px)²",
        }

    def save(self, out_root, log: bool = True, name: str | None = None) -> Path:
        """결과 폴더(시각_사진이름)에 결과.json·마스크.png(세는 칠 그대로)·손칠.png(다시 열기용)·겹친그림.png,
        out_root/면적기록.csv에 한 줄. 저장 뒤 마스크.png를 다시 읽어 픽셀 수가 같은지 확인(다르면 오류)."""
        if self.box is None:
            raise ValueError("박스를 먼저 정하세요")
        out_root = Path(out_root)
        now = datetime.now()
        base = f"{now:%Y%m%d_%H%M%S}_{name or Path(self.path).stem or '사진'}"
        d, k = out_root / base, 2
        while d.exists():
            d, k = out_root / f"{base}_{k}", k + 1
        d.mkdir(parents=True)
        info = self.info()
        full = self.full_mask()
        write_png(d / "마스크.png", full.astype(np.uint8) * 255)
        ov = np.zeros(self.override.shape, np.uint8)
        ov[self.override == PAINT] = 255
        ov[self.override == ERASE] = 128
        write_png(d / "손칠.png", ov)
        write_png(d / "겹친그림.png", self.overlay_crop())
        back = read_image(d / "마스크.png")
        if int(np.count_nonzero(back > 127)) != info["픽셀 수"]:
            raise OSError("저장한 마스크의 픽셀 수가 화면과 다릅니다. 다시 저장하세요.")
        (d / "결과.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not log:
            return d
        log = out_root / "면적기록.csv"
        new = not log.exists()
        with open(log, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(
                    [
                        "저장 시각",
                        "사진 파일",
                        "사진 폴더",
                        "면적(µm²)",
                        "면적(mm²)",
                        "픽셀 수",
                        "µm/px",
                        "문턱 비율(%)",
                        "문턱(밝기 ≥)",
                        "작은 조각 빼기(px)",
                        "구멍 채우기",
                        "박스(x0 y0 x1 y1)",
                        "손으로 더 칠한 px",
                        "손으로 지운 px",
                        "결과 폴더",
                    ]
                )
            p = Path(self.path)
            w.writerow(
                [
                    info["저장 시각"],
                    p.name,
                    str(p.parent),
                    f"{info['면적(µm²)']:.3f}",
                    f"{info['면적(mm²)']:.6f}",
                    info["픽셀 수"],
                    f"{self.um_per_px:g}",
                    "" if self.percent is None else f"{self.percent:g}",
                    self.threshold,
                    self.min_piece,
                    self.fill_holes,
                    " ".join(map(str, self.box)),
                    info["손으로 더 칠한 px"],
                    info["손으로 지운 px"],
                    d.name,
                ]
            )
        return d

    @classmethod
    def load_result(cls, result_dir, image: np.ndarray | None = None) -> tuple["PaintDoc", str]:
        """저장한 결과 폴더를 다시 열어 이어서 고치기. (문서, 알림 글) — 알림 = 픽셀 수가 저장 때와 다르면 그 이유."""
        result_dir = Path(result_dir)
        info = json.loads((result_dir / "결과.json").read_text(encoding="utf-8"))
        path = info["사진"]
        if image is None:
            image = read_image(path)
        doc = cls(image, path, info["µm/px"])
        if [doc.w, doc.h] != list(info["사진 크기(가로, 세로)"]):
            raise ValueError("사진 크기가 저장할 때와 다릅니다(다른 사진)")
        doc.box = tuple(int(v) for v in info["박스(x0, y0, x1, y1; 끝 미포함)"])
        pct = info.get("문턱 비율(%)")
        if pct is None:
            doc.set_auto(
                threshold=info["문턱(밝기 ≥)"],
                min_piece=info["작은 조각 빼기(px 미만)"],
                fill_holes=info["구멍 채우기"],
            )
        else:
            doc.set_auto(
                percent=pct,
                min_piece=info["작은 조각 빼기(px 미만)"],
                fill_holes=info["구멍 채우기"],
            )
        ov = read_image(result_dir / "손칠.png")
        doc.override[ov > 191] = PAINT
        doc.override[(ov > 63) & (ov <= 191)] = ERASE
        note = ""
        if doc.pixel_count() != info["픽셀 수"]:
            note = f"다시 계산한 픽셀 수 {doc.pixel_count():,}가 저장 때 {info['픽셀 수']:,}와 다릅니다(사진 파일이 바뀌었을 수 있음)."
        return doc, note
