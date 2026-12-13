"""Render the Korean analysis from the released results and local diagnostic tables."""

import argparse
import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont as ReadFont
from plots import heat
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
assets = Path(os.environ.get("FONT_DIR", Path(os.environ.get("W", ".")) / "assets"))
fonts = Path("/usr/share/fonts/truetype/dejavu")
W, H = A4
L = 42
R = W - L
B = R - L
INK = "#152D3E"
BODY = "#273B49"
GRAY = "#546674"
LIGHT = "#D7E0E5"
FAINT = "#F2F6F7"
TEAL = "#00756B"
SOFT = "#E9F6F2"
ORANGE = "#AD4126"
BLUE = "#245CA1"
REDPALE = "#FFF1EB"
WHITE = "#FFFFFF"
REF = "https://github.com/JYS1025/MambaLoop-ViT/blob/main/"
GQA = "https://cs.stanford.edu/people/dorarad/gqa/download.html"
CMAP = {}
for k, f in [
    ("K", assets / "NanumGothic-Regular.ttf"),
    ("KB", assets / "NanumGothic-Bold.ttf"),
    ("D", fonts / "DejaVuSans.ttf"),
    ("DB", fonts / "DejaVuSans-Bold.ttf"),
]:
    pdfmetrics.registerFont(TTFont(k, str(f)))
    CMAP[k] = ReadFont(str(f)).getBestCmap()


def val(x, n=2, signed=False):
    return format(float(x), ("+" if signed else "") + "." + str(n) + "f").replace("-", "−")


def signed(x, n=2):
    return val(x, n, True)


def wtext(s, font, size):
    return pdfmetrics.stringWidth(s, font, size)


def txt(x, y, s, sz=10.8, col=BODY, font="K", align="left", maxw=None, url=None):
    s = str(s)
    if font in ["K", "KB"]:
        s = s.replace("−", "-")
    missing = "".join(sorted({z for z in s if ord(z) not in CMAP[font]}))
    assert not missing, (page, missing, font, s)
    width = wtext(s, font, sz)
    xx = x if align == "left" else x - width if align == "right" else x - width * 0.5
    if (maxw is not None and width > maxw + 0.2) or xx < 10 or xx + width > W - 10:
        issues.append((page, round(y), round(width, 2), maxw, s))
    c.setFillColor(colors.HexColor(col))
    c.setFont(font, sz)
    c.drawString(xx, H - y, s)
    if url:
        c.linkURL(url, (xx, H - y - 2, xx + width, H - y + sz + 1), relative=0, thickness=0)
    return width


def lines(y, s, sz=10.9, col=BODY, x=L, width=B, lh=18.0, font="K"):
    if isinstance(s, str):
        s = s.split("\n")
    for j, line_ in enumerate(s):
        txt(x, y + j * lh, line_, sz, col, font, maxw=width)
    return y + len(s) * lh


def rect(x, y, w, h, col):
    c.setFillColor(colors.HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def dot(x, y, r, color):
    c.setFillColor(colors.HexColor(color))
    c.circle(x, H - y, r, stroke=0, fill=1)


def rule(x, x1, y, col=LIGHT, size=0.75, y1=None, dashes=None):
    c.saveState()
    c.setLineWidth(size)
    c.setStrokeColor(colors.HexColor(col))
    if dashes:
        c.setDash(dashes)
    c.line(x, H - y, x1, H - (y if y1 is None else y1))
    c.restoreState()


def head(no, section, title, lead):
    global page
    page = no
    c.bookmarkPage(str(no))
    c.addOutlineEntry(title, str(no), level=0)
    txt(L, 32, "MambaLoop-ViT", 9.6, INK, "DB", url=REF + "README.md")
    txt(L + 99, 32, "/    Qwen3.5-2B    /    GQA", 8.9, GRAY, "D")
    txt(R, 32, "DEC 2026      VISUAL FEEDBACK", 8.4, GRAY, "D", "right")
    rule(L, R, 44, INK, 1.15)
    txt(L, 70, f"{no:02d}", 10, TEAL, "DB")
    txt(L + 23, 70, section, 10.2, TEAL, "KB")
    txt(L, 102, title, 22.3, INK, "KB", maxw=B)
    lines(128, lead, 11.25, BODY, lh=18)


def endnote(item, url=None):
    rule(L, R, 789)
    txt(L, 808, item, 8.7, TEAL if url else GRAY, "K", maxw=B - 58, url=url)
    txt(R, 808, f"{page}   /   {page_count}", 8.8, GRAY, "DB", "right")
    c.showPage()


def title(y, name, note=""):
    a = txt(L, y, name, 13, INK, "KB")
    if note:
        txt(R, y, note, 9, GRAY, "K", "right", B - a - 10)


def panel(y, title_, body, h=83):
    rect(L, y, B, h, SOFT)
    rect(L, y, 2.6, h, TEAL)
    txt(L + 14, y + 22, title_, 11.75, TEAL, "KB", maxw=B - 27)
    lines(y + 42, body, 10.35, BODY, L + 14, B - 27, 16.5)


def matrix(y, columns, rows, widths, number_columns=(), height=27, emphasize=(), marks=None, sz=10.15):
    marks = marks or {}
    assert len(columns) == len(widths)
    scale = B / sum(widths)
    offsets = [L]
    for width in widths:
        offsets.append(offsets[-1] + width * scale)
    rect(L, y, B, 24, FAINT)
    for i, row in enumerate([columns] + rows):
        assert len(row) == len(columns)
        top = y if i == 0 else y + 24 + height * (i - 1)
        rh = 24 if not i else height
        if i > 0 and i - 1 in emphasize:
            rect(L, top, B, rh, SOFT)
        for j, v in enumerate(row):
            numeric = j in number_columns
            font = "KB" if i == 0 else "D" if numeric else "K"
            x = offsets[j + 1] - 7 if numeric else offsets[j] + 7
            col = GRAY if i == 0 else marks.get((i - 1, j), INK)
            size = 9.25 if i == 0 else sz
            txt(
                x,
                top + rh * 0.5 + size * 0.35,
                v,
                size,
                col,
                font,
                "right" if numeric else "left",
                offsets[j + 1] - offsets[j] - 14,
            )
        if i:
            rule(L, R, top + rh, LIGHT, 0.5)
    return y + 24 + len(rows) * height


def read(path):
    return json.loads((data / path).read_text())


def summary(part):
    return read(part + "/summary.json")


def ci(bounds, n=2):
    return "[" + signed(bounds[0], n) + ", " + signed(bounds[1], n) + "]"


def overview():
    h = summary("heldout")
    extra = summary("independent")
    assert all(x["by_model"]["loop"]["correct"] - x["by_model"]["direct"]["correct"] == 2 for x in (h, extra))
    head(
        1,
        "주 실험의 결론",
        "두 평가 모두 8천 문항에서 두 문항 차이",
        [
            "시각 블록을 두 번 실행한 Loop가 한 번만 실행한 Direct보다 두 평가에서 각각 두 문항을 더 맞혔다.",
            "두 차이 모두 95% 신뢰구간에 0이 포함됐다. 반복이 정답률을 높인다고 결론짓기에는 근거가 약하다.",
        ],
    )
    title(187, "GQA의 별도 평가 두 세트", "보정 모듈 시드 42, 각 8,000문항")
    rows = []
    for key, name in (
        ("base", "Base  ·  기존 K=1"),
        ("direct", "Direct  ·  출구 보정"),
        ("loop", "Loop  ·  입력 보정 후 재실행"),
    ):
        row = [name]
        for m in (h, extra):
            v = m["by_model"][key]
            row.extend([f"{v['correct']:,}", val(v["accuracy_pct"], 4) + "%"])
        rows.append(row)
    matrix(
        204,
        ["방법", "test-dev 정답", "정답률", "새 이미지 정답", "정답률"],
        rows,
        [166, 94, 78, 96, 77],
        (1, 2, 3, 4),
        emphasize=(2,),
        sz=10.0,
    )
    lines(
        332,
        [
            "test-dev는 이전 평가에 등장한 386장에 대한 새 질문들이다. 새 이미지 평가에는 이번 프로젝트에서",
            "쓰지 않은 검증 이미지 8,000장을 골라 한 장에 한 질문씩 사용했다. 두 세트의 결과는 따로 해석한다.",
        ],
        10.4,
    )
    title(391, "Loop가 바꾼 정답", "양수이면 Loop가 유리, 차이는 %p")
    rows = []
    for label, m in [("test-dev", h), ("새 이미지", extra)]:
        for key, ref in (("base", "Base"), ("direct", "Direct")):
            detail = m["comparisons"]["loop_minus_" + key]
            acc = detail["accuracy_pp"]
            rows.append(
                [
                    label,
                    ref,
                    str(detail["gains"]),
                    str(detail["losses"]),
                    signed(acc["estimate"], 4),
                    ci(acc["ci95"], 4),
                ]
            )
    matrix(
        409,
        ["평가", "비교 기준", "얻음", "잃음", "순차이", "95% 신뢰구간"],
        rows,
        [92, 93, 52, 54, 83, 137],
        (2, 3, 4, 5),
        height=25,
        emphasize=(1, 3),
        sz=9.65,
    )
    lines(
        561,
        [
            "질문 단위로 정답 여부를 짝지었다. 같은 이미지의 질문을 함께 묶어 5,000번 재표집했다. 두 주요 비교를",
            "함께 고려한 97.5% 구간도 모두 0을 포함한다. 이 구간은 같은 가중치에서 평가 표본만 바꾼 불확실성이다.",
        ],
        10.2,
    )
    panel(
        619,
        "추가 학습을 한다면 한 번만 실행하는 Direct를 권한다.",
        [
            "Direct는 Loop와 학습량과 파라미터 수가 같다. 두 평가 모두 정답 손실은 Direct가 더 낮았고,",
            "시각 인코딩 중앙값은 Direct 47.7ms, Loop 63.0ms였다. 추가 학습 비용 없이 쓸 기준은 Base다.",
            "추가 연산을 정당화할 정도의 정답률 이득은 확인하지 못했다.",
        ],
        98,
    )
    lines(
        746,
        ["2~3쪽은 설계와 학습, 4쪽은 재현성과 비교군, 5~8쪽은 공간 정보와 개입, 9쪽은 계산 비용을 다룬다."],
        9.5,
        GRAY,
    )
    endnote("원본 수치   /   heldout/summary.json 과 independent/summary.json     ·     GQA 부분집합의 결과")


def concept():
    head(
        2,
        "진단과 설계",
        "반복의 출발점을 바꿨다",
        [
            "첫 번째 출력 H를 그대로 같은 블록에 재입력하면, 블록이 사전학습 때 보던 입력 X와 달라진다.",
            "새 방식은 X를 보존하고 H와 질문에서 얻은 작은 보정만 X에 더한 뒤 같은 블록을 다시 실행한다.",
        ],
    )
    title(184, "기존 실험의 단서", "동일한 설정 안에서만 비교")
    matrix(
        201,
        ["실험과 평가 표본", "한 번 실행", "반복", "차이"],
        [
            ["학습 전, 검증 1,000문항", "61.0%", "K=3   38.4%", "−22.6 pp"],
            ["Attention LoRA 100K, 과거 test-dev 2,000문항", "60.85%", "K=3   58.80%", "−2.05 pp"],
            ["PiSSA 100K, 검증 1,000문항", "69.3%", "K=2   68.3%", "−1.0 pp"],
        ],
        [242, 82, 98, 89],
        (1, 2, 3),
        sz=10,
    )
    lines(
        331,
        [
            "위 두 줄은 12~15번, 마지막 줄은 12~19번을 공유했다. K=1 출력에 맞춘 릿지 회귀로 학습 전",
            "K=3 정답률은 57.6%로 회복됐다. 이미 학습한 K=3에서는 67.1%가 67.4%로 바뀌는 데 그쳤다.",
            "입력 분포 변화가 초기 손실의 한 원인으로 보인다. 훈련을 마친 뒤의 차이는 이것만으로 설명하기 어렵다.",
        ],
        10.3,
    )
    title(412, "이번 실험의 세 경로", "같은 100K PiSSA 기준 모델에서 출발")
    rect(L, 430, B, 74, FAINT)
    txt(L + 12, 451, "H = F(X)", 12.5, INK, "DB")
    txt(L + 102, 451, "F는 12~19번 블록 전체다. X는 첫 실행 직전의 시각 토큰이다.", 10.4)
    txt(L + 12, 474, "R = 0.2 × sigmoid(g) × tanh(d)", 11.3, TEAL, "DB")
    txt(L + 12, 492, "질문 단어를 참조한 각 패치는 게이트의 로짓 g와 채널별 방향 d를 만든다.", 9.8)
    matrix(
        520,
        ["모델", "20번 블록에 보내는 상태", "F 실행", "새 학습 파라미터"],
        [
            ["Base", "H", "1", "0"],
            ["Direct", "H + rms(H) × R", "1", "738,817"],
            ["Loop", "F(X + rms(X) × R)", "2", "738,817"],
        ],
        [82, 199, 78, 152],
        (2, 3),
        emphasize=(2,),
    )
    lines(
        649,
        [
            "rms는 패치별 채널 제곱평균의 제곱근이다. 입력에 더하는 보정의 길이는 각 패치 길이의 20% 이하다.",
            "방향 출력층을 0으로 초기화해 학습 전 FP32 시각 특징이 세 경로에서 정확히 같음을 확인했다.",
        ],
        10.45,
    )
    panel(
        693,
        "첫 실행 뒤 어느 위치를 바꾸는지가 비교 대상이다.",
        [
            "Loop는 가중치와 위치 정보를 재사용한다. Direct와의 차이에는 반복 외에 보정이 들어가는 위치도",
            "포함된다. 이 구조에는 별도 공간 Mamba 모듈이나 깊이별 메모리를 넣지 않았다.",
        ],
        77,
    )
    endnote(
        "과거 실험 분석   /   loop_mechanism_ko.pdf     ·     현재 구현   /   experiments/feedback/encoder.py"
    )


def training_plot(dev):
    left, right = L + 50, R - 12
    base, top = 386, 237

    def tx(v):
        return left + (right - left) * v / 32000

    def ty(v):
        return base - (base - top) * (v - 0.466) / 0.006

    for v in (0.466, 0.468, 0.470, 0.472):
        y = ty(v)
        rule(left, right, y)
        txt(left - 9, y + 3, val(v, 3), 8.9, GRAY, "D", "right")
    for step in (0, 2000, 8000, 16000, 24000, 32000):
        txt(
            tx(step),
            base + 17,
            str(step // 1000) + "K" if step else "0",
            9,
            TEAL if step == 24000 else GRAY,
            "DB" if step == 24000 else "D",
            "center",
        )
    rule(tx(24000), tx(24000), top, TEAL, 0.65, y1=base, dashes=(2, 2))
    for i, (name, label, color) in enumerate(
        [("base", "Base", GRAY), ("direct", "Direct", ORANGE), ("loop", "Loop", TEAL)]
    ):
        x = L + 50 + 98 * i
        rule(x, x + 17, 213, color, 1.7, dashes=(3, 2) if i == 0 else None)
        txt(x + 23, 216, label, 9.35, color, "DB")
        coords = [
            (tx(int(t)), ty(v[name])) for t, v in sorted(dev["losses"].items(), key=lambda kv: int(kv[0]))
        ]
        for a, b in pairwise(coords):
            rule(a[0], b[0], a[1], color, 1.8, y1=b[1], dashes=(3, 2) if i == 0 else None)
        if i:
            for xx, yy in coords:
                if i == 1:
                    rect(xx - 2.2, yy - 2.2, 4.4, 4.4, color)
                else:
                    dot(xx, yy, 2.55, color)
    txt(R - 8, 216, "공통 선택  24K", 9.9, TEAL, "KB", "right")


def development():
    d = summary("dev")
    assert d["selected"] == 24000
    head(
        3,
        "학습 및 선택",
        "두 경로를 같은 시점에서 비교했다",
        [
            "Base를 동결한 뒤 두 보정 모듈만 따로 학습했다. 처음 100K와 질문 ID가 겹치지 않는 GQA 학습 문항",
            "32,000개를 같은 순서로 한 번씩 보였다. 각 보정 모듈은 같은 초기값으로 시작했다.",
        ],
    )
    title(184, "검증 정답 토큰 손실", "문항별 NLL 평균이 낮을수록 좋음")
    training_plot(d)
    lines(
        431,
        [
            "각 시점에서 Direct와 Loop의 검증 손실을 평균했다. 다섯 시점 중 24K에서 이 값이 가장 낮았다.",
            "32K에서는 Direct만 조금 더 낮아졌다. 두 방법 간 점수 차이나 별도 평가 결과는 선택에 쓰지 않았다.",
        ],
        10.4,
    )
    title(491, "선택에 사용한 검증 1,000문항", "930장, 시드 42")
    rows = []
    for k, v in d["by_model"].items():
        row = [
            {"base": "Base", "direct": "Direct", "loop": "Loop"}[k],
            str(v["correct"]),
            val(v["accuracy_pct"], 1) + "%",
            val(v["nll"], 5),
        ]
        if k == "base":
            row.extend(["—", "—"])
        else:
            pair = d["comparisons"][k + "_minus_base"]
            row.extend([str(pair["gains"]), str(pair["losses"])])
        rows.append(row)
    matrix(
        508,
        ["모델", "정답 수", "정답률", "NLL", "새로 맞힘", "새로 틀림"],
        rows,
        [95, 71, 85, 94, 83, 83],
        (1, 2, 3, 4, 5),
        emphasize=(2,),
    )
    lines(
        638,
        [
            "새로 맞히거나 틀린 문항은 모두 Base 대비다. Loop를 Direct와 직접 비교하면 8개를 얻고 9개를 잃었다.",
            "이 검증셋에서 손실을 기준으로 시점을 정했으므로, 여기서 얻은 정답률 차이는 탐색 결과로만 해석한다.",
        ],
        10.35,
    )
    panel(
        689,
        "질문과 위치 감독을 두 경로에 동일하게 제공했다.",
        [
            "정답 교차엔트로피에 위치 손실을 가중치 0.05로 더했다. 선택한 24K 중 21,660문항에 유효한 영역이 있었다.",
            "추론 때는 이미지와 질문만 입력했다. 생성 시 정답과 위치 주석은 모델에 제공하지 않았다.",
        ],
        79,
    )
    endnote("검증 기록   /   dev/summary.json     ·     전체 학습 곡선   /   training.pdf")


def replication():
    head(
        4,
        "재현성과 대조군",
        "새 이미지에서 두 번 모두 두 문항 차이",
        [
            "두 번째 실행은 보정 모듈 초기화만 바꿨다. 학습 순서와 24,000문항 시점은 고정했다.",
            "두 실행 모두 새 이미지에서 정답 수는 근소하게 늘었지만, 같은 문항을 일관되게 고친 경우는 적었다.",
        ],
    )
    title(183, "초기값별 Loop와 Direct의 차이", "정답률 차이는 %p, NLL은 낮을수록 좋음")
    rows = []
    for name, role in [("test-dev", "heldout"), ("새 이미지", "independent")]:
        for n, prefix in [(42, ""), (43, "seed43/")]:
            result = summary(prefix + role)
            a = result["comparisons"]["loop_minus_direct"]
            acc = a["accuracy_pp"]
            models = result["by_model"]
            rows.append(
                [
                    name,
                    str(n),
                    val(models["direct"]["accuracy_pct"], 4),
                    val(models["loop"]["accuracy_pct"], 4),
                    signed(acc["estimate"], 4),
                    ci(acc["ci95"], 4),
                    signed(a["nll"]["estimate"], 5),
                ]
            )
    matrix(
        200,
        ["평가", "시드", "Direct %", "Loop %", "차이", "95% 신뢰구간", "NLL 차이"],
        rows,
        [69, 40, 67, 67, 62, 131, 75],
        (1, 2, 3, 4, 5, 6),
        height=24,
        sz=9.4,
    )
    lines(
        344,
        [
            "새 이미지에서 한 번이라도 정오가 갈린 209문항 중 Loop가 두 번 모두 맞힌 문항은 23개, Direct가",
            "두 번 모두 맞힌 문항은 26개였다. 12개는 판정이 뒤집혔고, 148개는 한 번만 정오가 갈렸다.",
            "test-dev에서 두 시드의 평균 정답률 차이는 -0.0125%p였다. 네 비교 모두 NLL은 Direct가 더 낮았다.",
        ],
        10.15,
    )
    title(421, "보정 위치까지 맞춘 한 번 실행 대조군", "Entry와 Loop, 시드 42")
    lines(
        446,
        [
            "Entry와 Loop 모두 X를 보정한 뒤 같은 F를 거친다. 보정에 쓸 추가 정보만 다르다. Entry는 여덟 블록",
            "앞의 3번 블록 출력을 쓴다. Loop는 X에서 여덟 블록을 더 거친 19번 블록의 출력 H를 사용한다.",
        ],
        10.15,
    )
    rows = []
    for name, role in [("검증", "dev"), ("test-dev", "heldout"), ("새 이미지", "independent")]:
        old = summary("entry/" + role)
        a = old["comparisons"]["loop_minus_entry"]
        pct = a["accuracy_pp"]
        rows.append(
            [
                name,
                val(old["entry"]["accuracy_pct"], 4),
                val(summary(role)["by_model"]["loop"]["accuracy_pct"], 4),
                signed(pct["estimate"], 4),
                ci(pct["ci95"], 4),
                signed(a["nll"]["estimate"], 5),
            ]
        )
    matrix(
        486,
        ["평가", "Entry %", "Loop %", "차이 (%p)", "95% 신뢰구간", "NLL 차이"],
        rows,
        [74, 78, 78, 72, 130, 79],
        (1, 2, 3, 4, 5),
        height=25,
        sz=9.5,
    )
    lines(
        611,
        [
            "Loop는 Entry보다 새 이미지에서 24문항을 더 맞혔지만 test-dev에서는 10문항을 덜 맞혔다.",
            "새 이미지의 97.5% 구간은 0~0.60%p다. Entry는 보조 실험이며 주 대조군은 Direct다.",
        ],
        10.3,
    )
    panel(
        661,
        "실행 복구와 불확실성",
        [
            "시드 43은 서버 중단 뒤 12,000문항 체크포인트에서 재개했다. 다시 계산한 48회의 업데이트에서",
            "기록된 손실과 기울기 크기 등이 일치했다. 중단 전 디코더 재사용 횟수 일부는 복구하지 못했다.",
            "두 시드는 같은 SFT 모델에서 출발했다. 모형 학습 전체의 변동성을 추정하는 데는 한계가 있다.",
        ],
        102,
    )
    endnote(
        "수치 기록   /   seed43/     ·     entry/     ·     by_type.csv     ·     같은 문항의 두 실행은 한 표본으로 처리"
    )


class HeatCanvas:
    def rect(self, *args):
        rect(*args)

    def line(self, x, y, u, v, col, width):
        rule(x, u, y, col, width, y1=v)


def diagnosis():
    d = summary("diagnostics")
    maps = read("diagnostics/maps.json")
    assert d["spatial_n"] == 902
    head(
        5,
        "공간 분석",
        "게이트가 찾은 위치와 최종 변화는 달랐다",
        [
            "검증 1,000문항 중 사용할 수 있는 위치 주석이 있는 902문항을 분석했다. 관련 영역은 질문 또는",
            "짧은 정답에 연결된 물체 상자다. 이 영역을 맞히는 일과 정답을 생성하는 일은 구분했다.",
        ],
    )
    cols = ["foreground", "direct_gate", "loop_gate", "direct_merged_change", "loop_merged_change"]
    maxval = float(np.percentile(np.concatenate([np.ravel(m[k]) for m in maps for k in cols[-2:]]), 99))
    for j, label in enumerate(["주석 영역", "Direct 게이트", "Loop 게이트", "Direct 변화", "Loop 변화"]):
        txt(L + 53 + 101 * j, 180, label, 9.6, INK, "KB", "center")
    for i, m in enumerate(maps):
        for j, k in enumerate(cols):
            heat(HeatCanvas(), L + 8 + 101 * j, 191 + 58 * i, 90, 53, np.array(m[k]), 1 if j < 3 else maxval)
    lines(
        443,
        [
            "주석이 유효한 첫 네 문항을 순서대로 그렸다. 진할수록 값이 크다. 앞 세 열의 범위는 0~1이다.",
            f"뒤 두 열은 Base 대비 병합 토큰의 상대 변화량이다. 두 열의 공통 99백분위({val(100 * maxval, 1)}%)에서 색을 포화시켰다.",
        ],
        9.35,
        GRAY,
        lh=15,
    )
    title(495, "관련 영역 평균에서 배경 평균을 뺀 값", "값이 클수록 변화가 관련 영역에 집중")
    rows = []
    for key, label, factor, prec in [
        ("gate", "게이트 값", 1, 3),
        ("rms", "입력 보정 크기 (%p)", 100, 2),
        ("merged_change", "병합 후 변화량 (%p)", 100, 2),
    ]:
        dv = d["loop_minus_direct"][key]
        rows.append(
            [
                label,
                val(d["direct"][key]["estimate"] * factor, prec),
                val(d["loop"][key]["estimate"] * factor, prec),
                signed(dv["estimate"] * factor, prec),
                ci([x * factor for x in dv["ci95"]], prec),
            ]
        )
    matrix(
        512,
        ["측정 위치", "Direct", "Loop", "Loop 차이", "차이의 95% 구간"],
        rows,
        [146, 64, 65, 89, 147],
        (1, 2, 3, 4),
        sz=9.65,
    )
    lines(
        644,
        [
            "Loop의 시각 특징은 병합 후에도 Base에서 평균 8.71% 이동했다. BF16으로 변환한 후에도 8.72%였다.",
            "따라서 정밀도 변환이 보정을 지웠다는 설명은 맞지 않는다. 변화가 큰 위치가 어디인지가 중요하다.",
        ],
        10.25,
    )
    panel(
        695,
        "질문이나 게이트 지도를 바꾸면 답변 손실도 달라졌나",
        [
            "Loop에 다른 질문을 주면 NLL은 0.00083, 게이트를 평균으로 바꾸면 0.00064, 180도 회전하면",
            "0.00055 높아졌다. 디코더에는 같은 질문을 줬다. 세 효과의 95% 구간은 모두 0을 포함했다.",
        ],
        75,
    )
    endnote("개입 및 공간 통계   /   diagnostics/summary.json     ·     원본 지도   /   spatial.pdf")


def readout():
    s = summary("readout")
    assert s["images"] == 6821 and s["train_used"] == 1926
    head(
        6,
        "인코더 출력 검사",
        "위치 정보는 한 번 보정할 때 더 잘 읽혔다",
        [
            "질문과 관련된 물체가 있는 위치를 최종 시각 토큰에서 선형 모형으로 찾아봤다. 언어 모델은 쓰지 않았다.",
            "두 초기값 모두 Direct의 위치 구분 점수가 Loop보다 높았다. 이 차이는 정답률 차이보다 뚜렷했다.",
        ],
    )
    title(184, "영역 구분 성능", "6,821장  ·  이미지별 soft AUC 평균")
    rows = [["Base", "공통", val(s["mean_auc"]["base"], 6), "—", ""]]
    for suffix in ["", "43"]:
        for arm in ("direct", "loop"):
            key = arm + suffix
            metric = s["paired_auc"][key + "_minus_base"]
            rows.append(
                [
                    arm.title(),
                    suffix or "42",
                    val(s["mean_auc"][key], 6),
                    signed(metric["estimate"], 6),
                    ci(metric["ci95"], 6),
                ]
            )
    matrix(
        201,
        ["모델", "시드", "평균 AUC", "Base 대비", "차이의 95% 신뢰구간"],
        rows,
        [86, 54, 93, 98, 180],
        (2, 3, 4),
        height=25,
        emphasize=(1, 3),
        sz=9.7,
    )
    lines(
        373,
        [
            "각 위치가 주석 상자 안에 포함되는 비율로 가중치를 정했다. 상자 안에서 뽑은 위치가 밖에서 뽑은",
            "위치보다 높은 점수를 얻을 확률을 계산한다. 같은 점수일 때는 절반을 주며, 무작위 순위는 0.5다.",
        ],
        10.25,
    )
    title(433, "Loop에서 Direct를 뺀 값", "단위는 AUC, 왼쪽이 Direct 우세")
    x0 = L + 109
    x1 = R - 75

    def cx(v):
        return x0 + (v + 0.006) * (x1 - x0) / 0.007

    for v in [-0.006, -0.004, -0.002, 0]:
        rule(cx(v), cx(v), 463, INK if v == 0 else LIGHT, 0.8, 520)
        txt(cx(v), 457, val(v, 3), 8.35, GRAY, "D", "center")
    for y, name, seed in [(479, "loop_minus_direct", "42"), (505, "loop43_minus_direct43", "43")]:
        a = s["paired_auc"][name]
        lower, upper = a["ci95"]
        txt(L, y + 3, "시드  " + seed, 10, INK, "KB")
        rule(cx(lower), cx(upper), y, TEAL, 2.1)
        for v in (lower, upper):
            rule(cx(v), cx(v), y - 4, TEAL, 1.1, y + 4)
        dot(cx(a["estimate"]), y, 3.7, TEAL)
        txt(R, y + 3, signed(a["estimate"], 6), 9.8, TEAL, "DB", "right")
    txt(L, 540, "가로선은 이미지 단위로 짝지은 95% 신뢰구간이다. 두 구간 모두 0보다 낮다.", 9.55, GRAY)
    title(579, "무엇을 측정했나")
    lines(
        603,
        [
            "24,000문항 학습에서 빠진 이미지 중 학습용 2,000장을 골랐고, 유효한 상자가 있는 1,926장을 썼다.",
            "각 모델의 병합 직후 2,048차원 토큰을 이미지별로 중심화하고 정규화했다. 각 모델에 같은 조건으로",
            "릿지 회귀를 따로 맞췄다. 새 이미지 8,000장 중 위치 주석이 유효한 6,821장에서 평가했다.",
        ],
        10.2,
    )
    panel(
        668,
        "위치 정보가 줄어든다는 해석의 범위",
        [
            "반복 후에도 Base에 비해 위치 정보가 유지되거나 소폭 늘었다. 다만 Direct가 얻은 이득은 대부분",
            "남지 않았다. 위치 주석은 질문이나 답에서 언급한 물체만 포함한다. 이 검사는 질문에 따른 표현을",
            "읽는 능력을 측정하므로, 질문 없이 이미지를 인식하는 성능이나 응답 정확도를 직접 뜻하지 않는다.",
        ],
        100,
    )
    endnote(
        "표본과 방법   /   readout/fit.csv     ·     readout/ranking.csv     ·     experiments/feedback/readout_plan.md"
    )


def transport():
    d = summary("transport")
    paths = d["by_seed"]
    head(
        7,
        "반복 구간의 작동 방식",
        "일부 패치만 바꾸면 어디까지 전달될까",
        [
            "같은 입력과 가중치에서 어텐션 또는 MLP가 잔차에 더하는 값을 첫 실행 때의 값으로 고정했다.",
            "두 성분을 모두 고정해도 입력 보정은 남는다. 반복 구간 뒤 네 블록과 병합기는 평소처럼 실행했다.",
        ],
    )
    title(180, "게이트 값 상위 25%의 패치만 보정했을 때", "나머지 75%에서 발생한 변화의 비중")
    stages = ["input", *(f"block{i}" for i in range(12, 20))]
    left, right = L + 36, R - 20
    high = max(v for r in paths.values() for v in r["off_support_energy"].values())
    ceiling = max(0.04, np.ceil(high * 25) * 0.04)
    for f in np.linspace(0, 1, 5):
        y = 335 - f * 109
        rule(left, right, y)
        txt(left - 7, y + 3, val(100 * f * ceiling, 0) + "%", 8.8, GRAY, "D", "right")
    ends = [val(100 * paths[k]["off_support_energy"]["block19"], 2) + "%" for k in ("42", "43")]
    txt(R, 208, "19번 블록에서 " + " / ".join(ends), 9.4, INK, "KB", "right")
    for index, (seed, color) in enumerate([("42", TEAL), ("43", BLUE)]):
        x = L + 40 + index * 92
        rule(x, x + 16, 205, color, 1.7, dashes=(4, 2) if index else None)
        txt(x + 23, 208, "시드 " + seed, 9.3, color, "KB")
        series = paths[seed]["off_support_energy"]
        coords = []
        for i, k in enumerate(stages):
            x = left + i * (right - left) / 8
            y = 335 - 109 * series[k] / ceiling
            coords.append((x, y))
            if not index:
                txt(x, 351, "입력" if not i else str(11 + i), 9, GRAY, "K", "center")
        for (x, y), (u, v) in pairwise(coords):
            rule(x, u, y, color, 1.8, y1=v, dashes=(4, 2) if index else None)
        for x, y in coords:
            dot(x, y, 2.15, color)
    lines(
        376,
        [
            "가로축은 보정한 입력과 각 블록의 출력이다. 세로축은 전체 변화량 제곱합에서 직접 보정하지 않은",
            "패치가 차지하는 비율이다. 반복 구간에서 어텐션을 고정하면 이 비율은 모든 블록에서 정확히 0이었다.",
        ],
        10.15,
        lh=17,
    )
    title(430, "전체 패치의 보정을 유지한 채 잔차만 고정했을 때", "개발 1,000문항")
    rows = []
    for seed in ("42", "43"):
        records = paths[seed]["by_path"]
        for key, label in [
            ("normal", "없음"),
            ("hold_attn", "어텐션"),
            ("hold_mlp", "MLP"),
            ("hold_both", "둘 다"),
        ]:
            r = records[key]
            after = r["stages"]["merger"]
            rows.append(
                [
                    seed,
                    label,
                    val(r["accuracy_pct"], 1),
                    val(r["nll"], 5),
                    signed(100 * after["gap"], 2),
                    val(after["auc"], 4),
                ]
            )
    matrix(
        444,
        ["시드", "고정 성분", "정답률 %", "NLL", "영역 차이 (%p)", "위치 AUC"],
        rows,
        [45, 85, 78, 80, 126, 97],
        (0, 2, 3, 4, 5),
        height=20,
        emphasize=(0, 4),
        sz=9.4,
    )
    lines(
        648,
        [
            f"마지막 두 열은 주석이 유효한 {d['spatial_questions']}문항에서 병합 토큰의 상대 변화량을 평가한다. 영역 차이는 관련 영역",
            "평균에서 배경 평균을 뺀 값이다. AUC가 높으면 관련 위치에서 변화가 더 큰 경우가 많다.",
        ],
        10.0,
        lh=16,
    )
    panel(
        690,
        "위치에 더 집중해도 정답률은 개선되지 않았다.",
        [
            "어텐션을 고정하면 두 시드에서 위치 AUC는 약 0.058 높아졌고 정답률은 각각 0.1, 0.2%p 낮아졌다.",
            "어텐션은 보정한 패치의 특징도 바꾼다. 이 결과만으로 공간적 확산이 오답의 원인이라고 할 수 없다.",
        ],
        80,
    )
    endnote(
        "탐색적 진단   /   transport/summary.json     ·     transport/answers.csv     ·     transport/spatial.csv"
    )


def exploration():
    views = summary("views_dev")
    scales = summary("scales_dev")
    gate = summary("exit_dev")
    assert views["chosen"] == "last35" and scales["chosen"] == "half"
    assert not views["improves_both"] and not scales["improves_both"] and not gate["qualifies"]
    head(
        8,
        "개발 단계의 개입",
        "세 가지 개입 모두 사전 기준을 넘지 못했다",
        [
            "세 변형은 모두 새 평가 결과를 보기 전에 검증 1,000문항에서 비교했다. 각각 사전에 정한 기준을",
            "통과하지 못해 별도 평가를 진행하지 않았다. 이 페이지의 모든 수치는 탐색 결과다.",
        ],
    )
    title(180, "Direct 대비 결과", "95% 구간은 개별 비교 기준")
    rows = []
    for key, rec in [("픽셀 재배치", views), ("두 해상도", scales), ("출구 게이트", gate)]:
        model = rec["by_model"]["guided"]
        delta = rec["guided_minus"]["direct"]
        rows.append(
            [
                key,
                val(model["accuracy_pct"], 1) + "%",
                val(model["nll"], 5),
                f"{delta['gains']} / {delta['losses']}",
                signed(delta["accuracy_pp"]["estimate"], 1),
                ci(delta["accuracy_pp"]["ci95"]),
            ]
        )
    matrix(
        196,
        ["변형", "정답률", "NLL", "얻음 / 잃음", "차이 (%p)", "95% 구간"],
        rows,
        [105, 66, 74, 85, 72, 109],
        (1, 2, 3, 4, 5),
        sz=9.8,
    )
    title(340, "1. 같은 픽셀에서 관심 영역을 더 촘촘히 읽기")
    lines(
        364,
        [
            "첫 실행의 게이트 지도로 패치의 표본 위치를 바꿨다. 0~19번 블록을 다시 사용했다. 입력 토큰 수는",
            "유지했다. 네 후보 중 검증 NLL이 가장 낮은 설정은 위치 배분 강도 0.35와 두 번째 출력만 쓰는 방식이다.",
            "중앙 확대 68.1%, 다른 질문으로 첫 지도를 만든 경우 69.1%보다 높았지만 Direct 70.3%에는 못 미쳤다.",
        ],
        10.1,
        lh=17,
    )
    title(439, "2. 원래 패치에 더 높은 해상도의 시각 정보 섞기")
    lines(
        463,
        [
            "가로와 세로를 두 배로 늘려 0~11번 블록을 다시 실행했다. 같은 위치끼리 묶어 원래 격자에 맞추고",
            "첫 게이트에 따라 섞었다. 고정 비율은 70.6%, 이미지 평균 게이트는 70.7%, 지도를 돌리면 70.3%였다.",
            "공간 게이트는 Direct보다 두 문항을 더 맞혔지만 손실도 높았다. 미세한 단서를 다시 본 효과는 불분명하다.",
        ],
        10.1,
        lh=17,
    )
    title(539, "3. 총 보정량을 유지하고 위치만 바꾸기")
    lines(
        562,
        [
            "반복 구간 출구에서 바뀐 값에 같은 게이트를 다시 곱했다. 패치와 채널 전체에 대한 변화량의 제곱합이",
            "같도록 조정했다. Loop에서 관련 영역과 배경의 변화량 차이는 0.97%p에서 4.51%p로 커졌다.",
            "증가량은 3.54%p였다. 95% 구간은 3.28~3.81%p다. 정답은 기존 Loop보다 한 개 얻고 여섯 개 잃었다.",
        ],
        10.1,
        lh=17,
    )
    panel(
        650,
        "관련된 위치를 찾는 능력과 답변 품질은 구별해야 한다.",
        [
            "위치 강조가 약해서 실패했다면 그 차이를 복구했을 때 답변도 개선될 것으로 예상할 수 있다.",
            "이 개입은 공간 차이를 키웠지만 정답률은 낮아졌다. 전달되는 정보의 내용과 실제 활용 방식은",
            "여전히 확인해야 한다. 세 변형 모두 평가 후 가장 높은 수치만 골라 주 결과를 대체하지 않았다.",
        ],
        100,
    )
    endnote("수치 원본   /   views_dev, scales_dev, exit_dev     ·     실험 규칙   /   experiments/feedback/")


def resources():
    perf = summary("cost")
    info = read("run/identity.json")
    steps = read("run/training_summary.json")
    assert info["parameters_per_arm"] == 738817 and perf["questions"] == 64
    head(
        9,
        "비용과 재현",
        "한 번 더 실행하는 비용",
        [
            "한 번에 한 문항을 처리하고 각 방법에서 이미지를 새로 인코딩했다. 입력 전처리는 제외했다.",
            "64문항에 대해 측정 순서를 바꾸고 GPU와 동기화했다. 생성 시간에는 시각 인코딩이 포함된다.",
        ],
    )
    title(184, "A100D-20C, 메모리 20 GiB", "시각 및 생성 시간은 중앙값")
    rows = []
    for i, k in enumerate(["base", "direct", "loop"]):
        m = perf["models"][k]
        rows.append(
            [
                ["Base", "Direct", "Loop"][i],
                str(24 if i < 2 else 32),
                val(m["vision_gflop"]["mean"], 1),
                val(m["vision_ms"]["median"], 1),
                val(m["generation_ms"]["median"], 1),
            ]
        )
    matrix(
        202,
        ["모델", "블록 호출", "평균 GFLOP", "시각 시간 (ms)", "생성 시간 (ms)"],
        rows,
        [80, 81, 104, 123, 123],
        (1, 2, 3, 4),
        emphasize=(2,),
    )
    lines(
        333,
        [
            "시각 연산량은 입력별로 추정한 뒤 평균했다. 선형층, 합성곱, 주의 연산의 행렬곱과 LoRA를 포함한다.",
            "정규화와 원소별 연산, 언어 모델은 제외했다. 시각 시간은 문항별 세 번 측정한 값의 중앙값을 썼다.",
            "두 보정 경로의 생성 시간 차이는 하드웨어 부하와 생성 길이에 따라 달라질 수 있다.",
        ],
        10.4,
    )
    title(417, "학습 자원", "두 경로의 첫 실행 공유")
    speedup = steps["pilot_seconds"] / steps["current_seconds"]
    mem = steps["device_peak_mib"] / 1024
    lines(
        444,
        [
            f"주 실험 4,000회 업데이트에 총 {val(steps['update_seconds'] / 3600, 2)}시간이 들었다. 장치 사용량을 표본 측정한 최댓값은 {val(mem, 2)} GiB였다.",
            f"PyTorch 최대 예약량은 {val(steps['peak_reserved_gib'], 2)} GiB였다. 장치 측정에는 런타임 등 PyTorch 밖의 메모리도 포함된다.",
            f"초기 두 실행의 26~50번째 업데이트 평균은 10.95초에서 4.06초로 줄었다. 약 {val(speedup, 2)}배의 처리량이다.",
            "첫 400문항에서 가중치와 옵티마이저, 난수 상태, 수치 로그가 일치했다. 전체 실험의 속도 보장은 아니다.",
        ],
        10.3,
        lh=18,
    )
    title(546, "확인과 재현")
    lines(
        572,
        [
            "1.   패키지에서 python -m experiments.feedback.verify 를 실행하면 수치 기록을 다시 검산한다.",
            "2.   추론은 원본 Qwen3.5-2B와 어댑터 묶음을 사용한다. 설정과 명령은 실험 README에 있다.",
            "3.   원본과 내보낸 어댑터는 16문항, 여섯 경로 모두 FP32 토큰과 생성 토큰 ID가 일치했다.",
            "4.   데이터는 GQA에서 직접 준비한다. 원문, 이미지, 전체 모델 가중치는 패키지에 포함하지 않았다.",
        ],
        10.35,
        lh=18.5,
    )
    panel(
        664,
        "이 결과가 적용되는 범위",
        [
            "하나의 Qwen3.5-2B 체크포인트와 GQA 부분집합을 사용했다. 다른 비전 인코더, 학습 예산,",
            "해상도, OCR 과제로 일반화할 수 없다. 두 보정 모듈 초기화는 SFT 전체를 다시 학습한 실험이 아니다.",
        ],
        77,
    )
    txt(L, 769, "Qwen3.5-2B 원본 모델", 9.1, TEAL, "KB", url="https://huggingface.co/Qwen/Qwen3.5-2B")
    txt(L + 144, 769, "Stanford GQA 데이터", 9.1, TEAL, "KB", url=GQA)
    txt(L + 293, 769, "LoopLook 관련 연구", 9.1, TEAL, "KB", url="https://arxiv.org/html/2610.30824v1#S3.SS3")
    endnote(
        "측정 원본   /   cost/timings.csv     ·     run/training_summary.json     ·     checks/suite_checks.json"
    )


def render(folder, output, name, chapters, pages=None):
    """Keep section numbering intact when previewing selected pages."""
    global c, data, issues, page_count
    data, issues, page_count = folder, [], len(chapters)
    c = Canvas(str(output), pagesize=A4, initialFontName="K", invariant=True, pageCompression=1)
    c.setCreator("MambaLoop-ViT")
    c.setAuthor("MambaLoop-ViT")
    c.setTitle(name)
    for i, chapter in enumerate(chapters, 1):
        if pages is None or str(i) in pages:
            chapter()
    c.save()
    if issues:
        raise RuntimeError(issues)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "results/feedback")
    p.add_argument("--pages")
    p.add_argument("--path", type=Path, default=ROOT / "results/feedback/feedback_ko.pdf")
    args = p.parse_args()
    render(
        args.data,
        args.path,
        "질문을 반영한 비전 인코더 반복과 GQA 성능",
        [overview, concept, development, replication, diagnosis, readout, transport, exploration, resources],
        args.pages,
    )
