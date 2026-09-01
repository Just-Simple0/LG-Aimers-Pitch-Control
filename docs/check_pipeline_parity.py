"""학습/추론 3중복 코드의 동일성 자동 검사.

왜 필요한가:
  `build_features()`와 `SeasonDecompositionEncoder`는 sklearn Pipeline 안에 들어있지
  않고 평문 파이썬이라, 아래 세 곳에 **문자 그대로 동일하게** 존재해야 한다.
    - notebooks/train.ipynb   (학습)
    - notebooks/inference.ipynb (추론 원본)
    - src/script.py           (제출 zip 엔트리포인트)
  이걸 지키는 장치가 지금까지 "규율"뿐이었다. 한 글자만 어긋나도 학습과 추론이 조용히
  갈라지는데, 평가 서버는 블랙박스라 원인 파악이 불가능하고 하루 5회 제출 중 1회를
  날린다. 이 스크립트가 그 보험이다.

무엇을 비교하는가:
  텍스트 diff가 아니라 **AST를 정규화해서** 비교한다. 주석/빈줄/따옴표 스타일 차이는
  무시하고 실제 동작이 달라지는 변경만 잡는다. 단, 경로 접두사(`../data` vs `./data`)는
  애초에 이 함수들 바깥에 있으므로 비교 대상에 포함되지 않는다.

검사 대상:
  - build_features
  - SeasonDecompositionEncoder (v14)
  - apply_team_pscore_quantiles / apply_team_pscore_lookup (v34)
  - validate_submission (제출 fail-fast 검증, script.py/inference.ipynb만 —
    train.ipynb에는 없으므로 TARGETS가 아니라 별도 2-way 검사)
  - ENTITY_SPECS / SEASON_ALPHA / CAT_COLS 상수

사용법:
  .venv311/bin/python docs/check_pipeline_parity.py
  종료코드 0=통과, 1=불일치(제출 금지)
"""
import ast
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCES = {
    "train.ipynb": os.path.join(REPO, "notebooks", "train.ipynb"),
    "inference.ipynb": os.path.join(REPO, "notebooks", "inference.ipynb"),
    "script.py": os.path.join(REPO, "src", "script.py"),
}

# (이름, 노드 종류) — 세 곳 모두에 존재해야 하는 심볼
TARGETS = [
    ("build_features", ast.FunctionDef),
    ("SeasonDecompositionEncoder", ast.ClassDef),
    ("apply_team_pscore_quantiles", ast.FunctionDef),
    ("apply_team_pscore_lookup", ast.FunctionDef),
]
CONST_TARGETS = ["ENTITY_SPECS", "SEASON_ALPHA", "CAT_COLS"]

# script.py/inference.ipynb 둘 사이에서만 일치해야 하는 심볼(train.ipynb에는 없음).
TWO_WAY_TARGETS = [
    ("validate_submission", ast.FunctionDef, "script.py", "inference.ipynb"),
]


def read_source(path):
    """.py는 그대로, .ipynb는 code 셀을 이어붙여 하나의 소스로 만든다."""
    if path.endswith(".ipynb"):
        nb = json.load(open(path, encoding="utf-8"))
        return "\n\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )
    return open(path, encoding="utf-8").read()


def parse_top_level(src, path):
    """노트북은 셀 단위라 전체가 한 번에 파싱 안 될 수 있으니 셀 경계에서 관대하게 처리."""
    try:
        return ast.parse(src)
    except SyntaxError as e:
        print(f"  ! {path} 전체 파싱 실패({e}) — 셀 단위로 재시도")
        merged = ast.Module(body=[], type_ignores=[])
        for chunk in src.split("\n\n"):
            try:
                merged.body.extend(ast.parse(chunk).body)
            except SyntaxError:
                continue
        return merged


def normalize(node):
    """주석/독스트링/포매팅을 제거한 정규화 AST 덤프."""
    node = ast.parse(ast.unparse(node))            # 왕복시켜 표기 차이 흡수
    for n in ast.walk(node):
        # 독스트링 제거 — 설명 문구 차이로 실패하지 않게 한다
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (n.body and isinstance(n.body[0], ast.Expr)
                    and isinstance(n.body[0].value, ast.Constant)
                    and isinstance(n.body[0].value.value, str)):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def extract(tree, name, kind):
    for n in tree.body:
        if isinstance(n, kind) and n.name == name:
            return n
    return None


def extract_assign(tree, name):
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return n
    return None


def main():
    print("=" * 70)
    print("학습/추론 파이프라인 3중복 동일성 검사")
    print("=" * 70)

    trees = {}
    for label, path in SOURCES.items():
        if not os.path.exists(path):
            print(f"❌ 소스 없음: {path}")
            return 1
        trees[label] = parse_top_level(read_source(path), label)
        print(f"  로드: {label}")

    failures = []
    ref_label = "train.ipynb"   # 학습 노트북을 기준(source of truth)으로 삼는다

    def compare(name, getter, desc):
        ref_node = getter(trees[ref_label], name)
        if ref_node is None:
            failures.append(f"{desc} '{name}' 이 기준({ref_label})에 없음")
            print(f"  ❌ {name}: 기준에 없음")
            return
        ref_dump = normalize(ref_node)
        row = []
        for label in SOURCES:
            if label == ref_label:
                row.append(f"{label}=기준")
                continue
            node = getter(trees[label], name)
            if node is None:
                failures.append(f"{desc} '{name}' 이 {label} 에 없음")
                row.append(f"{label}=없음")
            elif normalize(node) != ref_dump:
                failures.append(f"{desc} '{name}' 이 {ref_label} 와 {label} 사이에서 불일치")
                row.append(f"{label}=불일치")
            else:
                row.append(f"{label}=일치")
        mark = "❌" if any("일치" != r.split("=")[1] and "기준" != r.split("=")[1] for r in row) else "✅"
        print(f"  {mark} {name:<28} {' | '.join(row)}")

    print("\n[함수/클래스]")
    for name, kind in TARGETS:
        compare(name, lambda t, n, k=kind: extract(t, n, k), "심볼")

    print("\n[상수]")
    for name in CONST_TARGETS:
        compare(name, extract_assign, "상수")

    print("\n[2-way 심볼] (train.ipynb에는 없는, script.py/inference.ipynb 전용)")
    for name, kind, label_a, label_b in TWO_WAY_TARGETS:
        node_a = extract(trees[label_a], name, kind)
        node_b = extract(trees[label_b], name, kind)
        if node_a is None:
            failures.append(f"심볼 '{name}' 이 {label_a} 에 없음")
            print(f"  ❌ {name:<28} {label_a}=없음")
        elif node_b is None:
            failures.append(f"심볼 '{name}' 이 {label_b} 에 없음")
            print(f"  ❌ {name:<28} {label_b}=없음")
        elif normalize(node_a) != normalize(node_b):
            failures.append(f"심볼 '{name}' 이 {label_a} 와 {label_b} 사이에서 불일치")
            print(f"  ❌ {name:<28} {label_a} != {label_b}")
        else:
            print(f"  ✅ {name:<28} {label_a} == {label_b}")

    print("\n" + "=" * 70)
    if failures:
        print(f"🚫 불일치 {len(failures)}건 — 제출 금지")
        for f in failures:
            print(f"  - {f}")
        print("\n학습 노트북에서 피처 로직을 바꿨다면 inference.ipynb 와 src/script.py 에도")
        print("동일하게 반영해야 한다 (경로 접두사 ../ vs ./ 만 다름).")
        print("=" * 70)
        return 1
    print("✅ 세 곳 모두 동일 — 학습/추론 피처 로직 일치")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
