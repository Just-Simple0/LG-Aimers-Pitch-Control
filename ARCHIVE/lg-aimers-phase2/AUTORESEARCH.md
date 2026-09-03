# Dacon autoresearch operating contract

이 문서는 이 저장소의 실험 루프와 결과 원장을 고정한다. 원형의 아이디어는
[Karpathy autoresearch README](https://github.com/karpathy/autoresearch/blob/master/README.md)와
[program.md](https://github.com/karpathy/autoresearch/blob/master/program.md)의
고정 harness, 수정 가능한 후보, `keep`/`discard`/`crash`, 로컬 append-only
`results.tsv`, 코드 commit 후 실행·로컬 기록·되돌리기 루프에서 가져왔다. Dacon Phase 2는
단일 5분 GPU 실험이 아니므로 fold/seed/계산량/보호 gate를 추가한 별도 계약이다.

## 고정 목표와 데이터 경계

- 현재 champion은 R35, Dacon `925.5406511304`이며 R26 rollback은
  `919.8912804847`이다. R35 protected reference와 `FoldSpec`의
  `2020_to_2021`, `2021_to_2022`, `2022_to_2023`만 selection에 사용한다.
- 2024는 confirmation-only다. 후보·가중치·threshold를 2024로 고르거나
  `test.csv` 행을 집계하지 않는다.
- 외부 데이터와 pretrained weight는 승인된 provenance/license가 없으면 입력으로
  사용하지 않는다. Trackman/error label은 해당 후보 계약이 허용하는 training-only
  teacher/diagnostic 범위 밖으로 전달하지 않는다.
- R35 reference와 후보는 `PredictionArtifact`/DataContract, exact row ID/target,
  probability range를 통과해야 한다. `F`를 바꾸는 후보는 protected screen의
  사전 계약 없이는 승격하지 않으며, raw student는 `raw_diagnostic` scope로만
  기록한다.
- screen → protected gate → full OOF/package 순서다. gate는 기존 기준인 평균
  Brier improvement `>= 1e-5`, 모든 fold non-worse, 반복 slice regression 없음,
  protected weight `>= 0.10`, runtime `<= 600s`, memory `<= 28GB`, package
  smoke 통과를 요구한다. Brier delta는 `candidate - reference`이므로 improvement는
  `-mean_delta`다. 이 조건을 원장이 자동으로 status로 추측하지 않으며, 사람/실험
  registry가 증거를 확인해 `keep`/`discard`를 명시한다.
- leaderboard 제출은 selection이 아니라 이미 통과한 단일 protected package의
  champion 확인에만 사용한다.

## dirty main과 candidate 경계

dirty main의 사용자 변경은 항상 보존한다. 자동 loop는 clean 상태를 확인한 뒤 각
실험마다 별도 `codex/<candidate>` branch를 만들 수 있다. reset, revert, stash,
clean으로 기존 변경을 치우지 않으며 실험 도중 main의 파일을 되돌리지 않는다.

fixed harness는 `FoldSpec`, DataContract/PredictionArtifact, phase2 gate,
inference contract, 결과 schema와 이 ledger CLI/tests다. mutable boundary는
후보 구현과 후보별 명시적 artifact 디렉터리뿐이다. 현재 flat
`baseline/phase2/<candidate>.py`도 허용하지만, 새 후보는 가능하면
`baseline/phase2/candidates/<candidate>/` 아래에 두고 harness/cache/계약 파일을
수정하지 않는다. 한 가설은 한 commit/source hash와 한 experiment ID로 기록한다.

## 예산 tier와 중단

wall-clock만 비교하지 않고 fold 수, sampled rows, seed, optimizer steps/epochs,
runtime, memory, package smoke를 함께 기록한다.

| tier | 용도 | 고정 상한/기록 |
| --- | --- | --- |
| static/unit | 계약·누수·shape 확인 | 학습 없음; 필요한 테스트만 |
| tabular screen | CPU/경량 후보 | bounded sample, 1 seed, 3 folds; runtime/memory 기록 |
| torch screen | student/representation | 1 profile·1 seed·3 folds; steps/epochs/device 기록 |
| protected gate | 승격 판단 | 기존 gate 기준, 후보 하나씩 실행 |
| package | 제출 후보 | memory `<=28GB`, package/runtime `<=10분`, smoke 통과 |

실패한 screen은 즉시 `discard` 또는 `crash`/`invalid`로 남기고 full OOF, 추가
seed, gate, package를 실행하지 않는다. 프로세스 crash/OOM/timeout은 `crash`, 계약·
alignment·provenance 위반은 `invalid`, 실행은 됐으나 gate 증거가 부족하거나
악화한 후보는 `discard`다. `planned`는 아직 실행하지 않은 가설에만 쓴다.

## append-only 결과 원장

`results.tsv`는 [autoresearch.py](baseline/phase2/autoresearch.py)가 소유한다.
원본 autoresearch 계약과 같이 이 파일은 로컬 실행 상태이며 `.gitignore` 대상이다.
절대로 stage, commit, push하지 않는다. 대신 각 행의 commit/source hash가 검토 가능한
후보 코드 commit을 가리키게 하며, keep된 코드와 고정 계약만 Git에 보존한다.
첫 실행은 다음처럼 header만 원자적으로 만든다.

```bash
make autoresearch-init
```

스키마는 timestamp, `experiment_id`, 전역 유일 `record_id`,
`commit/source_hash`, phase, candidate, contract_version, fold, seed, scope,
metric, reference/candidate value, delta, mean/worst delta, runtime/memory,
status, artifact_path, description, notes, provenance를 모두 포함한다. 값이 없는
memory/commit/metric은 `NA`로 두며 추정하지 않는다. TSV writer가 tab/newline을
escape한다. 긴 로그를 원장에 복사하지 않고 `artifact_path`/notes에 repo-relative
summary 또는 log 경로만 적는다(경로 길이 제한 1024).

`experiment_id`는 한 가설의 fold/aggregate/raw diagnostic 행에서 반복할 수 있다.
`record_id`는 experiment/phase/candidate/contract/fold/seed/scope/metric/path의
결정적 hash로 전역 유일하게 만든다. 같은 record ID와 모든 열이 같으면 append는
idempotent no-op이고, 한 열이라도 다르면 hard error다. POSIX sidecar lock과
header 검증으로 동시 append/read를 보호하며, 신규 ledger는 temp file + atomic
replace로 만든다. 원장은 append-only라 기존 행을 업데이트하지 않는다.

`artifacts/legacy/result.tsv`는 이전 실험의 legacy 기록일 뿐 authoritative
ledger가 아니다. 현재 운영 원장은 root의 `results.tsv` 하나만 사용한다.
새 clone에는 원장이 없을 수 있으며 `make autoresearch-init`으로 로컬 원장을 만든다.
원장이 필요한 호스트 간 이동은 Git push가 아니라 사용자가 승인한 별도 로컬 백업으로
처리한다.

공식 상태는 `keep`, `discard`, `crash`를 유지하고 Phase 2의 `invalid`,
`planned`를 추가한다. raw와 protected는 서로 다른 `scope` 행이며 섞지 않는다.
`append` 예시는 다음과 같다.

```bash
python -m baseline.phase2.autoresearch append --path results.tsv \
  --row-json '{"experiment_id":"exp_x","record_id":"rec_x","phase":"screen","candidate":"new_candidate","contract_version":"phase2-new-v1","fold":"aggregate","seed":42,"scope":"protected","metric":"brier","reference_value":0.245,"candidate_value":0.244,"delta":-0.001,"status":"keep","description":"one preregistered hypothesis","artifact_path":"artifacts/phase2/new/screen_summary.json","provenance":"screen_summary"}'
```

## Backfill과 현재 신규 후보

`baseline/phase2/autoresearch_registry.json`은 summary/manifest backfill의
명시적 curated registry다. adapter는 JSON만 읽고 NPZ/row dump/test 행을 읽지
않으며, registry가 지정한 status를 추측하지 않는다. 기존 2021–2023 R35 reference와
Phase 2 screen summary/manifest의 신뢰 가능한 Brier/rows/runtime만 기록하고,
missing memory/commit은 `NA`로 둔다. sampled fold, ambiguous profile, historical
ordered-tail bug는 `invalid` 행과 이유를 남긴다. 반복 backfill은 deterministic
record ID로 no-op이어야 한다.

```bash
make autoresearch-backfill
make autoresearch-audit
make autoresearch-status
```

Supervised FT-Transformer는 첫 신규 후보로 `planned`만 원장에 등록한다.
`self_supervised`와의 구조 중복 및 feasibility는 별도 agent 검토가 끝나기 전까지
판정하지 않으며, 이 작업에서는 구현·학습하지 않는다.

실제 자동 loop를 시작하기 전에는 `make autoresearch-test`로 ledger 계약을 확인한다.
사용자는 이 연속 autoresearch의 bounded audit, Docker build, 최대 100k/fold screen과
통과 후보의 protected gate를 에이전트가 자동 실행하도록 승인했다. 각 장시간 명령은
foreground exec session 하나에서 실행하고 artifact log로 출력하며 프로세스 완료 때만
모델을 깨운다. 2시간 fallback은 앱/세션 중단 복구용이며 중복 실행하지 않는다.
2024 확인, full OOF, package, submission은 별도 명시 승인 전까지 금지한다.

초기 queue가 모두 terminal이어도 자동 loop를 끝내지 않는다. 기존 코드, 문헌,
fit-history-only 진단과 실패 원인에서 서로 다른 bounded 가설을 한 번에 하나씩 만들고,
deterministic planned 행을 로컬 `results.tsv`에 먼저 append한 뒤 동일한
구현 → static/unit → screen → 조건부 gate 순서로 진행한다. 이미 본 2021--2023
결과로 profile, threshold, weight를 사후 조정하지 않는다.

## 저토큰 worker 및 입력 감사 계약

토큰 절약은 연구 계약과 직교한다. 데이터·fold·표본 상한·seed·단일 profile·gate·
tests·중단 조건은 그대로 유지하고, 반복 입력과 장황한 도구 출력만 제거한다.

- 후보마다 `artifacts/phase2/<candidate>/agent/task_packet.json` 하나를 만든다. packet은
  hypothesis, frozen config, 허용/금지, 기준 코드 symbol/line anchor, acceptance check,
  artifact path, source hash만 담고 대화 history나 raw log를 담지 않는다.
- 구현·검토·문서·단순 통합의 난도와 품질 위험에 맞춰 가장 낮은 충분 model/effort를
  고른다. 어려운 신규 구조 또는 실제 실패가 있을 때만 올린다. model, effort, 이유,
  wall time, 문서·tool output bytes, duplicate document bytes, retry count는 후보의
  `agent_run_summary.json`에 기록한다.
- 가능하면 같은 implementation worker를 후보 간 `followup_task`로 재사용한다. 실패,
  context 상실, 전문성 분리, 후보 경계의 의도적 context compaction 때만 교체하고
  compact handoff hash와 이유를 남긴다. 문서/Make/ledger/단순 통합은 orchestrator가
  직접 처리한다.
- `AGENTS.md`는 환경 주입본만 사용하며 파일을 다시 열지 않는다. 그 외 project markdown은
  먼저 content SHA256를 비교하고, 변경되었거나 후보에 필요한 section/line range만 읽는다.
  모든 요청은 candidate artifact의 local append-only `document_reads.jsonl`에
  `agent_run_id/worker_id/candidate/path/content_sha256/bytes/timestamp/purpose/first_or_duplicate`
  로 기록한다. 같은 worker와 같은 hash면 내용은 context에 다시 넣지 않는다.
- 새 worker에는 이전 worker의 hash 포함 compact handoff와 바뀐 문서만 준다. 후보 종료
  summary는 문서별 read/duplicate count, duplicate bytes, 추정 token 범위를 포함한다.
- 코드는 `rg`로 위치를 찾고 symbol/line range만 읽는다. 전체 diff 대신 diff stat,
  name-only, 변경 hunk와 계약 핵심만 검토한다. worker가 증거를 제공했다면 orchestrator는
  같은 문서·검증을 다시 읽거나 실행하지 않는다. 누락된 증거만 보충한다.
- targeted test, `py_compile`, Make dry-run, diff-check는 bounded 단일 검증 명령으로 묶고
  stdout/stderr는 artifact log에 쓴다. orchestrator에는 exit code와 concise JSON만
  전달한다. Docker/training raw log는 읽지 않고 summary JSON으로 판정하며, 오류 시에만
  마지막 bounded tail과 error signature를 확인한다.
- 문헌은 local append-only `research_digest.jsonl`에 URL, retrieval date, content hash,
  핵심 주장, 적용/금지 판단을 저장한다. 같은 hash의 source는 다시 열지 않고 새 가설에
  필요한 delta만 조사한다.

최소 강제 helper는 `baseline.phase2.agent_run_audit`이다. task packet 크기/필수 필드,
동일 worker 문서 중복 방지, injected-document 무재독, 문헌 digest 중복 방지, 후보 종료
비용 summary를 검증한다. 이 JSON/JSONL과 verification log는 모두 `artifacts/` 아래
local-only이며 `results.tsv`와 마찬가지로 stage, commit, push하지 않는다.
