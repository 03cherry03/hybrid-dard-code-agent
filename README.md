# HybriDARD

**DARD 기반 diffusion 코드 생성과 autoregressive fallback을 결합한 하이브리드 코드 에이전트**

HybriDARD는 diffusion language model의 코드 생성·수정 능력을 평가하고, 공개 테스트와 생성 상태를 이용해 필요한 문제를 autoregressive(AR) 모델로 넘기는 연구 프로젝트입니다. 같은 문제에서 **정확도, 생성·수정 비용, 실패 탐지, 두 모델의 상호보완성**을 함께 분석합니다.

이 README는 저장소 전체의 안내입니다. [`main`][main]에는 모델 비교·학습·CE-only 실험 기록이, [`orchestrator_v3`][orch]에는 모델 전환과 repair를 수행하는 오케스트레이터 및 Windows/Linux 실행기가 있습니다.

> **현재 범위:** 함수 단위 코드 생성·수정 연구용 프로토타입입니다. 제공된 소규모 Windows 실험 요약에서는 Hybrid가 DARD 단독보다 한 문제를 추가로 해결했지만, AR 단독의 정확도와 처리시간을 넘어서지는 못했습니다. 실험별 모델·토큰 예산·데이터가 다르므로 아래 결과는 각 설정 안에서 해석합니다.

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [브랜치 안내](#브랜치-안내)
- [DARD와 오케스트레이터](#dard와-오케스트레이터)
- [모델과 실행 프로필](#모델과-실행-프로필)
- [데이터와 평가 설계](#데이터와-평가-설계)
- [실험 결과](#실험-결과)
- [실행 방법](#실행-방법)
- [코드와 결과 파일](#코드와-결과-파일)
- [검증과 재현 범위](#검증과-재현-범위)
- [한계와 다음 단계](#한계와-다음-단계)
- [상세 문서](#상세-문서)
- [참고 자료와 라이선스](#참고-자료와-라이선스)

## 프로젝트 개요

이 프로젝트는 세 가지 질문을 다룹니다.

1. **같은 diffusion 모델에 DARD를 적용하면 기본 decoding보다 코드 정확도와 생성 시간이 어떻게 달라지는가?**
2. **공개 테스트와 생성 상태로 실패 가능성을 감지해 repair 또는 AR fallback을 결정할 수 있는가?**
3. **AR과 DARD가 서로 다른 문제를 해결한다면, 그 상호보완성을 실제 선택 정책으로 활용할 수 있는가?**

`main`은 AR·native diffusion·DARD의 비교와 masked diffusion CE 학습을 담당합니다. `orchestrator_v3`는 이 코드 기반 위에 공개 피드백, repair, 모델 전환, 최종 채점을 연결합니다.

| 용어 | 이 프로젝트에서의 의미 |
| --- | --- |
| **AR** | 이전에 생성한 토큰을 문맥으로 사용해 순차적으로 생성하는 모델. Qwen2.5-Coder를 기준선과 fallback 모델로 사용합니다. |
| **Native diffusion** | DiffuCoder의 기본 diffusion generation 경로. DARD를 적용하지 않은 비교군입니다. |
| **DARD** | Dependency-Aware Revocable Decoding. 불확실한 토큰의 문맥 영향을 제한하고, 후보 검증과 remasking을 수행하는 decoding 방법입니다. |
| **CE-only LoRA** | DiffuCoder에 masked cross-entropy 손실로 추가 학습한 adapter. DARD decoding과 별개인 학습 실험입니다. |
| **Repair** | 공개 검사에서 얻은 피드백을 이용해 코드를 다시 생성·수정하는 단계입니다. |
| **Fallback** | DARD 단계의 공개 실패 또는 설정된 불확실성 신호에 따라 AR 모델을 호출하는 단계입니다. |

DARD 논문은 별도 학습 없이 적용하는 decoding 방법을 제안합니다. 이 저장소는 Dream 계열 DiffuCoder에 맞춘 **독립 adapter 구현**을 포함하며, 논문 저자의 공식 코드와 동일한 재현을 주장하지 않습니다. CE-only 실험에서는 별도로 학습한 같은 adapter에 native decoding과 DARD를 각각 적용합니다. [DARD 논문][dard-paper] · [decoder 구현][decoder]

## 브랜치 안내

| 브랜치 | 주요 내용 | 시작할 때 볼 파일 |
| --- | --- | --- |
| [`main`][main] | AR / native diffusion / DARD 평가, Python·Rust·JavaScript·C++ 지원, CE-only LoRA 학습 및 결과 보존, 선택적 repository 평가 도구 | [`README_KO.md`][main-ko], [`main.py`][main-cli], [`artifacts/ce-only-r32-1200-v1/`][ce-bundle] |
| [`orchestrator_v3`][orch] | 5개 비교 모드, 공개 테스트 기반 repair, uncertainty routing, AR length retry, 후보 보존, Windows MBPP12·80 및 Linux H100 실행 | [`README.md`][orch-readme], [`README_ORCHESTRATION_V3.md`][v3-doc], [`RUN_KO.md`][linux-doc] |

두 브랜치는 루트 구조가 다릅니다. `main`은 루트에 `main.py`, `models.py`, `scripts/`가 있으며, `orchestrator_v3`는 `code/`, `data/`, `out/` 구조를 사용합니다. **실행하려는 기능의 브랜치를 먼저 선택하고 해당 브랜치의 명령을 사용합니다.**

`main`의 SWE-bench 관련 도구는 별도의 선택적 repository 평가 경로입니다. V3 오케스트레이터의 구현 범위는 함수 문제이며, AR planner/reviewer가 여러 파일을 자율적으로 수정하는 전체 저장소 에이전트까지 완성된 상태는 아닙니다.

## DARD와 오케스트레이터

### 토큰 수준의 DARD

DARD는 생성 중 토큰을 다음 상태로 구분합니다.

| 상태 | 의미 |
| --- | --- |
| **M — Masked** | 아직 결정되지 않은 위치 |
| **C — Candidate** | 예측되었지만 추가 검증이 필요한 후보 |
| **U — Unmasked** | 현재 검증 기준을 통과해 문맥으로 사용하는 토큰 |

후보는 신뢰할 수 있는 문맥을 중심으로 검증되고, 검증에 실패하면 다시 마스킹될 수 있습니다. 여기서 토큰의 **confidence 또는 verification 통과는 프로그램의 기능적 정답을 보장하지 않습니다.** 코드 정답 여부는 별도 테스트로 측정합니다.

### 문제 수준의 Hybrid 흐름

아래는 **Windows MBPP12 V3 기본 정책**의 흐름입니다. Linux 프로필은 repair 예산과 uncertainty 옵션이 다릅니다.

```mermaid
flowchart TD
    P["문제 설명"] --> D["DARD 코드 생성"]
    D --> C{"공개 실패 또는 불확실성 신호?"}
    C -- "없음" --> S["공개 검사에 따라 후보 선택"]
    C -- "있음" --> R["DARD repair: 최대 1회"]
    R --> C2{"신호가 남는가?"}
    C2 -- "없음" --> S
    C2 -- "있음" --> A["AR fallback 및 필요시 길이 재시도"]
    A --> S
    S --> F["최종 코드 고정"]
    F --> T["Sealed tests로 최종 채점"]
```

공개 단계에서는 문법·컴파일·공개 기능 테스트와 생성 상태를 확인합니다. Windows MBPP12의 `dard_repair`와 `hybrid`는 DARD 미완료 또는 낮은 verified-token confidence도 추가 시도의 신호로 사용합니다. 기본 confidence 임계값 `0.85`는 탐색적 설정이며, 정답 확률로 보정된 값은 아닙니다.

V3에서 추가한 동작은 다음과 같습니다.

- **공개 테스트 계약 점검:** 문제 설명으로 정당화할 수 있는 조건을 사용하고, 명세가 불충분한 문제에는 별도 표식을 기록합니다.
- **모델별 토큰 예산:** MBPP12·80 실행기는 DARD 128토큰, AR 384토큰을 사용합니다.
- **AR length retry:** AR 출력이 길이 제한으로 잘리면 최대 768토큰으로 한 번 새로 생성합니다. 일반 repair 횟수와 별도입니다.
- **동일 코드의 반복 시도 중단:** 같은 decoder가 직전과 동일한 코드를 반환하고 공개 실패·불확실성·길이 제한 종료 상태가 남으면 추가 반복을 중단합니다.
- **공개 테스트 통과 후보 보존:** 뒤의 repair나 AR 시도가 공개 검사에 실패하면 앞서 통과한 후보를 복구할 수 있습니다. 최종 비공개 채점 결과로 후보를 고르지 않습니다.

AR fallback의 입력도 상황에 따라 다릅니다. 공개 검사에 실패했으면 이전 DARD 코드와 공개 오류를 전달할 수 있습니다. 공개 검사는 통과했으나 불확실성 때문에 전환하는 경우에는 AR에 독립적인 해답을 요청합니다. 두 모델이 모두 공개 검사를 통과한 후보를 내면 AR 후보를 우선하는 정책입니다. [정책 구현][orchestrator-code] · [uncertainty routing 설명][uncertainty-doc]

### 비교 모드

| 모드 | 동작 |
| --- | --- |
| `ar_only` | AR 생성 후 최종 채점 |
| `ar_repair` | AR 생성 후 공개 피드백에 따라 AR repair |
| `dard_only` | DARD 생성 후 최종 채점 |
| `dard_repair` | DARD 생성 후 공개 실패 또는 활성화된 uncertainty 신호에 따라 DARD repair |
| `hybrid` | DARD 생성·repair 후 필요한 문제에 AR fallback |

`only`는 repair·모델 전환을 하지 않는 모드명입니다. **Windows V3의 AR length retry는 `ar_only`에도 적용**되므로, 한 문제당 모델 호출이 항상 한 번이라는 뜻은 아닙니다. Windows MBPP12에서는 DARD repair 최대 1회, `ar_repair`의 일반 repair 최대 2회이며, Hybrid의 AR 일반 repair 예산은 0회입니다.

단일 GPU에서는 DARD 단계의 문제들을 처리한 뒤 모델을 해제하고 AR 단계를 실행합니다. 두 7B 모델을 동시에 적재하지 않으며, 이 처리 방식의 누적 활성 시간은 사용자 한 요청의 end-to-end 지연 시간과 구분합니다.

## 모델과 실행 프로필

모델 설정은 **브랜치 이름뿐 아니라 실행 스크립트별로도 다릅니다.**

| 프로필 | Diffusion / AR 모델 | 정밀도·adapter | 생성 설정과 목적 |
| --- | --- | --- | --- |
| `main` 기본 함수 평가 | DiffuCoder-7B-Instruct / Qwen2.5-Coder-7B-Instruct | 기본 BF16, 별도 CE LoRA 없음 | AR·native diffusion·DARD 비교. 토큰·step·repair는 CLI로 지정 |
| `main` 보존 CE-only 결과 | DiffuCoder-7B-cpGRPO / 같은 Qwen AR | BF16, diffusion에 CE-only LoRA | 512토큰. Native 16단계, DARD block 128 / 최대 64 steps per block |
| Windows MBPP12 V3 | DiffuCoder-7B-cpGRPO / 같은 Qwen AR | 4-bit NF4, CE LoRA 미적용 | DARD 128 / AR 384 / AR 길이 재시도 768토큰. DARD block 64 / 최대 16 steps per block |
| Windows MBPP80 | MBPP12와 동일 | 4-bit NF4, CE LoRA 미적용 | 동일한 생성 예산, AR-only와 DARD-only 비교. 일반 repair·fallback 없음 |
| Linux H100 오케스트레이터 | DiffuCoder-7B-cpGRPO / 같은 Qwen AR | 기본 BF16, diffusion에 CE-only LoRA | 기본 512토큰, DARD block 128 / 최대 64 steps per block. 언어별 독립 GPU 작업 |

Windows의 작은 demo 실행기 `run_windows_5060ti.cmd`는 별도 프로필입니다. 기본 AR·DARD 예산이 모두 128토큰이며 MBPP12·80 실행기가 켜는 uncertainty routing과 AR length retry가 기본 활성화되지 않습니다.

Linux H100 기본값은 DARD repair 2회, `ar_repair` repair 3회, Hybrid의 AR fallback 1회 및 AR 일반 repair 0회입니다. Windows V3용 uncertainty routing·AR length retry·동일 코드 반복 중단 옵션은 Linux 기본 실행에서 꺼져 있습니다. 상세 설정은 각 실행기의 manifest와 명령을 기준으로 확인합니다.

모델 원출처: [DiffuCoder Instruct][diffucoder-instruct] · [DiffuCoder cpGRPO][diffucoder-cpgrpo] · [Qwen2.5-Coder][qwen]

## 데이터와 평가 설계

### `main`의 평가 도구와 보존 실험

기본 함수 평가 도구는 다음 benchmark suite를 지원합니다. **지원하는 전체 문제 수와 실제 CE-only 결과표의 평가 규모는 다릅니다.**

| 데이터 | 지원 범위 |
| --- | --- |
| HumanEval / MBPP | Python 164 / 500문제 |
| MultiPL-E | Rust·JavaScript·C++ 번역 변형 총 1,156개 |
| HumanEval+ / MBPP+ | Python 164 / 378개, 강화된 최종 테스트 |

총 10개 suite의 2,362개 변형에는 같은 원문 문제의 번역과 강화 테스트 버전이 포함됩니다. 이를 서로 독립적인 2,362개 원문 문제로 해석하지 않습니다. 현재 기본 CLI 범위에서 BigCodeBench는 제외되며, SWE-bench Verified·Multilingual 도구는 선택적 repository workflow로 분리되어 있습니다. [기존 평가 안내][main-ko]

보존된 CE-only 실험은 source 기준으로 train / validation / holdout을 분리했습니다. Validation과 holdout은 각각 273개 task이며, 각 분할은 Python 113 / Rust 50 / JavaScript 55 / C++ 55개로 구성됩니다. 다만 보존된 데이터 회계 기록에는 **holdout 113개 source 중 15개가 이전 실험에 노출된 이력**이 있으므로, 전체 holdout을 완전히 미사용 데이터라고 표현하지 않습니다. [데이터 회계 기록][data-accounting]

### Windows MBPP12와 MBPP80

| 구분 | MBPP12 | MBPP80 |
| --- | --- | --- |
| 목적 | repair·fallback 및 후보 선택 동작 분석 | 두 모델의 독립적 성능과 상호보완성 분석 |
| 규모 | 12문제 × 5모드 = 60개 최종 제출 | 80문제 × 2모드 = 160개 최종 제출 |
| 구성 | 정책 개발 중 검토한 MBPP 12문제 | 기존 12문제를 제외한 validation 47 + 기존 holdout 33문제 |
| 공개 기능 테스트 | 12문제 모두 있음. 그중 6문제는 명세가 일부 불충분 | 0개. 공개 단계에서는 문법만 확인 |
| Repair / fallback | 모드별로 수행 | 수행하지 않음. AR length retry는 별도 적용 |
| 해석 | 개발용 실험 | 맞춤형 유형별 개발·분석 cohort |

MBPP80의 7개 범주는 정수·비트 12개, 수학·기하·통계 13개, 문자열·정규식 14개, 리스트·시퀀스 12개, 구조화 데이터 10개, 정렬·빈도·lambda 10개, 조합·DP·재귀 9개입니다. 범주와 난도 태그는 prompt 기반 수동·휴리스틱 분류입니다. [선정 목록][mbpp80-list] · [실험 설계][mbpp80-doc]

이 두 실험은 공식 MBPP 전체 평가나 독립적인 공식 Pass@1 점수가 아닙니다. 특히 MBPP80에 사용한 이전 holdout 33문제는 분석 후 개발 데이터로 노출된 것으로 취급합니다.

### 공개 피드백과 최종 채점의 분리

- **공개 단계:** 문제 설명, 문법·컴파일 검사, 허용된 공개 테스트와 생성 진단만 repair·routing에 사용합니다.
- **최종 단계:** 최종 코드를 고정한 뒤 sealed tests로 채점합니다. 이 결과는 해당 실행의 repair·fallback·후보 선택으로 되돌아가지 않습니다.
- **구현상의 범위:** 이는 프로그램 흐름에서의 논리적 분리입니다. 원본 task 파일에 최종 테스트가 존재하며 OS 권한으로 접근을 차단하는 보안 격리를 의미하지 않습니다.
- **인프라 오류:** 채점 환경 실패 등은 `unknown_infrastructure`로 별도 기록합니다. 전체 선택 문제 기준 통과율과 채점이 완료된 문제 기준 통과율을 함께 확인합니다.

Linux 전체 validation 273문제에서는 공개 기능 테스트가 있는 문제가 48개이고, 나머지 225개는 주로 문법·컴파일 검사에 의존합니다. 따라서 공개 단계에서 논리 오류를 찾지 못하면 AR fallback도 발생하지 않을 수 있습니다. [Linux 평가 안내][linux-doc]

## 실험 결과

### 결과의 출처

| 결과 | 근거와 공개 상태 |
| --- | --- |
| CE-only validation / holdout | `main`의 보존 JSON·보고서에서 확인 가능한 결과 |
| 아래 Windows MBPP12·80 | 실험자가 제공한 결과 요약의 수치. 해당 실행의 원본 `case_results.jsonl`과 manifest는 현재 저장소에 포함되어 있지 않음 |
| `orchestrator_v3/diagnostics.zip` | 이전 **V2** 실행 기록. 아래 Windows V3 요약의 근거 파일이 아님 |

Windows 표의 수치는 제공된 요약을 기록한 것이며, 현재 공개 저장소만으로 모든 수치를 원시 로그에서 재계산할 수 있는 상태는 아닙니다. 기존 `diagnostics.zip`의 V2 설정은 AR 128토큰이므로 V3 결과와 혼합하지 않습니다.

### 1. CE-only LoRA와 DARD — `main`

DiffuCoder-7B-cpGRPO에 rank 32 / alpha 64 LoRA를 masked CE로 1,200 optimizer step 학습한 뒤, 같은 adapter에 native diffusion과 DARD를 각각 적용한 결과입니다. 모델 학습은 BF16·RTX 4090 4개 환경에서 수행됐으며, 아래 시간은 **문제당 평균 생성 시간**입니다. Validation 표는 seed `20261105`의 보존 실행이며, 추가 반복 seed들의 평균이 아닙니다.

| 방법 | Validation 통과 | Validation 평균 생성 시간 | Holdout 통과 | Holdout 평균 생성 시간 |
| --- | ---: | ---: | ---: | ---: |
| AR | **198/273 · 72.53%** | 1.539 s | **180/273 · 65.93%** | 1.678 s |
| Native diffusion + CE LoRA | 11/273 · 4.03% | **1.362 s** | 10/273 · 3.66% | **1.381 s** |
| DARD + CE LoRA | 113/273 · 41.39% | 1.709 s | 96/273 · 35.16% | 1.744 s |

이 설정에서는 DARD가 같은 CE adapter의 native decoding보다 높은 정확도를 보였지만, AR보다 정확하거나 빠르지는 않았습니다. Native diffusion의 낮은 점수도 **해당 CE adapter와 16-step 설정의 결과**이며, 모든 DiffuCoder 설정의 성능을 뜻하지 않습니다.

출처: [결과 요약][ce-summary] · [상세 보고서][ce-report] · [원본 집계 JSON][ce-json]

### 2. MBPP12 — Windows V3 오케스트레이션

**제공된 실험 요약 기준.** RTX 5060 Ti 16GB에서 4-bit 모델을 사용한 12문제 개발 실험입니다. 아래 시간은 모델 로딩과 대기를 제외한 문제별 처리시간의 누적값이며, 앞의 CE-only 표와 시간 정의도 다릅니다.

| 방법 | 최종 테스트 통과 | 모델 생성 호출 수 | 누적 처리시간 |
| --- | ---: | ---: | ---: |
| DARD only | 7/12 · 58.33% | 12 | 31.93 s |
| DARD + repair | 7/12 · 58.33% | 13 | 36.19 s |
| AR only | **9/12 · 75.00%** | 12 | **24.78 s** |
| AR + repair | 미보고 | 13 | 29.17 s |
| Hybrid | **8/12 · 66.67%** | 14 | 40.18 s |

AR + repair의 최종 통과 수는 제공된 요약에 없어 추정하지 않았습니다. 모델 호출 수는 최초 생성, repair, fallback, 길이 재생성을 각각 세며, DARD 내부의 forward·denoising step 수와 다릅니다.

제공된 문제별 분석에서 Hybrid는 DARD가 맞힌 7문제를 유지하고 **MBPP #314를 AR fallback으로 추가 해결**했습니다. 반면 **#228은 AR 단독으로 해결 가능했지만 공개 검사·생성 진단이 전환 신호를 만들지 못해** DARD의 오답을 그대로 선택했습니다.

Hybrid의 선택 코드는 공개 테스트를 12/12 통과했지만 최종 테스트는 8/12 통과했습니다. 명세가 명확한 6문제는 6/6, 일부 명세가 불충분한 6문제는 2/6이었습니다. 이는 공개 테스트 통과만으로 최종 정답을 확정하기 어렵고, **모델의 보완 능력과 오류 탐지 능력을 함께 개선해야 함**을 보여주는 사례입니다.

### 3. MBPP80 — AR과 DARD의 상호보완성

**제공된 실험 요약 기준.** 기존 MBPP12와 겹치지 않는 80문제로 AR-only와 DARD-only를 비교했습니다. 이 결과에는 Hybrid 실행이 포함되지 않습니다.

| 지표 | AR only | DARD only |
| --- | ---: | ---: |
| 최종 테스트 통과 | **45/80 · 56.25%** | 32/80 · 40.00% |
| 누적 처리시간 | **174.29 s** | 221.26 s |
| 문제당 평균 처리시간 | **2.18 s** | 2.77 s |

| 정답 조합 | DARD 통과 | DARD 실패 | 합계 |
| --- | ---: | ---: | ---: |
| AR 통과 | 28 | 17 | 45 |
| AR 실패 | 4 | 31 | 35 |
| 합계 | 32 | 48 | 80 |

AR이 맞힌 45문제에 DARD만 맞힌 4문제를 더하면 **49/80 = 61.25%**입니다. 이는 두 단독 실행의 정답을 채점 후에 완벽히 고른다는 가정으로 계산한 **oracle 선택 상한**입니다. 실제 Hybrid 점수가 아니며, 향후 repair로 새 코드를 생성하는 모든 정책의 상한을 의미하지도 않습니다.

이 실험에서는 AR이 평균 정확도와 시간에서 우세했고, DARD만 해결한 4문제가 관찰되었습니다. 현재 결과가 제시하는 연구 과제는 그 차이를 최종 정답 없이 감지하고, 추가 호출 비용을 감당할 수 있는 정책으로 연결하는 것입니다.

## 실행 방법

### A. Windows에서 오케스트레이터 실행

필요 환경은 **Windows, Python 3.11 x64와 `py` launcher, CUDA 사용 가능한 NVIDIA GPU**입니다. 참조 환경은 RTX 5060 Ti 16GB입니다. 설치 스크립트는 PyTorch 2.7.1의 CUDA 12.8 wheel과 Transformers 4.51.3 등을 설치합니다. [설치 스크립트][windows-setup]

PowerShell에서 별도 디렉터리에 오케스트레이터 브랜치를 받습니다.

```powershell
git clone --branch orchestrator_v3 --single-branch https://github.com/03cherry03/hybrid-dard-code-agent.git hybrid-dard-orchestrator
Set-Location hybrid-dard-orchestrator
```

먼저 모델을 로드하지 않는 dry run으로 데이터와 실행 계획을 확인할 수 있습니다.

```powershell
py -3.11 code\scripts\run_windows_5060ti_12x5.py --dry-run
py -3.11 code\scripts\run_windows_5060ti_mbpp80.py --dry-run
```

실제 추론 환경을 준비하고 실행하려면 다음 명령을 사용합니다.

```powershell
.\setup_windows_5060ti.cmd
.\run_windows_5060ti_12x5.cmd --allow-local-code-execution
.\run_windows_5060ti_mbpp80.cmd --allow-local-code-execution
```

실제 실행은 생성된 Python 코드를 로컬 프로세스에서 실행합니다. OS sandbox를 제공하지 않으며 `--allow-local-code-execution`은 이를 허용하는 옵션입니다. 첫 실행에서는 캐시에 없는 모델을 다운로드할 수 있습니다.

MBPP80 대신 50문제로 실행하려면 다음과 같이 지정합니다.

```powershell
.\run_windows_5060ti_mbpp80.cmd --size 50 --allow-local-code-execution
```

각 실행의 결과는 `out/` 아래 새로운 실행 폴더에 기록됩니다. MBPP80의 재개·보고서 재생성 옵션은 [상세 안내][mbpp80-doc]와 실행기의 `--help`를 참고합니다.

### B. Linux에서 `main` 함수 평가 시작

이 경로는 **Linux + Conda + CUDA GPU**를 전제로 합니다. 기본 데이터 루트는 `/data/hybrid-dard`이며, 현재 setup 스크립트는 `/data/` 아래의 쓰기 가능한 경로를 요구합니다. Windows에서는 위의 전용 오케스트레이터 실행기를 사용합니다.

```bash
git clone --branch main --single-branch https://github.com/03cherry03/hybrid-dard-code-agent.git hybrid-dard-main
cd hybrid-dard-main

# 지원 suite 확인: 모델 추론 없음
python3 -B main.py --list-suites

# 환경·데이터·기본 모델 준비
source scripts/runtime_env.sh
bash scripts/setup_env.sh functions
python3 prepare_data.py --scope functions --download
"$HYBRID_DARD_ROOT/envs/inference/bin/python" scripts/download_models.py --download
python3 prepare_data.py --scope functions --verify
```

준비 후 HumanEval 5문제로 AR·native diffusion·DARD를 비교하는 예시입니다. 이 명령은 **실제 모델 추론과 코드 채점**을 수행하며, 보존 CE-only 결과를 재현하는 명령은 아닙니다.

```bash
bash scripts/run_functions.sh \
  --suites humaneval --limit 5 --repeats 1 --repairs 0 \
  --tokens 512 --standard-steps 64 --block-size 512 --dard-steps 64 \
  --runner local --output "$HYBRID_DARD_ROOT/results/main-smoke"
```

결과를 보존하려면 설정이 달라질 때마다 새 output 경로를 사용합니다. 4-GPU campaign, 진단, repository workflow 및 CE-only 학습·재평가는 [기존 상세 안내][main-ko]와 [CE-only bundle 안내][ce-bundle]를 참고합니다. 과거 실험의 GPU plan과 deadline은 당시 환경의 기록이므로 새 실험에 그대로 사용하지 않습니다.

### C. Linux H100에서 오케스트레이터 실행

`orchestrator_v3` 브랜치 루트에서 시작합니다. 모델·GPU 없이 생성될 실행 명령을 확인하려면:

```bash
DRY_RUN=1 PYTHON_BIN=python3 bash run_hybrid_profile_grade_h100_4gpu.sbatch
```

실제 서버 준비 명령은 다음과 같습니다.

```bash
bash setup_profile.sh init
bash setup_profile.sh env
bash setup_profile.sh datasets
bash setup_profile.sh hybrid-models
bash setup_profile.sh verify
```

`hybrid-models`는 이 프로필에 필요한 cpGRPO·Qwen 모델을 준비합니다. `.sbatch`의 partition·account·GPU 자원 설정을 사용 서버에 맞추고, **실제 CE LoRA adapter weight**를 준비한 뒤 제출합니다.

```bash
mkdir -p out
sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

기본은 Python·Rust·JavaScript·C++ 각 3문제, 총 12문제 × 5모드입니다. 언어별 별도 1문제의 DARD profiling도 수행합니다. 4개 GPU는 언어별 독립 추론에 사용되며 DDP 학습이 아닙니다. 전체 validation 273문제를 쓰려면 `LIMIT=0`을 지정합니다. [전체 실행 안내][linux-doc]

GitHub 소스 ZIP의 `adapter_model.safetensors`는 확인 당시 **134-byte Git LFS pointer**였습니다. 실제 가중치는 Git LFS로 가져오거나 보유한 원본에서 준비해야 하며, pointer 파일만으로 CE LoRA 추론을 실행할 수 없습니다. Windows MBPP12·80 기본 실행은 CE adapter를 사용하지 않습니다.

## 코드와 결과 파일

### `main`의 주요 경로

| 경로 | 역할 |
| --- | --- |
| [`main.py`][main-cli] | 함수 평가 CLI |
| [`models.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/models.py) | AR·diffusion 모델 로딩 및 생성 경로 |
| [`dard_decoder.py`][decoder], [`dard_attention.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/dard_attention.py), [`dard_model_adapter.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/dard_model_adapter.py) | DARD 상태 전이, attention, Dream adapter |
| [`datasets_code.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/datasets_code.py), [`evaluation.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/evaluation.py) | Task 구성, 공개 검사, 최종 평가 |
| [`scripts/`](https://github.com/03cherry03/hybrid-dard-code-agent/tree/main/scripts) | 환경 준비, 실험 실행, 학습, 재현 및 분석 |
| [`tests/`](https://github.com/03cherry03/hybrid-dard-code-agent/tree/main/tests) | decoder·평가·학습·실험 관리 관련 테스트 |
| [`artifacts/ce-only-r32-1200-v1/`][ce-bundle] | 보존 데이터, adapter 설정, manifest, 학습 메타데이터와 결과 보고서 |

### `orchestrator_v3`의 주요 경로

| 경로 | 역할 |
| --- | --- |
| [`code/orchestration/hybrid_orchestrator.py`][orchestrator-code] | 상태 관리, repair·fallback, 후보 선택과 최종 채점 |
| [`code/scripts/run_hybrid_orchestrator.py`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/code/scripts/run_hybrid_orchestrator.py) | 공통 오케스트레이터 CLI·실행·재개 |
| [`code/scripts/`](https://github.com/03cherry03/hybrid-dard-code-agent/tree/orchestrator_v3/code/scripts) | Windows demo·12×5·MBPP80 실행기와 결과 집계 |
| [`data/frozen/`](https://github.com/03cherry03/hybrid-dard-code-agent/tree/orchestrator_v3/data/frozen) | 보존 validation·holdout task |
| [`data/public_tests/windows_mbpp12_public_v2.json`](https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/data/public_tests/windows_mbpp12_public_v2.json) | 현재 MBPP12 공개 테스트와 명세 계약 |
| [`data/mbpp80/`](https://github.com/03cherry03/hybrid-dard-code-agent/tree/orchestrator_v3/data/mbpp80) | 80문제 catalog·유형 분류·선정 목록 |
| `data/models/` | CE LoRA adapter 설정·가중치 배치 위치 |
| `out/` | 새 실행의 로그·생성 코드·평가 결과 저장 위치 |

### 결과를 확인할 파일

| 파일 | 확인할 내용 |
| --- | --- |
| `experiment_manifest.json` | 문제 목록, 모델·정책·토큰 예산, 데이터 hash |
| `grade_table.csv` | 모드별 통과 수·통과율, 호출 수, 시간 |
| `case_comparison.csv` | 문제별 모델 간 정오답 차이, 선택 모델과 fallback |
| `public_feedback_table.csv` | MBPP12의 공개 실패·추가 호출·길이 재시도·동일 repair 중단 |
| `public_spec_contracts.csv`, `contract_group_table.csv` | MBPP12의 명세 계약과 명세 그룹별 결과 |
| `topic_comparison.csv`, `skill_comparison.csv` | MBPP80의 문제 유형·기술 태그별 비교 |
| `<mode>/case_results.jsonl` | 각 시도의 코드·진단·공개 피드백·최종 선택·채점 결과 |
| `aggregate_summary.json` | 실행기별 통합 집계 |

파일 구성은 실행기에 따라 다릅니다. 공개 결과를 남길 때는 표와 해당 실행의 manifest·문제별 로그를 함께 보존해야 수치와 조건을 다시 확인할 수 있습니다.

## 검증과 재현 범위

문서에 기술한 코드의 확인 기준은 `main`의 [`afc02ff`][main-commit]와 `orchestrator_v3`의 [`23ad1b1`][orch-commit]입니다. README 자체의 후속 커밋과 구분하기 위한 구현 기준입니다.

오케스트레이터 코드 점검에서는 다음 5개 모듈의 **CPU 단위 테스트 41개가 통과**했습니다. 공개·최종 피드백 분리, repair·fallback, 후보 보존, AR 길이 재시도, 반복 코드 감지, 데이터 선정 및 보고서 집계를 확인합니다.

```powershell
Set-Location code
py -3.11 -B -m unittest tests.test_hybrid_orchestrator tests.test_hybrid_gpu_reporting tests.test_orchestration_v3 tests.test_windows_mbpp12_public_tests tests.test_windows_mbpp80 -v
Set-Location ..
```

Linux에서는 `py -3.11 -B`를 `python3 -B`로 바꿉니다. MBPP12·80 dry run도 입력 구성과 실행 계획 확인에 사용했습니다. 이는 **실제 7B 모델의 GPU 추론·성능 검증과 별도**이며, CPU 테스트 통과로 결과표의 성능이 입증되는 것은 아닙니다. [패키지 검증 기록][validation-doc]

CE-only bundle은 데이터·설정·학습 메타데이터·집계 결과·hash를 보존합니다. 다만 모든 원시 생성 로그와 과거 학습 시점의 소스 바이트가 보존되어 있지는 않으며, 기존 adapter 재사용과 현재 trainer로 새로 학습하는 작업을 구분해야 합니다. [보존 범위][ce-bundle]

## 한계와 다음 단계

### 현재 해석의 한계

- **공개 검사의 탐지 범위:** 공개 테스트가 약하거나 문제 명세가 불충분하면 최종 오답을 미리 감지하지 못합니다. DARD의 높은 confidence도 기능적 정답을 보장하지 않습니다.
- **실험 간 조건 차이:** CE-only와 Windows 실험은 adapter·정밀도·토큰 예산·데이터가 다릅니다. Windows 안에서도 AR과 DARD의 생성 길이 예산이 다르므로 decoding 방법만의 효과로 해석하기 어렵습니다.
- **표본과 노출:** MBPP12는 정책 개발에 사용했고 MBPP80도 맞춤형 cohort입니다. 작은 범주별 표본과 단일 실행으로 일반적인 우위를 단정하지 않습니다.
- **시간의 정의:** CE-only 표는 평균 생성 시간, Windows 표는 누적 활성 처리시간입니다. 모델 로딩·큐 대기·모델 전환을 포함한 실제 서비스 지연과 별도로 보고합니다.
- **증거의 공개 범위:** CE-only 집계 기록은 저장소에 있지만, 위 Windows 요약의 원시 로그는 아직 포함되지 않았습니다.
- **구현 범위:** 현재 Hybrid 정책은 함수 수준입니다. 저장소 전체를 이해하고 여러 파일을 수정하는 planner/reviewer 에이전트는 향후 범위입니다.

### 다음 단계

1. **실험 증거 보존:** Windows V3·MBPP80의 manifest, 원시 로그, 집계표를 함께 공개하고 누락된 AR + repair 최종 통과 수를 확인합니다.
2. **오류 탐지 개선:** 최종 테스트를 사용하지 않는 공개 계약과 생성 진단을 개선하고, 탐지 성공과 실제 복구 성공을 분리해 평가합니다.
3. **DARD 완료 정책 비교:** stall 시 고신뢰 위치를 선택하는 정책, 남은 위치를 채우는 정책 등을 현재 completion fallback과 구분해 비교합니다. `incomplete`, verification, 정확도, 추가 forward 비용을 함께 기록합니다.
4. **조건을 고정한 비교:** token·시간 예산과 모델 구성을 명시한 ablation을 수행하고, 개발에 사용하지 않은 문제로 최종 평가합니다.
5. **규모와 기능 확장:** MBPP80에서 Hybrid를 별도로 평가하고, 더 큰 함수 benchmark와 여러 seed로 확장합니다. repository 수준 planner/reviewer는 별도 구현·평가 과제로 다룹니다.

## 상세 문서

| 문서 | 내용 |
| --- | --- |
| [`main/README_KO.md`][main-ko] | 기존 평가 framework·환경·4-GPU campaign 안내 |
| [`main/artifacts/ce-only-r32-1200-v1/`][ce-bundle] | CE-only 재사용·재현 bundle |
| [CE-only 상세 보고서][ce-report] | 학습 설정, 언어별 결과, 실패 분석 |
| [`orchestrator_v3/README.md`][orch-readme] | 통합 오케스트레이터 구성과 기본 실행 |
| [오케스트레이터 구현 안내][orchestrator-doc] | 공통 정책·상태·최종 채점 설계 |
| [Orchestration V3][v3-doc] | V3 변경점과 Windows MBPP12 실행 |
| [Public tests 설명][public-doc] | MBPP12의 공개 테스트 작성 원칙 |
| [Uncertainty routing][uncertainty-doc] | incomplete·confidence 기반 routing |
| [Windows MBPP80][mbpp80-doc] | 유형별 모델 비교와 결과 파일 |
| [Linux / H100 실행][linux-doc] | 4-GPU 제출·집계·profiling |
| [패키지 검증 기록][validation-doc] | 코드 점검과 검증 범위 |

## 참고 자료와 라이선스

- Wooje Park et al. **Dependency-Aware Revocable Decoding for Efficient Diffusion Large Language Model Inference.** arXiv:2608.26574, 2026. [논문][dard-paper]
- Qingyu Lu et al. **The Bitter Lesson of Diffusion Language Models for Agentic Workflows: A Comprehensive Reality Check.** ACL 2026. dLLM의 agentic workflow 한계를 다룬 배경 연구입니다. [논문][agent-paper]
- Apple. **DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation.** [공식 저장소](https://github.com/apple/ml-diffucoder) · [Instruct 모델][diffucoder-instruct] · [cpGRPO 모델][diffucoder-cpgrpo]
- Qwen. **Qwen2.5-Coder-7B-Instruct.** [공식 모델][qwen]
- Google Research. **MBPP — Mostly Basic Python Problems.** [공식 데이터](https://github.com/google-research/google-research/tree/master/mbpp)

현재 프로젝트 루트에는 별도의 `LICENSE` 파일이 없습니다. 모델·데이터·외부 코드의 라이선스와 사용 조건은 각 원출처를 따릅니다. 프로젝트 결과를 인용할 때는 저장소 URL과 사용한 브랜치·커밋·실험 설정을 함께 기록합니다.

[main]: https://github.com/03cherry03/hybrid-dard-code-agent/tree/main
[orch]: https://github.com/03cherry03/hybrid-dard-code-agent/tree/orchestrator_v3
[main-ko]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/README_KO.md
[main-cli]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/main.py
[decoder]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/dard_decoder.py
[ce-bundle]: https://github.com/03cherry03/hybrid-dard-code-agent/tree/main/artifacts/ce-only-r32-1200-v1
[ce-summary]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/artifacts/ce-only-r32-1200-v1/report/CE_ONLY_SUMMARY.md
[ce-report]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/artifacts/ce-only-r32-1200-v1/report/CE_ONLY_EXPERIMENT_REPORT_KO.md
[ce-json]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/artifacts/ce-only-r32-1200-v1/report/ce_only_summary.json
[data-accounting]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/main/artifacts/ce-only-r32-1200-v1/data/data_accounting.json
[orch-readme]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/README.md
[v3-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/README_ORCHESTRATION_V3.md
[linux-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/RUN_KO.md
[orchestrator-code]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/code/orchestration/hybrid_orchestrator.py
[orchestrator-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/code/docs/HYBRID_ORCHESTRATOR_KO.md
[uncertainty-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/README_UNCERTAINTY_ROUTING_KO.txt
[public-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/README_PUBLIC_TESTS_MBPP12.txt
[mbpp80-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/README_WINDOWS_MBPP80_KO.md
[mbpp80-list]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/data/mbpp80/MBPP80_problem_list.csv
[windows-setup]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/setup_windows_5060ti.cmd
[validation-doc]: https://github.com/03cherry03/hybrid-dard-code-agent/blob/orchestrator_v3/VALIDATION_REPORT_KO.md
[main-commit]: https://github.com/03cherry03/hybrid-dard-code-agent/commit/afc02ffa54460d3f5b21be1aa32534c329a14279
[orch-commit]: https://github.com/03cherry03/hybrid-dard-code-agent/commit/23ad1b1a93e2ce06dc64c26d94806be4b5e366a7
[dard-paper]: https://arxiv.org/abs/2608.26574
[agent-paper]: https://aclanthology.org/2026.acl-long.2036/
[diffucoder-instruct]: https://huggingface.co/apple/DiffuCoder-7B-Instruct
[diffucoder-cpgrpo]: https://huggingface.co/apple/DiffuCoder-7B-cpGRPO
[qwen]: https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct
