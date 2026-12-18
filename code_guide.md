# 코드에서 확인할 부분

발표할 때 볼 수 있도록 제출 ZIP에서 핵심 파일 네 개를 원본 그대로 복사했다. 아래 링크는 해당 함수로 이동한다. 실행에는 원래 폴더 구조와 의존성이 필요하다. 시연은 [Live04 저장소](https://github.com/jiwonpark01/reforcement-Termproject-K1-live/tree/d70f6c34c243ef84654a562ffcf66ed5670baa8f)를 사용한다.

## 1. 학습 환경과 보상

| 제출본 기준 위치 | 확인할 동작 |
|---|---|
| [exp16/train.py · Hurdles](code/train.py#L22-L48) | 박스 형태의 허들을 학습 타일에 배치한다. 고정 높이 0.143m를 확인한다. |
| [exp16/train.py · configure](code/train.py#L49-L79) | 제공된 계단 태스크 설정을 불러와 지형, 발 높이 목표, 학습을 재개할 모델과 갱신 횟수를 지정한다. |
| [exp22/train22.py · configure](code/train22.py#L11-L33) | EXP16의 A와 C 설정을 B와 D로 이어 받아 허들 열 비율을 50%로 바꾼다. 20열 중 평지 5열, 계단 5열, 허들 10열인지 검사한다. |

원래 발 높이 함수는 공식 프로젝트의 하위 모듈에 있는 `third_party/cyclo_mjlab_locomotion/src/cyclo_mjlab_locomotion/velocity/mdp/rewards.py`의 `feet_clearance_above_stance`다. 계단 태스크가 함수를 선택하고 실험 설정에서 `foot_clearance`의 `target_height`를 바꾼다. PPO 알고리즘 자체와 물리 엔진은 배포된 구현을 사용했다.

## 2. 실제 한 스텝의 흐름

1. [드라이버](code/k1_live.py#L13-L28)가 기본 경로에서 험지와 허들 접근 속도를 설정한다. [축구 제어와 평지 속도](code/k1_live.py#L29-L105)는 경로와 현재 상태에 따라 명령을 조절한다.
2. [Gate.command](code/k1_live.py#L107-L121)는 허들 복귀 구간인지, 가로 범위 안인지, 첫 허들 1.5m 앞을 지났는지 확인한다. 조건을 만족하면 전환 상태를 켠다.
3. [Mixer](code/k1_live.py#L122-L142)는 두 액터가 낸 행동을 `torch.lerp`로 선형 보간한다. 전환이 시작된 환경마다 별도 카운터를 쓴다.
4. [make_policy와 make_driver](code/k1_live.py#L143)는 일반 모델과 허들 모델을 불러오고 각 환경의 전환 상태를 연결한다. 실시간 시연용 상승 속도는 [0.4m/s](code/k1_live.py#L97-L105)다.

## 3. 뒷발 접촉과 자세 회복

[exp24/analyze24.py의 read](code/analyze24.py#L13-L88)에서 발 궤적과 접촉 구간을 읽고, 힘과 몸통 움직임을 집계한다. 발 접촉은 5ms, 자세는 20ms 간격이다. 최대 접촉력은 첫 측면 접촉 이후 100ms 창, 최대 몸통 각속도는 마지막 측면 접촉 이후 0.5초 창을 사용한다.

[요약 함수](code/analyze24.py#L89-L120)에서 같은 시드·주행 번호·허들 번호로 접촉을 짝짓는다. [집계표](data/exp24.csv)의 B·D 열은 각 조건의 중앙값이고 paired_delta는 쌍별 차이의 중앙값이다.

## 4. 시연과 검증을 구분하기

시연 모델은 일반 5346, 허들 5844(D)다. EXP27의 5846은 기본 정책을 더 학습한 대조군으로 시연에 쓰지 않는다. [실험별 계보](history.md)와 [발표 숫자 재계산 코드](data/check.py)를 함께 확인한다.
