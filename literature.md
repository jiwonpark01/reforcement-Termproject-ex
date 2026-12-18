# 선행연구에서 가져온 질문

실험 순서와 자료를 읽은 순서는 다르다. 특히 정책 전환 논문은 관련 실험을 진행한 후 설계를 되짚는 데 활용했다. 아래는 재현 실험 목록이 아니라 프로젝트와 연구의 공통점 및 차이점이다.

## 1. 시각 없이 계단에 적응할 수 있는가

[Blind Bipedal Stair Traversal via Sim-to-Real Reinforcement Learning](https://arxiv.org/pdf/2105.08328) · Siekmann 등, 2021 · Figure 4

Cassie에서 계단 학습을 한 순전파 정책과 LSTM 정책, 평지만 학습한 LSTM을 비교했다. 계단 LSTM의 전체 성공 가능성이 가장 높았지만 접근 속도와 오르내리는 방향도 영향을 줬다.

- **K1에서 본 것** — EXP02·11에서 계단 학습 높이 범위를, EXP04·05·07·23에서 속도를 바꿨다. EXP21은 여러 시점의 관측을 연결한 MLP를 시험했다.
- **구분할 것** — Cassie의 최적 속도를 K1에 복사하지 않았다. 관측을 연결하는 방법과 LSTM은 다르다. K1에서 LSTM의 우열을 검증하지 못했다.

## 2. 정책이 여러 개라면 언제 전환해야 하는가

[Learning When to Switch: Composing Controllers to Traverse a Sequence of Terrain Artifacts](https://arxiv.org/abs/2011.00440)

지형별 제어기를 조합할 때 현재 상태에서 목적 제어기로 성공적으로 전환할 가능성을 추정하는 방법을 다룬다. 한 정책에서 잘 걷는 상태가 다른 정책의 좋은 출발 상태라는 보장은 없다.

- **K1에서 본 것** — EXP12~15에서 일반 유지, 특화 유지, 전환 및 보간을 비교했다. 코스를 아는 상황에서 위치 조건과 고정 시간 보간을 사용했다.
- **구분할 것** — 전환 성공 확률을 예측하는 신경망을 구현하지 않았다. 1.5m와 1.5초는 각각 프로젝트의 거리와 시간 설정이다.

## 3. 장애물을 학습 환경에 넣어야 하는가

[Humanoid Parkour Learning](https://arxiv.org/abs/2406.10759)

여러 장애물과 이동 기술을 학습하는 연구다. 여기에서 참고할 질문은 평지나 계단 보행을 잘하는 정책이 다른 형태의 장애물까지 넘을 수 있는가이다.

- **K1에서 본 것** — EXP06에서 허들 지형을 추가했고 EXP20·22에서 경험 비중을 바꿨다.
- **구분할 것** — 같은 시각 기반 방법을 구현하지 않았다. 허들 비율 50%와 목표 18cm는 프로젝트에서 비교한 설정이다.

## 4. 뒷발 간섭을 발 높이 하나로 설명할 수 있는가

[Strategies for Humanoid Robots to Dynamically Walk over Large Obstacles](https://homepages.laas.fr/ostasse/TROSteppingOver.pdf#page=5) · Figure 5

장애물을 넘는 동작에는 골반 회전과 상체 움직임도 관여한다. EXP17에서 기울기 보상 완화를 시도했고 EXP19·24에서 접촉 직후의 몸통 각속도와 회복을 측정했다. 이 논문은 궤적 계획 연구이며 우리 보상 목표와 회복 판정 기준은 직접 정한 값이다.

## 5. 학습이 잘됐다는 판단은 무엇으로 하나

[PPO 원 논문](https://arxiv.org/abs/1707.06347) · [ManiSkill PPO 구현](https://github.com/haosulab/ManiSkill/blob/main/examples/baselines/ppo/ppo.py) · [Stable-Baselines3 평가 콜백](https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html)

PPO는 학습 환경의 보상에 따라 정책을 갱신한다. 다른 구현에서 제공하는 주기적 평가와 최고 모델 저장을 참고했다. K1에서는 MJLab과 RSL-RL로 학습한 뒤 저장된 체크포인트를 공식 코스에서 비교했다. 학습 중 자동 조기 종료를 적용한 실험은 아니다.
