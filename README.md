# SO-101 Block Pick Simulator

SO-101 로봇으로 **왼쪽 견본과 같은 색인 오른쪽 블록 하나를 집는** MuJoCo 시연 수집 환경입니다. 탑뷰·그리퍼뷰 영상과 상태/동작을 함께 기록합니다.

![탑뷰 배치](docs/preview_top.png)

## macOS 실행

기존 `~/so101-sim` 폴더와 가상환경은 그대로 두고 별도 폴더로 받습니다.

```bash
git clone https://github.com/Dalzoo03/so101-block-pick-sim.git ~/so101-block-pick-sim
cd ~/so101-block-pick-sim
source ~/so101-sim/.venv312/bin/activate
python -m pip install -r requirements.txt
python hold_control.py --layout reference --target-color green
```

기존 가상환경이 없다면 Python 3.12로 `python3.12 -m venv .venv312` 후 `source .venv312/bin/activate`로 생성/활성화하세요.
가상환경 활성화 후 `python hold_control.py`를 씁니다. 이 프로그램은 GLFW 창을 직접 사용합니다. `mjpython -m mujoco.viewer`로 실행하지 않습니다.

## 작업 환경과 치수

설정은 `environment.json`에 있습니다. 수정 후 프로그램을 다시 실행하세요.

| 항목 | 현재값과 근거 |
|---|---|
| 로봇 | 공개 SO101 MJCF·메시, 원본 크기 1:1. 주요 관절 변환을 upstream과 대조 |
| 작업판 앞뒤 × 좌우 | 54 × 78cm, 제공된 줄자 사진 잠정 판독 |
| 오른쪽 가장자리 → 구분선 | 약 37.5cm, 사진 판독 |
| 왼쪽 영역 폭 | 40.5cm, 위 값으로 계산 |
| 탑 카메라 높이 | 82cm, 추정값 |
| 손목 카메라 | 그리퍼 로컬 좌표의 오른쪽으로 4cm 이동, 추정값 |

판매처의 외형 치수를 임의로 관절 길이나 도달 반경으로 사용하지 않았습니다. 사용한 모델의 주요 관절 원점 간 오프셋은 약 116mm, 135mm이며 모든 변환은 모델 XML에 들어 있습니다. [제품 사양·모델 치수 확인 근거](docs/geometry_sources.md)를 참고하세요.

로봇 표준 치수와 별개로, 판은 줄자 0점이 함께 보이지 않아 잠정값입니다. 블록 치수·베이스 위치·카메라 위치/각도/시야각은 아직 추정값이며 실측 디지털 트윈은 아닙니다.
좌표는 +X가 팔 앞쪽, +Y가 탑뷰 왼쪽, Z=0이 판 표면입니다. 오른쪽 블록 중심 영역은 X=14~26cm, Y=-24~-12cm입니다.

## 배치 및 조작

- 기본은 모든 관절 직접 조작입니다. 키를 누르고 있으면 계속 움직이며 Shift는 1/4 속도입니다.
- RED/YELLOW/BLUE/GREEN 버튼은 왼쪽 견본색만 바꿉니다. 오른쪽에는 네 색이 항상 하나씩 있습니다.
- RANDOM 버튼/J는 오른쪽 네 블록만 재배치합니다. 목표색과 팔 자세는 유지합니다.
- N은 팔 초기화와 네 블록 재배치, V는 견본색 순환입니다. 녹화 중에는 색/배치 변경을 차단합니다.
- 시작 자세는 낮게 접힌 [40,-91,94,14,0]도, 그리퍼는 닫힘입니다. 그림자는 끕니다.

| 키 | 기본 관절 모드 |
|---|---|
| A / D | shoulder_pan |
| W / S | shoulder_lift |
| R / F | elbow_flex |
| Q / E | wrist_flex |
| Z / X | wrist_roll |
| O / C | 집게 열기 / 닫기 |
| M | 관절 / 직교좌표 모드 전환 |
| 1 / 2 / 3 | 탑뷰 / 그리퍼뷰 / 자유시점 |
| T | 녹화 시작 / 미분류 종료 |
| K / B | 성공 / 실패 저장 |
| P / Esc | 일시정지 / 종료 |

직교좌표 모드에서는 W/S가 X, A/D가 Y, R/F가 Z, Q/E·Z/X가 손목 방향을 조절합니다. 현재 자세가 작업 영역 밖이면 관절 모드로 먼저 이동해야 합니다. 관절 속도는 0.8rad/s, 직교좌표 속도는 75mm/s입니다.
자유시점은 왼쪽 드래그로 회전, 스크롤로 확대합니다. 창이 포커스를 잃으면 물리와 녹화를 일시정지합니다. 접힌 시작 자세에서는 손목 카메라가 판 가장자리나 바깥을 볼 수 있습니다.

## 데이터 수집

1. 견본색을 선택하고 RANDOM으로 배치를 만듭니다.
2. T로 녹화를 시작하고, 같은 색인 오른쪽 블록 하나를 집어 올립니다.
3. 성공이면 K, 실패이면 B로 끝냅니다.

기본 지시문은 모든 색에서 동일합니다.

> Pick up the block on the right that matches the reference block on the left.

색 정답을 지시문에 넣지 않으며 화면 버튼/글자는 녹화 영상에 합성되지 않습니다. 목표색은 metadata에 따로 저장합니다.
녹화는 `recordings/` 아래 두 MP4(640×480, 20fps), `trajectory.npz`(6개 상태/절대 목표 관절값, rad), `metadata.json`입니다. metadata에는 사용한 환경 설정도 남습니다.
현재 출력은 자체 형식입니다. `export_lerobot.py`가 별도 LeRobot 변환기로 포함되어 있지만 실제 설치된 최신 LeRobot에서의 변환은 검증하지 않았습니다. 서로 다른 태스크의 데이터는 구분해 사용하세요.

배치 검사는 접근 높이 10cm와 집기 높이 12mm에서 TCP 위치 오차 4mm 미만인 IK 도달성을 확인합니다. 충돌 없는 경로나 실제 집기 성공을 보증하지는 않습니다. 이 프로젝트는 시연 수집 환경이며 SmolVLA 학습이나 강화학습이 자동으로 실행되지는 않습니다.

## 검증

```bash
python -m unittest discover -s tests -v
python verify_environment.py
```

Linux 헤드리스 환경에서는 앞에 `MUJOCO_GL=egl`을 지정할 수 있습니다. macOS에서는 지정하지 마세요.
검증 범위: 판 크기/구분선, 랜덤 배치 간격/도달성, 색 변경과 재배치 시 보존되는 상태, 물리 진행, 두 카메라 렌더링, 버튼/속도 설정. macOS GUI 키 입력은 별도 확인이 필요합니다.

## 출처와 라이선스

- 기반: 사용자가 제공한 `so101-sim.zip`의 `so101_keyboard_lab`. 실행 소스·환경 변경을 통합했습니다.
- 로봇 모델: [MuJoCo Menagerie / robotstudio_so101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101), TheRobotStudio SO101 기반, Apache-2.0. 원본 라이선스는 `model/LICENSE`에 보존했습니다.
- 가상환경·녹화·캐시·중복 Menagerie 체크아웃과 실험 원본 사진은 포함하지 않습니다. 실제 로봇 제어 코드가 아니며 시뮬레이션 관절값을 실제 기기에 바로 적용하면 안 됩니다.
