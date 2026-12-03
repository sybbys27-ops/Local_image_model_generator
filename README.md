# Local Image Model Generator

Python + Tkinter + Diffusers 기반의 로컬 이미지 생성 테스트 GUI입니다.

현재 프리셋 모델:
- **SDXL-Turbo** — 빠른 이미지 생성 테스트
- **Playground v2.5** — 1024×1024 고품질 이미지 생성 테스트
- **Juggernaut XL v9** — 실사 이미지 생성
- **RealVisXL V5.0** — 실사 이미지 생성
- **Custom Diffusers** — PC에 저장된 Diffusers 형식 모델 폴더 직접 선택

---

## 설치 및 실행 가이드 (Windows PowerShell)

### 0. 사전 준비

- Windows 10/11 64비트, Git, Python 3.12 64비트 (Tkinter 포함 권장)
- CUDA 12.8용 PyTorch와 호환되는 NVIDIA GPU 및 드라이버
- 인터넷 연결 (최초 라이브러리 설치 및 모델 다운로드)
- 충분한 SSD 여유 공간: 가상환경 및 pip 캐시 외에 SDXL 계열 FP16 모델당 약 7 GB의 저장 공간이 필요합니다. 다운로드 중 임시 공간이 추가로 필요할 수 있습니다.
- 테스트 환경: Windows 11, RTX 5060 Ti 16 GB VRAM. 다른 GPU에서는 호환성 및 VRAM 용량에 따라 실행 여부가 달라집니다. 현재 앱은 CPU 전용 실행을 지원하지 않습니다.

Git과 Python을 설치한 뒤 PowerShell에서 확인합니다.

```powershell
git --version
py -3.12 --version
nvidia-smi
```

### 1. Git으로 다운로드 및 동기화

#### 처음 설치하는 PC

프로젝트를 저장할 상위 폴더에서 실행합니다.

```powershell
git clone https://github.com/sybbys27-ops/Local_image_model_generator.git
cd Local_image_model_generator
git fetch origin
git switch --track origin/feature/compact-ui-negative-presets
git branch --show-current
```

마지막 명령의 결과는 다음과 같아야 합니다.

```text
feature/compact-ui-negative-presets
```

또는 처음부터 원하는 브랜치를 다운로드할 수 있습니다. 위 방법을 이미 실행했다면 다시 clone할 필요는 없습니다.

```powershell
git clone -b feature/compact-ui-negative-presets https://github.com/sybbys27-ops/Local_image_model_generator.git
cd Local_image_model_generator
```

#### 이미 설치한 PC에서 최신 코드 받기

프로젝트 폴더에서 앱을 종료한 뒤 실행합니다.

```powershell
git status
git fetch origin
git switch feature/compact-ui-negative-presets
git pull --ff-only origin feature/compact-ui-negative-presets
```

로컬에 해당 브랜치가 아직 없다면 최초 1회만 git switch --track origin/feature/compact-ui-negative-presets 를 실행합니다. 로컬 수정 사항이 있다면 먼저 확인하고 필요한 변경사항을 별도로 보관하거나 커밋합니다. --ff-only가 실패하면 브랜치가 갈라진 상태일 수 있으므로 강제로 덮어쓰지 않습니다.

| 명령어 | 역할 |
|---|---|
| git clone | GitHub 저장소를 처음 PC에 복제 |
| git fetch origin | 원격 브랜치 및 최신 커밋 정보 가져오기 (작업 파일은 그대로) |
| git switch | 작업할 브랜치 선택 |
| git pull --ff-only | 원격 변경사항을 현재 브랜치에 반영 (fast-forward만 허용) |
| git status | 현재 브랜치 및 로컬 변경사항 확인 |

현재 업그레이드 버전은 feature/compact-ui-negative-presets 브랜치에 있습니다. main 브랜치와 혼동하지 않도록 주의합니다.

### 2. Python 가상환경 생성 및 라이브러리 설치

프로젝트 폴더에서 최초 1회 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable); print('Virtual environment:', sys.prefix != sys.base_prefix)"
```

PowerShell 앞에 (.venv)가 나타나고 Python 경로가 프로젝트의 .venv\Scripts\python.exe이며 Virtual environment: True 인지 확인합니다.

PowerShell 실행 정책으로 활성화가 차단된 경우, 현재 PowerShell 세션에만 허용한 뒤 다시 활성화합니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

가상환경이 맞는지 확인한 후 requirements.txt를 설치합니다.

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

requirements.txt는 기존 테스트 환경에서 저장한 라이브러리 버전 목록입니다. torch==2.11.0+cu128 및 torchvision==0.26.0+cu128을 설치하기 위해 CUDA 12.8용 PyTorch 패키지 인덱스를 추가합니다. 다른 Python 버전이나 GPU 환경에서는 동일한 패키지 설치 및 실행이 보장되지 않습니다.

주요 라이브러리 확인:

```powershell
python -m pip list | Select-String "torch|diffusers|transformers|accelerate|safetensors|huggingface|pillow"
```

가상환경을 이미 설치했다면 매번 다시 생성할 필요가 없습니다. requirements.txt가 변경되었을 때만 설치 명령을 다시 실행하면 됩니다.

### 3. GPU 인식 확인

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

테스트 환경의 출력 예:

```text
2.11.0+cu128
True
NVIDIA GeForce RTX 5060 Ti
```

False가 나오면 앱을 실행하기 전에 NVIDIA 드라이버, CUDA 지원 PyTorch 버전 및 가상환경 경로를 확인합니다.

### 4. 앱 실행 및 첫 이미지 생성

```powershell
python Local_image_model_generator.py
```

1. Model Preset에서 모델을 선택합니다. 처음에는 SDXL-Turbo를 추천합니다.
2. Load Model을 누릅니다. 최초에는 huggingface_hub를 통해 필요한 모델 파일이 다운로드되며, Status에 모델 로딩 완료가 나타날 때까지 기다립니다.
3. Prompt에 예를 들어 A cute puppy sitting in a garden, realistic photograph 를 입력합니다.
4. 기본 해상도, Steps, Guidance를 유지하고 Negative Prompt는 비워둡니다.
5. Generate를 누릅니다. Open Output Folder에서 결과를 확인합니다.

모델 파일은 Git 저장소나 requirements.txt에 포함되지 않습니다. 같은 Windows 사용자 계정과 동일한 Hugging Face 캐시 경로를 사용하는 여러 가상환경은 이미 다운로드한 모델을 재사용할 수 있습니다. 다른 PC에서는 최초 모델 로딩 시 별도로 다운로드합니다.

기본 캐시: %USERPROFILE%\.cache\huggingface\hub

다음 실행부터는 프로젝트 폴더에서 가상환경 활성화 후 앱 실행만 하면 됩니다.

```powershell
.\.venv\Scripts\Activate.ps1
python Local_image_model_generator.py
```

앱을 종료한 뒤 가상환경에서 나오려면 deactivate 를 실행합니다. .venv, outputs, 모델 캐시 및 개인 환경 백업 파일은 Git에 올리지 않는 것을 권장합니다.

---

## 기본 사용 순서

1. **Model Preset**에서 모델을 선택합니다.
2. **Load Model**을 눌러 모델을 GPU에 로드합니다.
3. **Prompt**에 생성할 이미지를 설명합니다.
4. 필요하면 **Negative Prompt**와 각 설정값을 조정합니다.
5. **Generate**를 눌러 이미지를 생성합니다.
6. 생성된 이미지는 지정한 **Save** 폴더에 저장됩니다.

같은 파일명이 이미 존재하면 자동으로 다음과 같이 저장됩니다.

```
output.png
output_001.png
output_002.png
...
```

---

# 설정 사용법

## 1. Prompt

생성하고 싶은 이미지의 내용을 입력합니다.

예:

```
A dramatic canyon landscape at sunset, realistic photograph
```

**Clear Prompt**는 입력창을 비우고, **Paste (Ctrl+V)**는 클립보드의 텍스트를 커서 위치에 붙여넣습니다.

프롬프트가 구체적일수록 인물, 배경, 조명, 날씨, 카메라 구도 등을 더 명확하게 지정할 수 있습니다.

---

## 2. Negative Prompt

이미지에서 나오지 않았으면 하는 요소를 입력합니다.

기본값은 공란(0. 없음)입니다. 드롭다운에서 1~9번 분야별 Negative Prompt를 선택하면 입력창에 해당 내용이 들어갑니다. 선택 후 직접 수정할 수도 있습니다.

예를 들어 인물 이미지에서 흐림, 중복 인물, 비정상적인 신체 표현 등을 줄이고 싶을 때 사용할 수 있습니다.

- **Playground v2.5, Juggernaut XL v9, RealVisXL V5.0**: 사용 가능
- **SDXL-Turbo**: 현재 GUI에서는 Negative Prompt를 사용하지 않음

필요하지 않으면 비워두어도 됩니다.

---

## 3. Model Preset

| 모델 | 해상도 | Steps | Guidance | 기본 파일명 |
|---|---|---:|---:|---|
| SDXL-Turbo | 512×512 | 4 | 0.0 | SDXL-Turbo.png |
| Playground v2.5 | 1024×1024 | 50 | 3.0 | playground.png |
| Juggernaut XL v9 | 1024×1024 | 35 | 5.0 | Juggernaut-XL-v9.png |
| RealVisXL V5.0 | 1024×1024 | 30 | 4.0 | RealVisXL_V5.0.png |

Model은 왼쪽, Settings는 오른쪽에 배치되어 있습니다.

### SDXL-Turbo

기본 설정:

```
Resolution : 512 × 512
Steps      : 4
Guidance   : 0.0
```

특징:
- 생성 속도가 매우 빠름
- 간단한 테스트와 시안 생성에 적합
- 적은 Steps로 동작
- 인물 얼굴이나 복잡한 장면의 정밀도는 제한될 수 있음

### Playground v2.5

기본 설정:

```
Resolution : 1024 × 1024
Steps      : 50
Guidance   : 3.0
```

특징:
- SDXL-Turbo보다 생성 시간이 길지만 세부 표현이 좋음
- 인물, 풍경, 실사풍 이미지 비교 테스트에 적합
- 1024×1024를 기본으로 사용

---

## 4. Change Model

PC에 이미 저장된 **Diffusers 형식 모델 폴더**를 직접 선택합니다.

선택한 폴더 안에 반드시 다음 파일이 있어야 합니다.

```
model_index.json
```

예:

```
models--stabilityai--sdxl-turbo
└─ snapshots
   └─ <긴 해시 폴더>
      ├─ model_index.json
      ├─ scheduler
      ├─ text_encoder
      ├─ text_encoder_2
      ├─ tokenizer
      ├─ tokenizer_2
      ├─ unet
      └─ vae
```

이 경우 **긴 해시 폴더 자체**를 선택합니다.

현재 `Change Model` 기능은 다음 형식은 직접 지원하지 않습니다.

- GGUF 단일 파일
- 단일 `.safetensors` 체크포인트 파일

---

## 5. Width / Height

생성 이미지의 가로·세로 크기입니다.

권장 기본값:

```
SDXL-Turbo      : 512 × 512
Playground v2.5 : 1024 × 1024
Juggernaut XL v9: 1024 × 1024
RealVisXL V5.0  : 1024 × 1024
```

해상도를 높이면 이미지 생성 시간과 VRAM 사용량이 증가합니다.

---

## 6. Steps

이미지를 점진적으로 만들어가는 반복 횟수입니다.

쉽게 말하면:

> Steps가 많을수록 모델이 이미지를 다듬는 횟수가 늘어납니다.

현재 기본값:

```
SDXL-Turbo      : 4
Playground v2.5 : 50
Juggernaut XL v9: 35
RealVisXL V5.0  : 30
```

### Auto
선택한 프리셋 모델의 권장 Steps를 자동 사용합니다.

### Custom
사용자가 Steps 값을 직접 입력합니다.

Playground v2.5에서는 예를 들어:

```
20 Steps → 더 빠름
50 Steps → 기본 품질
```

처럼 비교할 수 있습니다.

Steps를 지나치게 높인다고 항상 품질이 계속 좋아지는 것은 아닙니다.

---

## 7. Guidance

프롬프트를 얼마나 강하게 따라갈지를 조절하는 값입니다.

쉽게 말하면:

> 낮으면 모델이 조금 더 자유롭게 표현하고, 높으면 프롬프트를 더 강하게 따르려는 경향이 생깁니다.

Playground v2.5 기본값:

```
Guidance = 3.0
```

일반적인 테스트 감각:

```
2 ~ 3   : 자연스럽고 자유로운 표현
3 ~ 5   : 프롬프트와 자연스러움의 균형
5 이상  : 프롬프트 영향이 더 강해짐
```

너무 높이면 색감, 명암, 형태가 과장되거나 부자연스러워질 수 있습니다.

SDXL-Turbo는 기본값 `0.0`을 사용합니다.

---

## 8. Seed

Seed는 이미지 생성의 **랜덤 시작점을 정하는 번호**입니다.

예:

```
12345
999
8432
12
```

숫자 자체에 특별한 의미는 없습니다.

### 같은 Seed를 사용하는 경우

다음 조건이 같으면 거의 같은 이미지를 다시 재현할 수 있습니다.

- 같은 모델
- 같은 Prompt
- 같은 Negative Prompt
- 같은 Seed
- 같은 Width / Height
- 같은 Steps
- 같은 Guidance

예:

```
Prompt : A dramatic canyon landscape at sunset
Seed   : 12345
```

GPU, 라이브러리 버전, 모델 파일 및 실행 환경에 따라 픽셀 단위로 동일한 결과가 보장되지는 않습니다.

다음 날 프로그램을 다시 실행해도 같은 설정과 `Seed 12345`를 사용하면 같은 생성 시작점을 다시 사용할 수 있습니다.

### Seed를 유지하고 Prompt 일부만 변경

예:

```
Seed = 12345

sunset
↓
moonlight
↓
stormy weather
```

같은 Seed를 유지하면 협곡의 큰 구도나 배치가 비슷하게 유지되면서 조명이나 날씨 같은 프롬프트 요소가 변하는 경우가 있습니다.

단, Seed가 기존 이미지를 직접 저장하거나 참조하는 것은 아닙니다. 프롬프트를 크게 바꾸면 같은 Seed라도 전혀 다른 이미지가 생성될 수 있습니다.

### Seed를 비워두는 경우

현재 프로그램에서는 Seed 칸이 비어 있으면 별도의 고정 Generator를 사용하지 않기 때문에 매번 새로운 랜덤 결과가 생성됩니다.

**주의:** 현재 버전은 Seed를 비워두고 생성했을 때 내부에서 사용된 랜덤 Seed 값을 GUI에 표시하거나 저장하지 않습니다.

따라서 마음에 드는 장면을 나중에 재현하고 싶다면 생성 전에 Seed 숫자를 직접 입력하는 것이 좋습니다.

---

## 9. Filename

저장할 이미지 파일명을 지정합니다. 모델 프리셋 선택 시 해당 모델의 기본 파일명이 자동으로 입력되며, 직접 변경할 수 있습니다. Custom Diffusers는 선택한 폴더명을 사용합니다.

예:

```
output.png
canyon.png
test01.png
```

파일명이 `.png`로 끝나지 않으면 자동으로 `.png`가 추가됩니다.

같은 이름의 파일이 이미 있으면 기존 파일을 덮어쓰지 않고 번호를 자동 증가시킵니다.

---

## 10. Save

생성 이미지를 저장할 폴더를 지정합니다.

기본값:

```
./outputs
```

**Browse** 버튼으로 다른 폴더를 선택할 수 있습니다.

**Open Output Folder** 버튼을 누르면 현재 저장 폴더를 Windows 탐색기로 엽니다.

---

# 추천 테스트 방법

모델이나 설정값의 영향을 비교하려면 한 번에 하나의 값만 바꾸는 것이 좋습니다.

예를 들어 같은 Prompt와 Seed를 유지한 상태에서:

```
Steps 50 → 20
```

또는:

```
sunset → moonlight
```

처럼 하나만 변경하면 Steps, Guidance, Prompt가 결과에 어떤 영향을 주는지 쉽게 비교할 수 있습니다.

---

# 현재 사용 환경

이 프로그램은 CUDA GPU를 사용하는 로컬 실행을 기준으로 작성되어 있습니다.

주요 라이브러리:

```
Python
PyTorch
Diffusers
Transformers
Accelerate
Safetensors
Tkinter
Pillow
```

모델은 Hugging Face의 Diffusers 형식으로 로드되며, 프리셋 모델을 처음 사용할 때 필요한 파일이 Hugging Face 캐시에 다운로드됩니다.

기본 캐시 위치 예:

```
C:\Users\<사용자명>\.cache\huggingface\hub
```

---

## 현재 제한사항

- Seed 자동 생성 번호 표시/기록 기능 없음
- Image-to-Image 기능 없음
- Inpainting 기능 없음
- GGUF 직접 로딩 기능 없음
- 단일 safetensors 체크포인트 직접 선택 기능 없음

현재 버전은 **Text-to-Image 모델의 기본 생성 설정과 Seed / Steps / Guidance 차이를 직접 테스트하는 용도**에 초점을 맞추고 있습니다.
