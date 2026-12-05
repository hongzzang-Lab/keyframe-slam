# 설계 노트: 논문과 같은 점 / 단순화한 점

## 좌표계
- pose는 `T_wc`(카메라 → 월드, 4×4). PnP 결과는 `T_cw`라서 `inv_T`로 뒤집어 저장합니다.
- 카메라 좌표는 OpenCV 관례를 따릅니다(+z 앞, +y 아래). Habitat의 GT pose(OpenGL 관례)는 **평가에만** 쓰고, ATE는 위치만 Sim(3) 정렬로 비교하므로 회전 관례 차이가 결과에 영향을 주지 않습니다.

## 프레임 처리 순서 (`Tracker.step`)
1. 특징점과 descriptor 추출 (ALIKED / ORB)
2. 후보 지도점 = Temporal ∪ Spatial
3. mutual nearest neighbour 매칭 (cosine ≥ `min_sim`)
4. P3P-RANSAC + LM 정제. **유효 조건: inlier ≥ 40, 비율 ≥ 20%** (논문 Supp. B)
5. 키프레임 판단. 해당되면 depth 추론 → 스케일 맞춤 → 새 지도점 추가
6. 버퍼에 참조 키프레임(지도점을 가장 많이 공유한 키프레임) 기록

### 추가한 안전장치 (논문에 없음)
- **late promote**: 키프레임 조건에 걸리기 전에 추적이 갑자기 끊기면(모퉁이를 도는 경우 등), 직전에 잘 추적된 프레임을 뒤늦게 키프레임으로 만들고 다시 시도합니다.
- **relocalization 단순화**: 그래도 실패하면 지도 전체와 매칭합니다. 논문은 MegaLoc 기반입니다.

## 키프레임 규칙 (`keyframe.py`)
| 규칙 | 구현 | 논문과의 차이 |
|---|---|---|
| inlier < 100 | 그대로 | 없음 |
| 분포 < 0.35 | `hull(inlier 키포인트) / hull(전체 키포인트)` | 분모를 원문에서 확인하지 못해 "전체 키포인트 hull"로 정함 |
| KL ≥ 1 | 현재·직전 프레임의 "inlier 지도점이 어느 키프레임에서 보였는지" 히스토그램 사이의 KL | 히스토그램 정의는 우리 해석 |

## 키프레임에서 지도점 만들기 (`Tracker._make_keyframe`)
1. depth 백엔드가 키포인트 위치의 깊이 z와 신뢰도를 반환
2. `backproject`로 카메라 좌표 3D 점 생성
3. **스케일 맞춤**: 이미 지도점과 매칭된 키포인트에서 `z_map / z_pred`의 **중앙값**을 배율로 사용. 논문은 "기존 지도점에 가장 잘 맞는 배율"이라고만 설명하므로, 이상치에 강한 중앙값을 골랐습니다.
4. `T_wc`로 월드 좌표 변환 후, 매칭되지 않은 키포인트만 새 지도점으로 추가
5. 매칭된 지도점의 descriptor는 최신 관측으로 갱신 (논문 Sec. 3.1)

## Spatial query 단순화
논문은 점유된 셀을 영상에 **래스터화**해 실제로 보이는지 확인합니다. 여기서는 **셀 중심만 투영**해서, 앞쪽에 있고 이미지(여유 10%) 안에 들어오는 셀을 거리순으로 최대 200개 고릅니다.

## Umeyama 유도 (평가에 사용)
목표: `min Σ‖Q_i − (s R P_i + t)‖²`
1. 중심 빼기: `p_i = P_i − μ_P`, `q_i = Q_i − μ_Q` → 이동 t가 사라짐
2. 교차공분산 `Σ = (1/n) Σ q_i p_iᵀ = U D Vᵀ` (SVD)
3. 회전 `R = U S Vᵀ`, 반사 방지를 위해 `det(U)det(V) < 0`이면 `S = diag(1,1,−1)`
4. 배율 `s = tr(D S) / σ_P²`, 여기서 `σ_P² = (1/n) Σ‖p_i‖²`
5. 이동 `t = μ_Q − s R μ_P`

## 평가: 키프레임 vs 전체 프레임
SLAM-MER 공개 실행 파일은 **키프레임 pose만** 저장했고, 논문은 평가 대상이 키프레임인지 전체 프레임인지 명시하지 않습니다. 그래서 이 레포는 `traj_all.txt`와 `traj_kf.txt`를 모두 저장하고, ATE도 둘 다 계산합니다.

## 추가 기능 (2026-12-05, TUM fr1 실험 후)
모두 `configs/default.yaml`의 `tracker:` 또는 `--set`으로 켜고 끕니다. 기본값은 예전 동작과 같습니다.

### 초기화 품질 기준과 재초기화 (`init_min_points`, `reinit_lost`)
fr1_rpy는 첫 프레임에서 신뢰할 수 있는 depth 점이 100개뿐이라, 이후 inlier가 40개를 넘지 못해 722프레임이 모두 lost였습니다.
- `init_min_points`: 초기 키프레임의 유효 depth 점이 이보다 적으면 그 프레임을 건너뛰고 다음 프레임으로 초기화합니다. 300은 fr1_desk2(252점) 시작을 5프레임 늦춰 궤적이 바뀌었으므로 200을 씁니다.
- `reinit_lost`: 지도가 아직 초기 키프레임 하나뿐인데 이 횟수만큼 연속 lost면 지도를 버리고 다시 초기화합니다.

### 키프레임 스케일 맞춤 방식 (`scale_mode`)
기존(`median`)은 키프레임마다 `median(z_map / z_pred)`를 그대로 썼습니다. 실패하는 시퀀스에서는 이 값이 계속 1보다 커서(fr1_room 중앙값 1.35, 최대 1.9) 지도가 점점 부풀었습니다.
- `damp`: `s = s_med ** scale_damp`. MASt3R의 metric depth를 일부 신뢰해 보정 폭을 줄입니다(0.7 채택).
- `clamp`: `s`를 `[1/scale_clamp, scale_clamp]`로 자릅니다.
- `fixed`: `s = 1` (MASt3R depth를 그대로 사용).
- `global`: 지금까지 나온 `s` 전체의 중앙값.

### lost 구간 복구 (`recover_pair`, `depth/backends.py: relative_pose`)
추적과 재위치가 모두 실패하면 MASt3R에 (마지막 pose가 있는 프레임 a, 현재 프레임 b)를 **양쪽 순서로** 넣습니다. (a,b)는 b 픽셀의 3D 점을 a 카메라 좌표로, (b,a)는 같은 픽셀을 b 카메라 좌표로 주므로, 두 점 집합의 강체 정렬(trimmed Umeyama)이 곧 상대 pose `T_ab`입니다. 이동량은 지도 스케일(`_map_scale`, 마지막 raw 스케일)로 바꿉니다. 현재 프레임은 키프레임이 되어 지도를 이어 갑니다.
- 처음에는 b의 점을 PnP(fx=525)로 풀었는데 이동량이 5–15배 크게 나왔습니다. MASt3R가 가정한 초점거리가 실제와 달라 PnP가 그 차이를 이동으로 메웠기 때문입니다. 양방향 정렬은 내부 파라미터를 쓰지 않아 이 문제가 없습니다.
- 복구만 켜면 lost는 0이 되지만 drift가 이어져 ATE는 커집니다(옛 지도에 다시 붙으며 drift가 초기화되던 효과가 사라짐). 그래서 loop closure와 같이 씁니다.

### Loop closure + keyframe pose graph (`loop_closure`, `backend.py`)
논문의 iSAM2 + VPR loop closure를 가장 작게 줄인 버전입니다.
1. `lc_every` 프레임마다, `lc_min_gap` 프레임 이전 키프레임이 만든 "옛" 지도점과 현재 프레임을 매칭하고 엄격한 기준(`lc_min_inliers`, `lc_min_ratio`)으로 PnP를 풉니다.
2. 그 pose가 추적 pose와 `lc_min_t` / `lc_min_deg` 이상 다르면 drift로 보고, 현재 프레임을 키프레임으로 만듭니다.
3. 노드 = anchor(매칭된 옛 점을 가장 많이 만든 키프레임)부터 현재까지의 키프레임, 엣지 = 연속 키프레임 상대 pose(추적 결과) + loop 엣지(anchor → 현재, 재위치 결과). anchor를 고정하고 `scipy.optimize.least_squares`로 최적화합니다. 잔차는 `log(Z⁻¹ T_i⁻¹ T_j)`를 `lc_sigma_r`, `lc_sigma_t`로 나눈 값입니다.
4. 키프레임, 그 키프레임이 만든 지도점, 그 키프레임을 참조하던 궤적 프레임을 각각의 보정량 `T_new T_old⁻¹`만큼 옮기고 공간 셀을 다시 만듭니다.
- 논문과 다른 점: 지도점은 최적화하지 않고 키프레임을 따라 강체로 움직이며, 스케일(Sim(3))은 보정하지 않습니다. VPR 대신 "오래된 지도점 전체와 descriptor 매칭"을 씁니다.
