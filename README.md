# CFG는 어떤 분포를 샘플링하는가

확산모델의 수학적 원리 (Fall 2026) · Interactive Visualization Project · 강명신

- **웹사이트**: https://GITHUB_ID.github.io/cfg-sampling-viz/
- **소스 코드**: https://github.com/GITHUB_ID/cfg-sampling-viz

> 웹사이트는 단일 HTML 파일(`index.html`)이며, 별도 설치나 로그인 없이 브라우저에서 바로 열립니다. 수식 렌더링(KaTeX)과 글꼴만 CDN에서 불러옵니다.

---

## 1. 주제와 수학적 배경

**질문.** Classifier-free guidance(CFG)는 매 timestep의 score를

$$s_w = s_u + w\,(s_c - s_u) = w\,\nabla\log p_t(x\mid c) + (1-w)\,\nabla\log p_t(x)$$

로 바꿉니다. 고정된 $t$에서 $s_w$는 tilt 분포 $\tilde p^{(w)}_t \propto p_t(x\mid c)^w\,p_t(x)^{1-w}$의 score입니다. 그렇다면 이 guided score를 PF-ODE(DDIM)나 reverse SDE(DDPM)로 끝까지 적분하면 $\tilde p^{(w)}_0$에 도착할까요? 두 sampler는 같은 분포에 도착할까요?

**강의 내용과의 연결.** 강의(Lecture 6)에서 본 대로, guided PF-ODE가 tilt를 따라가려면 tilt 가족 $\{\tilde p^{(w)}_t\}$가 forward Fokker–Planck 방정식을 만족해야 합니다. 이 조건은 $w\in\{0,1\}$ 같은 특수한 경우에만 성립하므로, 일반적인 $w$에서는 두 질문의 답이 모두 "아니오"입니다.

**이 프로젝트에서 보이는 것.**

1. **간극의 모습 (Part II).** 깨끗한 분포가 multimodal Gaussian mixture일 때, 같은 guided score로 적분해도 SDE와 ODE는 tilt에 도착하지 않습니다. 간극은 *모드 사이의 질량 배분*으로 나타나고, ODE의 편향이 가장 큽니다.
2. **원인 (Part III).** Reverse SDE를 drift의 절반씩 나누면 다음이 정확히 성립합니다.

   $$dx = \underbrace{\big(f\,x-\tfrac12 g^2 s_w\big)dt}_{\text{DDIM-CFG}} + \underbrace{\big(-\tfrac12 g^2 s_w\,dt + g\,d\bar W\big)}_{\text{Langevin}}$$

   둘째 항은 보폭 $\delta=\tfrac12 g^2|dt|$로 tilt $\tilde p^{(w)}_t$를 겨냥하는 Langevin 한 스텝입니다. 즉

   **DDPM-CFG 한 스텝 = DDIM-CFG 한 스텝 + tilt에 대한 Langevin 한 스텝**

   이고, ODE는 SDE에서 이 corrector를 뺀 것입니다. Fokker–Planck 조건이 성립하면 Langevin 항은 분포 수준에서 0이라 두 sampler가 같은 분포에 도착하지만, CFG에서는 조건이 깨져 이 항이 0이 아니게 되고 그만큼 두 결과가 갈립니다. 매 단계 corrector를 $K$번 밟으면($K\to\infty$) 결과가 tilt로 다가갑니다.

## 2. 사용 방법

페이지는 세 개의 인터랙티브 그림으로 이루어져 있습니다.

| 위치 | 조작 | 보이는 것 |
|---|---|---|
| Part I: CFG 내삽과 외삽 | $w$ 슬라이더, 점 $x_t$ 드래그 | $w=0$(무조건부), $w=1$(조건부), 현재 $w$의 score 화살표. 세 화살표 끝이 한 직선 위에 놓이고, $w>1$이면 조건부 score 너머로 외삽됨. 파란 점선은 조건부 score가 항상 가리키는 목표 모드 방향 |
| Part II: 간극 | $w$ 슬라이더 (1–6) | 왼쪽: 최종 분포(tilt 점선, SDE 빨강, ODE 파랑). 오른쪽: $w$에 따른 하위 모드 B₁의 비율. 아래 막대: 현재 $w$에서의 B₁ 비율 |
| Part III: corrector | $w$ 슬라이더, corrector 횟수 $K$ (0–16) | DDIM-CFG($K=0$), DDPM-CFG, DDIM + Langevin $K$회의 최종 분포와 영역별 확률질량. $K$를 키우면 초록 히스토그램이 tilt 점선에 붙음 |

계산은 슬라이더를 놓으면 브라우저에서 바로 다시 수행됩니다(수백 ms).

## 3. 구현 세부

- **구성.** 외부 프레임워크 없이 HTML + CSS + JavaScript(Canvas API) 단일 파일. 수식은 KaTeX(CDN)로 렌더링.
- **데이터 분포.** 1D Gaussian mixture: A $=\mathcal N(-2.2,s^2)$, B₁ $=\mathcal N(0.4,s^2)$, B₂ $=\mathcal N(2.5,s^2)$, $s=0.45$, 가중치 0.40/0.35/0.25. 클래스 A는 성분 하나, 클래스 B는 B₁, B₂ 두 성분. 조건부 분포는 해당 클래스 성분의 mixture라 $p_0(x)=\sum_c p(c)\,p_0(x\mid c)$가 정확히 성립함.
- **Score.** 노이즈를 섞은 marginal도 각 성분 분산이 $\alpha_t^2s^2+\sigma_t^2$인 mixture이므로 score를 해석적으로 계산(`m1`, `sw1`). 학습된 네트워크나 근사 없음.
- **스케줄.** 위젯은 $\alpha_t=1,\ \sigma_t=t$ ($f=0,\ g^2=2t$)로 구현. 연속시간 결과는 스케줄과 무관함.
- **Sampler (`samplers1`).** $T=12$에서 $t=0.01$까지 로그 간격 240단계, 입자 2,000개, 고정 난수 시드.
  - PF-ODE(DDIM-CFG): Heun 방법, $dx/dt=-t\,s_w$.
  - Reverse SDE(DDPM-CFG): Euler–Maruyama, $x\leftarrow x+2t\,s_w\,\Delta t+\sqrt{2t\,\Delta t}\,\xi$.
  - DDIM + corrector $K$회: Heun 한 스텝 뒤 $x\leftarrow x+\delta\,s_w+\sqrt{2\delta}\,\xi$를 $K$번, $\delta=t\,\Delta t$.
- **Tilt.** $\tilde p^{(w)}_t$를 격자 위에서 정규화해 계산(`tiltGrid`). 출발 분포는 $\tilde p^{(w)}_T$에서 역CDF로 샘플링(`sampleTilt`).
- **측정.** 영역 경계 $x=-0.9$, $x=1.45$로 A/B₁/B₂ 질량을 계산(`sharesS`, `sharesG`). Part II의 $w$ 곡선은 $w$마다 입자 600개, 160단계.
- **검증.** $K=1$의 "DDIM + corrector"와 DDPM-CFG가 몬테카를로 오차 안에서 일치하는지(38.6% vs 38.3%) 확인. 독립적인 Python(NumPy) 구현으로 같은 수치를 재현함.

## 4. 주요 관찰과 해석

1. **세 분포가 모두 다르다.** 클래스 B, $w=3$에서 B₁의 비율은 tilt 58%, SDE 38%, ODE 17%. 같은 score field를 썼는데 도착하는 분포가 다르고, ODE의 편향이 가장 큼. $w$를 키울수록 간극이 벌어짐.
2. **편향의 방향.** 클래스 A와 맞닿은 B₁에서 질량이 빠져 B₂로 쏠림. 어느 모드로 갈지는 모드가 아직 겹쳐 보이는 높은 노이즈 구간에서 정해지고, 노이즈가 낮아지면 질량이 모드 사이를 건너갈 수 없음.
3. **SDE가 덜 치우치는 이유.** DDPM-CFG = DDIM-CFG + tilt를 향한 Langevin 한 스텝. corrector가 매 단계 일부를 tilt 쪽으로 되돌리지만 한 스텝뿐이라 tilt에 다다르지 못함.
4. **corrector를 늘리면 tilt에 다가간다.** $w=3$에서 B₁ 비율이 $K=0$: 17% → $K=1$: 38% → $K=4$: 52% → $K=8$: 54%로 tilt의 58%를 향해 움직임. $K\to\infty$는 각 노이즈 수준에서 tilt로 평형을 맞추는 극한(NCSN의 annealed Langevin과 같은 구조).
5. **언제 차이가 사라지는가.** Fokker–Planck 조건이 성립하면($w\in\{0,1\}$ 등) PF-ODE만으로 샘플 분포가 매 시각 $\pi_t$와 같게 유지되어 Langevin 항이 분포 수준에서 0이 되고, ODE와 SDE가 같은 분포에 도착함. 차이는 guidance가 이 조건을 깨기 때문에 생김.

## 5. 참고문헌

- C.-H. Lai, Y. Song, D. Kim, Y. Mitsufuji, S. Ermon. *The Principles of Diffusion Models*, Ch. 8. arXiv:2510.21890.
- J. Ho, T. Salimans. Classifier-Free Diffusion Guidance. NeurIPS 2021 Workshop.
- A. Bradley, P. Nakkiran. Classifier-Free Guidance is a Predictor-Corrector. NeurIPS 2024 Workshop (M3L). https://arxiv.org/abs/2408.09000
- Y. Song, S. Ermon. Generative Modeling by Estimating Gradients of the Data Distribution. NeurIPS 2019.
- Y. Song et al. Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021.
- 형식 참고: Tracing the Principles Behind Modern Diffusion Models. https://the-principles-of-diffusion-models.github.io/#/blog

## 6. 로컬 실행과 배포

- **로컬:** `index.html`을 브라우저로 열면 됩니다(수식 표시에는 인터넷 연결 필요).
- **배포:** GitHub 저장소의 `main` 브랜치 루트에 `index.html`, `README.md`, `.nojekyll`을 두고, Settings → Pages에서 *Deploy from a branch* → `main` / `(root)`를 선택하면 `https://GITHUB_ID.github.io/cfg-sampling-viz/`에 게시됩니다.

## 생성형 AI 활용

페이지 구현과 문서 초안 작성에 생성형 AI(Claude)를 활용했으며, 수식 유도와 시각화 결과는 별도의 수치 실험으로 검증했습니다.
