# AI Research Atlas: Apriori 알고리즘 분석 보고서

**과목:** SCE331 Data Mining  
**담당:** Team 2 — Association Rules (Apriori)  
**사용 데이터:** AI Research Atlas v1.0 / OpenAlex 기반 AI 논문 20,006편 (2019–2025년)

## 1. 분석 목적

이번 프로젝트에서는 AI 관련 논문에 어떤 연구 주제와 키워드가 자주 함께 나타나는지 알아보고자 했다. 이를 위해 데이터 마이닝 수업에서 배운 **Apriori 알고리즘**을 사용하여 빈발 항목집합과 연관 규칙을 찾았다.

단순히 자주 나오는 조합만 확인하지 않고, 과거 데이터에서 찾은 규칙이 최근 논문에서도 비슷하게 나타나는지 살펴보았다. 2019–2023년 데이터를 규칙 탐색에 사용하고, 2024–2025년 데이터는 검증에만 사용했다.

## 2. 데이터 준비

AI Research Atlas v1.0에는 2019년부터 2025년까지 논문 **20,006편**이 포함되어 있다. 연도별 표본은 각각 **2,858편**이며, `paper_topics.csv`에는 논문과 라벨의 관계를 나타내는 **190,472행**이 있다.

Apriori를 적용하기 위해 **논문 한 편을 하나의 transaction**으로 정했다. 같은 논문에 중복으로 들어간 라벨은 한 번만 사용하였다. 그리고 서로 다른 종류의 라벨이 섞이지 않도록 다음과 같이 나누었다.

- **Topics:** `primary_topic`, `topic`
- **Keywords:** `keyword`

데이터는 아래처럼 두 기간으로 나누어 분석하였다.

| 구분 | 기간 | 논문 수 | 사용 목적 |
|---|---|---:|---|
| 규칙 탐색(Discovery) | 2019–2023 | 14,290 | 빈발 항목집합과 연관 규칙 생성 |
| 규칙 검증(Held-out) | 2024–2025 | 5,716 | 이미 찾은 규칙이 기준을 만족하는지 확인 |

## 3. 분석 방법

Apriori 알고리즘은 자주 등장하지 않는 항목집합을 제외하면서 자주 함께 나오는 항목의 조합을 찾는 방법이다. 이번 분석에서는 최대 항목집합 크기를 **3**으로 정했다.

연관 규칙을 평가할 때는 다음 세 가지 값을 사용하였다.

- **Support(지지도):** 전체 논문 중 A와 B가 함께 나타난 비율
- **Confidence(신뢰도):** A가 나타난 논문에서 B도 나타난 비율
- **Lift(향상도):** A가 있을 때 B가 나타나는 비율을 B의 전체 출현 비율과 비교한 값

Topics와 Keywords는 등장 빈도가 다르기 때문에 Minimum Support를 다르게 설정했다.

| 설정 항목 | Topics | Keywords |
|---|---:|---:|
| Minimum Support | 0.5% | 0.1% |
| Minimum Confidence | 40% | 40% |
| Minimum Lift | 1.0 | 1.0 |
| 최대 항목집합 크기 | 3 | 3 |
| Random seed | 42 | 42 |

먼저 2019–2023년 데이터로 규칙을 찾고, 그 규칙을 바꾸지 않은 상태에서 2024–2025년 데이터의 Support, Confidence, Lift를 다시 계산하였다. 검증 데이터에 맞춰 기준값을 다시 조정하지는 않았다.

또한 논문별 라벨 수와 라벨별 전체 등장 횟수를 유지하면서 라벨의 연결 관계만 무작위로 바꾼 데이터 **3개**를 만들어 실제 결과와 비교했다.

## 4. 분석 결과

### 4.1. 전체 결과

| 결과 | Topics | Keywords |
|---|---:|---:|
| Frequent itemsets | 219개 | 920개 |
| Association rules | 78개 | 47개 |
| 검증 기간에도 기준을 만족한 규칙 | 58개 | 19개 |
| 규칙 유지 비율 | 74.36% | 40.43% |
| 무작위 데이터의 평균 규칙 수(3회) | 0개 | 0개 |

Topics에서는 78개의 연관 규칙을 찾았고, 그중 58개가 최근 데이터에서도 같은 기준을 만족했다. Keywords에서는 47개 중 19개의 규칙이 유지되었다. 이번 데이터에서는 Topics 규칙이 Keywords 규칙보다 비교적 안정적으로 나타났다.

### 4.2. Topics의 주요 연관 규칙

| 연관 규칙 | 함께 나타난 논문 수 | Support | Confidence | Lift |
|---|---:|---:|---:|---:|
| Topic Modeling → Natural Language Processing Techniques | 888 | 6.21% | 48.98% | 6.09 |
| Natural Language Processing Techniques → Topic Modeling | 888 | 6.21% | 77.28% | 6.09 |
| Domain Adaptation and Few-Shot Learning → Advanced Neural Network Applications | 881 | 6.17% | 62.13% | 3.11 |
| Video Surveillance and Tracking Methods → Advanced Neural Network Applications | 425 | 2.97% | 57.90% | 2.90 |
| Sentiment Analysis and Opinion Mining → Topic Modeling | 421 | 2.95% | 50.00% | 3.94 |

예를 들어 `Topic Modeling → Natural Language Processing Techniques` 규칙은 Support가 **6.21%**, Confidence가 **48.98%**, Lift가 **6.09**였다. 즉 Topic Modeling이 포함된 논문에서 Natural Language Processing Techniques도 함께 나타나는 경우가 어느 정도 있으며, 두 항목은 전체 등장 빈도만으로 예상하는 것보다 자주 함께 나타났다. 다만 두 주제 사이의 원인과 결과를 보여 주는 것은 아니다.

### 4.3. Keywords의 주요 연관 규칙

| 연관 규칙 | 함께 나타난 논문 수 | Support | Confidence | Lift |
|---|---:|---:|---:|---:|
| Twitter → sentiment analysis | 85 | 0.59% | 48.85% | 20.41 |
| collaborative filtering → recommender systems | 68 | 0.48% | 54.84% | 31.86 |
| naive Bayes → support vector machine | 43 | 0.30% | 46.74% | 26.50 |
| social robots → human-robot interaction | 42 | 0.29% | 56.00% | 34.20 |
| online reviews → sentiment analysis | 35 | 0.24% | 53.85% | 22.50 |

Keywords에서는 `collaborative filtering → recommender systems`와 같은 관계를 확인할 수 있었다. 두 키워드가 함께 등장하는 논문 수는 Topics의 주요 규칙보다 적지만, Lift가 높은 조합도 있었다. 따라서 규칙을 비교할 때는 Lift만 보지 않고 Support와 Confidence도 함께 확인해야 한다.

### 4.4. Minimum Support에 따른 차이

| Topics: Minimum Support | Frequent itemsets | Rules |
|---:|---:|---:|
| 0.25% | 424 | 164 |
| 0.50% | 219 | 78 |
| 1.00% | 99 | 25 |

| Keywords: Minimum Support | Frequent itemsets | Rules |
|---:|---:|---:|
| 0.05% | 2,329 | 204 |
| 0.10% | 920 | 47 |
| 0.20% | 348 | 8 |

Minimum Support를 높이면 조건을 만족하는 항목집합과 규칙 수가 줄었다. 특히 Keywords는 개별 키워드의 등장 빈도가 낮아 Topics보다 작은 Support 기준이 필요했다.

### 4.5. 기간별 검증과 무작위 비교

2019–2023년에서 찾은 규칙 중 Topics는 **58/78개(74.36%)**, Keywords는 **19/47개(40.43%)**가 2024–2025년에도 기존 기준을 만족했다. 여기서 유지 비율은 **예측 정확도**가 아니라 정해 놓은 기준을 다시 통과한 규칙의 비율이다.

한 가지 예로 `Topic Modeling → Natural Language Processing Techniques`의 연도별 Support는 **2019년 6.16%**, **2025년 8.54%**였다. 이것은 해당 연도 표본에서 두 주제가 함께 나타난 비율의 차이를 의미한다.

무작위로 라벨 관계를 바꿔서 실행한 3번의 비교에서는 Topics와 Keywords 모두 기준을 만족한 규칙이 **0개**였다. 실제 데이터에는 일정한 연관성이 있을 가능성을 보여 주지만, 무작위 비교를 3번만 진행했기 때문에 통계적으로 확정적인 결론을 내리기는 어렵다.

## 5. 분석하면서 알게 된 점과 한계

Apriori를 직접 적용하면서 Support 기준에 따라 결과가 크게 달라진다는 점을 확인했다. 또한 같은 논문 데이터라도 Topics와 Keywords를 분리해서 분석해야 결과를 더 쉽게 해석할 수 있었다.

이번 분석에는 몇 가지 한계가 있다.

1. OpenAlex는 논문마다 3개의 Topic을 제공하므로 일부 조합은 실제 연구 관계뿐 아니라 분류 방식의 영향을 받을 수 있다.
2. 과거 논문에도 현재의 OpenAlex 라벨이 적용되어 있어, 해당 연도에 연구자들이 실제로 같은 용어를 사용했다는 뜻은 아니다.
3. 연도별 논문 수가 모두 2,858편으로 같기 때문에 표본 수만으로 AI 분야의 전체 성장률을 판단할 수 없다. 전체 규모의 변화는 `results/tables/population_by_topic_year.csv` 같은 별도 자료를 이용해야 한다.
4. 연관 규칙은 두 항목이 함께 나타나는 경향을 보여 주지만 인과관계를 설명하지 않는다.
5. 무작위 비교는 3번만 진행했고, 연도별 라벨 분포까지 따로 유지하지는 않았다.

## 6. 실행 및 결과 확인

프로젝트의 최상위 폴더에서 아래 명령어를 실행하면 된다. 먼저 GitHub Release의 `atlas-v1.0-20k.zip` 데이터를 설치해야 한다. 자세한 방법은 `HOW_TO_RUN.md`에 정리했다.

```bash
python -m pip install -r requirements.txt
python -m src.shared.dataset_comparison --verify
python -m pytest team/02_association_rules/tests -q
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source topics
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source keywords
```

- Topics 결과: `team/02_association_rules/results/`
- Keywords 결과: `team/02_association_rules/results/keywords/`
- 주요 결과 파일: `association_rules.csv`, `frequent_itemsets.csv`, `temporal_rule_validation.csv`, `min_support_sensitivity.csv`, `baseline_comparison.csv`, `yearly_rule_trends.csv` 및 PNG 그래프

**데이터 확인 사항:** 전달받은 `atlas-v1.zip` 전체 파일의 SHA-256은 함께 제공된 `.sha256` 값과 일치하지 않았다. 다만 압축파일 내부의 26개 파일은 내부 체크섬과 일치했고, 프로젝트 데이터 검증 명령어도 통과했다. 압축 방식의 차이일 가능성은 있지만 정확한 원인은 확인되지 않았다.

## 7. 마무리

이번 프로젝트에서는 Apriori 알고리즘으로 AI 논문의 Topic과 Keyword 연관 규칙을 찾고, 서로 다른 기간의 데이터에서도 규칙이 유지되는지 확인했다. 특히 실제 데이터를 전처리하고 기준값을 바꾸어 실험하는 과정에서 Apriori의 동작과 연관 규칙의 해석 방법을 이해할 수 있었다.

**진행 상태:** 20,006편 데이터 분석과 테스트는 완료했다. GitHub Pull Request와 과목 최종 제출은 아직 진행하지 않았다.
