# Student Performance Classification

### Does joining activities help predict who passes?

![Python](https://img.shields.io/badge/python-3.9%2B-257de0) ![scikit-learn](https://img.shields.io/badge/models-scikit--learn-f47230) ![Students](https://img.shields.io/badge/data-395%20students-008a80)

Published research links extracurricular activities to better grades. This project tests whether that link is useful for prediction: if a model already knows a student's study time and absences, does knowing about their activities help it predict pass or fail?

**It did not.** Adding activities left the decision tree's F1 score unchanged and lowered logistic regression's slightly, from 0.828 to 0.816. No model beat the simplest guess of all, which is to say that everyone passes.

<table>
<tr>
<td width="55%"><img src="images/scores.png" alt="Accuracy and F1 for four models and the always-pass guess"><br><sub>All four models against always guessing "pass" (dashed line).</sub></td>
<td width="45%"><img src="images/confusion.png" alt="Confusion matrices for both models with activities"><br><sub>What the two models with activities got right and wrong. Of 33 students who failed, logistic regression found none and the tree found 3.</sub></td>
</tr>
<tr>
<td><img src="images/pass_rate.png" alt="Pass rate by activities"><br><sub>Students who do activities pass a little more often, but most students in both groups pass.</sub></td>
<td><img src="images/what_if.png" alt="Predicted chance of passing before and after changing activities"><br><sub>Changing one student's answer from "no" to "yes", with the same trained models.</sub></td>
</tr>
</table>

## The question

The idea came from a study by Im and others (2016), who followed 483 US students at academic risk. Those who took part in performing arts and clubs in Grades 7 and 8 had better grades in Grade 9.

My hypothesis was that activities would raise F1 slightly. They might show how engaged a student is, which study time and absences do not capture. I expected only a small gain, because a yes or no answer is a rough measure.

## The data

395 mathematics students aged 15 to 22, with 21 columns. This is a modified copy of the public [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

| Column | Meaning | Missing |
|---|---|---|
| `studytime` | Weekly study time, in four bands | 25 |
| `absences` | Number of school absences | 0 |
| `activities` | Does extracurricular activities, yes or no | 23 |
| `pass` | What the models predict: 286 passed, 109 failed | 0 |

`GPA` was never given to a model, because it decides who passes. All columns are explained in [data/data-dictionary.txt](data/data-dictionary.txt).

## Method

```mermaid
flowchart LR
    D[395 students] --> S[Split 70/30<br>same pass rate in each]
    S --> T[276 to train]
    S --> H[119 held back to test]
    T --> A[Set A<br>study time + absences]
    T --> B[Set B<br>Set A + activities]
    A --> M[Logistic regression<br>and decision tree]
    B --> M
    M --> E[Score on the<br>119 held-back students]
    H --> E
```

| Step | Choice |
|---|---|
| Split | One stratified 70/30 split, `random_state=42`, shared by all models |
| Missing numbers | Filled with the median of the training data |
| Missing activities | Kept as a third group, "unknown" |
| Scaling | Logistic regression only. Trees do not need it |
| Models | `LogisticRegression(C=1, max_iter=2000)` and `DecisionTreeClassifier(max_depth=3)` |

Each model sits in a pipeline with its own preparation steps, so nothing about the test students can leak into training:

```python
parts.append(("cat", Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["activities"]))
```

## Results

| Model | Features | Accuracy | F1 | F1 in cross-validation |
|---|---|---|---|---|
| Logistic regression | A | 0.706 | 0.828 | 0.837 |
| Logistic regression | B | 0.689 | 0.816 | 0.837 |
| Decision tree | A | 0.597 | 0.739 | 0.828 |
| Decision tree | B | 0.597 | 0.739 | 0.832 |
| Always guess "pass" | none | **0.723** | **0.839** | |

F1 treats "pass" as the positive result.

One split of 119 students could be lucky or unlucky, so I checked the result two more ways:

- **Cross-validation.** Five rounds on the training data gave almost the same F1 with and without activities.
- **Bootstrap.** I resampled the test students 2,000 times. The 95% range for the change in F1 was −0.031 to 0.000 for logistic regression, and exactly 0 for the tree.

### Why the high F1 is misleading

72% of students pass, so a model that always says "pass" already gets an F1 of 0.839. The models look good on F1 while missing nearly every student who fails. Those are the students a school would want to find.

### Why the tree did not change

The tree does use activities, but only for students with 1 to 14 absences. Both results of that question still lead to "pass". The chance changes and the answer does not, so F1 stays the same.

```mermaid
flowchart TD
    A{14 absences<br>or fewer?} -->|yes| B{No absences?}
    A -->|no| C{27 or fewer?}
    B -->|yes| D{Under 2 hours<br>of study a week?}
    B -->|no| E{Answered no<br>to activities?}
    D -->|yes| F[Fail<br>44% pass, 23 students]
    D -->|no| G[Pass<br>65%, 60 students]
    E -->|yes| H[Pass<br>73%, 78 students]
    E -->|no| I[Pass<br>90%, 97 students]
    C -->|yes| J{21 or fewer?}
    C -->|no| K[Fail<br>0%, 3 students]
    J -->|yes| L[Fail<br>38%, 13 students]
    J -->|no| M[Pass<br>100%, 2 students]
```

Percentages are the share of training students in each group who passed.

## Changing one student's answer

I took the first test student that both models got wrong: 2 to 5 hours of study a week, 10 absences and no activities. Both models predicted a pass, but the student failed. Then I changed only `activities` to "yes".

| Model | Chance of passing before | After | Change |
|---|---|---|---|
| Logistic regression | 0.664 | 0.734 | +0.071 |
| Decision tree | 0.731 | 0.897 | +0.166 |

The tree reacted more. With 10 absences, this student lands in the one branch that asks about activities, and moves to a different group. Logistic regression gives activities a fixed weight, so it shifts smoothly.

This does not mean that joining a club would help this student pass. The data shows who tends to pass, not why. Motivation, health or family background could explain both.

## Limits

- The results come from one dataset and one main split.
- `activities` does not say which activity, or how often. The study looked at specific kinds.
- The study followed younger students over several years. This data is a single snapshot.
- I fixed the settings before looking at the results and did not tune them. Weighting the rare "fail" cases more heavily could be a useful next step.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python3 analysis.py
```

This reruns every model, saves the tables in `results/` and redraws the graphs. The notebook gives the same numbers step by step.

```
analysis.py       the full analysis in one script
notebook/         the original notebook, with outputs
data/             the dataset and what each column means
results/          tables saved by analysis.py
images/           graphs used on this page
```

## References

- Im, M. H., Hughes, J. N., Cao, Q., & Kwok, O. M. (2016). Effects of extracurricular participation during middle school on academic motivation and achievement at Grade 9. *American Educational Research Journal*, 53(5), 1343–1375. [doi.org/10.3102/0002831216667479](https://doi.org/10.3102/0002831216667479)
- Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. [doi.org/10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)
